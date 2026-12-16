# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Device creation: a SlangPy device (Vulkan primary, D3D12 cross-check) with the
packaged or source ``shaders/`` directory on the Slang include path."""

from __future__ import annotations

import os
import sys
from importlib.resources import files
from pathlib import Path
from typing import Literal

import slangpy as spy

from engine.backend.compute.fixed_point import fixed_point_shader_defines

Backend = Literal["vulkan", "d3d12", "metal"]


def default_backend() -> Backend:
    """The backend reached for when nothing is configured: Metal is the only one macOS has."""
    return "metal" if sys.platform == "darwin" else "vulkan"

_REPO_ROOT = Path(__file__).resolve().parents[4]
GPU_ENV = "AERTAK_GPU"  # An adapter's name: the GPU to run on.
_DEDICATED_VENDORS = (0x10DE, 0x1002)  # NVIDIA, AMD
_WIDE_WAVE_VENDORS = (0x10DE, 0x1002, 0x106B)  # NVIDIA, AMD, Apple: waves of 32 or 64 lanes, truly reported
_SOFTWARE_VENDOR = 0x1414  # Microsoft Basic Render Driver (WARP): very slow, never picked unless named
SHADERS_DIR = Path(str(files("engine").joinpath("shaders")))
if not SHADERS_DIR.is_dir():
    SHADERS_DIR = _REPO_ROOT / "shaders"  # editable/source checkout

_BACKEND_MAP: dict[Backend, spy.DeviceType] = {
    "vulkan": spy.DeviceType.vulkan,
    "d3d12": spy.DeviceType.d3d12,
    "metal": spy.DeviceType.metal,
}


def _is_apple(adapter) -> bool:
    """Apple GPUs report no PCI vendor id through Metal (0x0), so they are told by name."""
    return adapter.vendor_id == 0x106B or adapter.name.startswith("Apple")


def adapters(backend: Backend = "vulkan") -> list:
    """The GPUs ``backend`` can run on, software renderers left out."""
    try:
        found = spy.Device.enumerate_adapters(_BACKEND_MAP[backend])
    except Exception:  # noqa: BLE001 - a missing or broken driver lists nothing
        return []
    return [a for a in found if a.vendor_id != _SOFTWARE_VENDOR]


def pick_adapter(backend: Backend) -> list[int] | None:
    """The adapter named by ``AERTAK_GPU``, else a dedicated GPU before an integrated one."""
    wanted = os.environ.get(GPU_ENV, "").strip()
    if wanted:
        try:
            named = [a for a in spy.Device.enumerate_adapters(_BACKEND_MAP[backend]) if a.name == wanted]
        except Exception:  # noqa: BLE001
            named = []
        if named:
            return list(named[0].luid)
    found = adapters(backend)
    if not found:
        return None
    return list(min(found, key=lambda a: a.vendor_id not in _DEDICATED_VENDORS and not _is_apple(a)).luid)


def wide_waves(device: spy.Device) -> bool:
    """Whether shaders may count on waves of 32 or 64 lanes. Other GPUs (Intel picks 8, 16 or 32 per
    shader, and its Vulkan driver misreports it) take kernels that assume no width."""
    name = getattr(device.info, "adapter_name", "")
    try:
        found = spy.Device.enumerate_adapters(device.info.type) if name else []
    except Exception:  # noqa: BLE001
        found = []
    return all(a.vendor_id in _WIDE_WAVE_VENDORS or _is_apple(a) for a in found if a.name == name)


def device_shader_defines(device: spy.Device) -> dict[str, str]:
    """The macros every shader on ``device`` compiles with: its fixed-point format and wave handling."""
    return {**fixed_point_shader_defines(device), **({} if wide_waves(device) else {"WAVE_LANES_COUNTED": "1"})}


def _open_device(
    backend: Backend,
    enable_debug: bool,
    shader_debug_info: bool,
    defines: dict[str, str] | None,
) -> spy.Device:
    if not shader_debug_info and not defines:
        return spy.create_device(
            type=_BACKEND_MAP[backend],
            enable_debug_layers=enable_debug,
            adapter_luid=pick_adapter(backend),
            include_paths=[SHADERS_DIR],
        )

    # spy.create_device() hides compiler_options; replicate its include paths and hot reload.
    compiler_options: dict = {
        "include_paths": [spy.SHADER_PATH, str(SHADERS_DIR)],
    }
    if shader_debug_info:
        compiler_options["debug_info"] = spy.SlangDebugInfoLevel.standard
    if defines:
        compiler_options["defines"] = dict(defines)
    # Hot reload stays off on every backend: slangpy's watcher invalidates live
    # reflection objects non-deterministically when kernels compile lazily at first
    # use, corrupting tensors read afterwards (seen on Metal, Vulkan and D3D12).
    # The viewer's shader reload uses its own file watcher and an explicit
    # device.reload_all_programs() call, which does not need slangpy's watcher.
    return spy.Device(
        type=_BACKEND_MAP[backend],
        enable_debug_layers=enable_debug,
        adapter_luid=pick_adapter(backend),
        enable_hot_reload=False,
        compiler_options=compiler_options,
    )


def create_device(
    backend: Backend = "vulkan",
    enable_debug: bool = False,
    shader_debug_info: bool = False,
    defines: dict[str, str] | None = None,
) -> spy.Device:
    """Create a SlangPy device with ``shaders/`` on the include path.

    ``shader_debug_info`` adds source-line mapping for Nsight without lowering optimization;
    ``defines`` are preprocessor macros injected into every shader compile. Devices without
    64-bit integer buffer atomics automatically fall back to ``FIXED_POINT_INT32=1``.
    """
    if backend not in _BACKEND_MAP:
        raise ValueError(f"unknown backend {backend!r}; expected one of {list(_BACKEND_MAP)}")

    device = _open_device(backend, enable_debug, shader_debug_info, defines)
    device_defines = device_shader_defines(device)
    if device_defines and not all(k in (defines or {}) for k in device_defines):
        device.close()
        device = _open_device(
            backend, enable_debug, shader_debug_info,
            {**device_defines, **(defines or {})},
        )
    return device


def create_slang_session(device: spy.Device, defines: dict[str, str] | None,
                         floating_point_mode: spy.SlangFloatingPointMode | None = None) -> spy.SlangSession:
    """A session compiling like the device's own, preserving the device's own defines.
    df64 emulation needs ``floating_point_mode=precise``: its error-free transforms are only
    exact if the compiler never reassociates or contracts the float arithmetic."""
    # Copied field by field: desc.compiler_options is the device's live object, not a copy.
    own = device.slang_session.desc.compiler_options
    merged = {**device_shader_defines(device), **(defines or {})}
    if floating_point_mode is None and "SFM_DF64" in merged:
        floating_point_mode = spy.SlangFloatingPointMode.precise
    if dict(own.defines) == merged and floating_point_mode is None:
        return device.slang_session
    options = {
        "include_paths": own.include_paths,
        "debug_info": own.debug_info,
        "defines": merged,
    }
    if floating_point_mode is not None:
        options["floating_point_mode"] = floating_point_mode
    return device.create_slang_session(compiler_options=spy.SlangCompilerOptions(options))

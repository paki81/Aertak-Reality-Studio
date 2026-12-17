# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Device-driven fixed-point accumulator formats shared by Python and Slang setup."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import slangpy as spy

ETA_FIXED_SCALE = 65536.0
INT32_DEFINE = "FIXED_POINT_INT32"
FP32_DEFINE = "FIXED_POINT_FP32"


@dataclass(frozen=True)
class FixedPointFormat:
    dtype: type[np.int32] | type[np.int64]
    buffer_dtype: str
    scale: float
    removal_cost_scale: float


FIXED_POINT_INT64 = FixedPointFormat(dtype=np.int64, buffer_dtype="int64_t", scale=65536.0,
                                     removal_cost_scale=1073741824.0)
FIXED_POINT_INT32 = FixedPointFormat(dtype=np.int32, buffer_dtype="int", scale=4096.0,
                                     removal_cost_scale=16384.0)
# fp32 atomic accumulation: no quantization at all. Only for backends with hardware fp32
# atomic add (Apple GPUs, Metal 3.1+); slang-rhi does not report the feature on Metal yet,
# so selection keys on the API name, not on has_feature(atomic_float).
FIXED_POINT_FP32 = FixedPointFormat(dtype=np.float32, buffer_dtype="float", scale=1.0,
                                    removal_cost_scale=1.0)


def supports_int64_atomics(device: spy.Device) -> bool:
    """Whether ``device`` supports 64-bit integer buffer atomics in compute shaders."""
    if device.info.api_name == "D3D12":
        # They need Shader Model 6.6: without the Agility SDK some drivers report the feature
        # at 6.5, where such shaders do not compile. SlangPy may also omit the feature at 6.6.
        return device.has_feature(spy.Feature.sm_6_6) and device.has_feature(spy.Feature.int64)
    return device.has_feature(spy.Feature.atomic_int64)


def _session_defines(source: Any) -> dict[str, str] | None:
    session = getattr(source, "session", None)
    if session is None:
        session = getattr(source, "slang_session", source)
    desc = getattr(session, "desc", None)
    options = getattr(desc, "compiler_options", None)
    return getattr(options, "defines", None)


def _uses_fp32_accumulator(device: Any) -> bool:
    """Apple GPUs have no int64 buffer atomics but implement fp32 atomic add in hardware
    (Metal 3.1). slang-rhi reports neither feature on Metal, so the API name is the signal."""
    if device is None:
        return False
    return getattr(device.info, "api_name", "") == "Metal"


def fixed_point_format(source: Any) -> FixedPointFormat:
    """Resolve the fixed-point format for a SlangPy device, session, or module."""
    if source is None:
        return FIXED_POINT_INT64
    defines = _session_defines(source)
    if defines is not None:
        # Same precedence as fixed_point.slang: int32 wins when both are present (the
        # test suite forces the int32 fallback on fp32-default devices this way).
        if INT32_DEFINE in defines:
            return FIXED_POINT_INT32
        if FP32_DEFINE in defines:
            return FIXED_POINT_FP32
    device = source if hasattr(source, "has_feature") else getattr(source, "device", None)
    if device is not None and not supports_int64_atomics(device):
        if _uses_fp32_accumulator(device):
            return FIXED_POINT_FP32
        return FIXED_POINT_INT32
    return FIXED_POINT_INT64


def fixed_point_shader_defines(device: spy.Device) -> dict[str, str]:
    """Return shader macros matching ``device``'s fixed-point accumulator format."""
    fmt = fixed_point_format(device)
    if fmt is FIXED_POINT_FP32:
        return {FP32_DEFINE: "1"}
    if fmt is FIXED_POINT_INT32:
        return {INT32_DEFINE: "1"}
    return {}

# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Host side of the SfM real-precision emulation. Where the device has fp64 the shaders use
native doubles and the host writes float64 bytes verbatim; where it does not (Metal has no
fp64 at all) the shaders compile with ``SFM_DF64`` and every 8-byte slot carries a double-float
pair instead: hi = float(x), lo = float(x - double(hi)). Both layouts are 8 bytes per element,
so buffer allocation, sizes and indexing are identical on the two paths — only the bit content
of host-written (and interpretation of host-read) data differs."""
from __future__ import annotations

import numpy as np
import slangpy as spy


def device_fp64(device: spy.Device) -> bool:
    """The device has native fp64 arithmetic."""
    return device.has_feature(spy.Feature.double)


def real64_defines(device: spy.Device) -> dict[str, str]:
    """The shader define selecting the SfM real arithmetic on this device.

    fp64 where the device has it; df64 emulation on Metal, which has no fp64 at all.
    Vulkan/D3D12 cards without fp64 keep the float32 path they have always used: df64
    there is unproven (the Vulkan backend does not yet honour the precise fp mode the
    emulation needs), and it must not silently replace a working path."""
    if device_fp64(device):
        return {}
    if device.info.type == spy.DeviceType.metal:
        return {"SFM_DF64": "1"}
    return {"SFM_NO_DOUBLE": "1"}


def pack64(data: np.ndarray) -> np.ndarray:
    """float64 array flat-packed as (n, 2) float32 hi/lo pairs: byte-identical in size to the
    fp64 original, with hi at the even and lo at the odd index of each pair, matching the df64
    struct layout the shaders use under SFM_DF64."""
    flat = np.ascontiguousarray(data, dtype=np.float64).reshape(-1)
    hi = flat.astype(np.float32)
    lo = (flat - hi.astype(np.float64)).astype(np.float32)
    out = np.empty((len(flat), 2), dtype=np.float32)
    out[:, 0] = hi
    out[:, 1] = lo
    return out


def unpack64(data: np.ndarray) -> np.ndarray:
    """Inverse of ``pack64`` on raw bytes or float32 data: (n, 2) hi/lo pairs back to float64."""
    flat = np.ascontiguousarray(data).reshape(-1)
    pairs = flat.view(np.float32).reshape(-1, 2)
    return pairs[:, 0].astype(np.float64) + pairs[:, 1].astype(np.float64)


def write64(buffer, device: spy.Device, data: np.ndarray):
    """``buffer.write`` of a float64 array in the device's real layout: verbatim with fp64,
    hi/lo-packed without. ``buffer`` is sized in elements either way (8 bytes each)."""
    if device_fp64(device):
        return buffer.write(np.ascontiguousarray(data, dtype=np.float64))
    return buffer.write(pack64(data))


def read64(buffer, device: spy.Device, size: int) -> np.ndarray:
    """The first ``size`` real values of ``buffer`` as float64, unpacking hi/lo pairs on
    devices without fp64."""
    raw = buffer.read(np.float64, size)
    if device_fp64(device):
        return raw
    return unpack64(raw)


def scalar64(device: spy.Device, x: float):
    """A real scalar kernel argument in the device's real layout: a plain float with fp64,
    the hi/lo pair as a struct dict without (slangpy marshals structs from dicts)."""
    if device_fp64(device):
        return float(x)
    hi = np.float32(x)
    lo = np.float32(float(x) - float(hi))
    return {"hi": float(hi), "lo": float(lo)}

# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""macOS VRAM budget and usage probe: Metal's own recommendedMaxWorkingSetSize and
currentAllocatedSize, read through the Objective-C runtime (no PyObjC dependency).

Apple Silicon memory is unified: the "budget" is what Metal recommends this device keep to,
and the "usage" is what this process has already allocated through it."""
from __future__ import annotations

import ctypes
import sys


def _objc_runtime():
    try:
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    except OSError:
        return None, None
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    metal.MTLCopyAllDevices.restype = ctypes.c_void_p
    metal.MTLCopyAllDevices.argtypes = []
    return objc, metal


def _send(objc, obj: int, sel: str, restype=ctypes.c_uint64):
    send = objc.objc_msgSend
    send.restype = restype
    send.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    return send(obj, objc.sel_registerName(sel.encode("ascii")))


def _send_one(objc, obj: int, sel: str, arg: int, restype=ctypes.c_void_p):
    send = objc.objc_msgSend
    send.restype = restype
    send.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    return send(obj, objc.sel_registerName(sel.encode("ascii")), arg)


def _device_name(objc, device: int) -> str:
    name = _send(objc, device, "name", restype=ctypes.c_void_p)
    if not name:
        return ""
    text = _send(objc, name, "UTF8String", restype=ctypes.c_char_p)
    return text.decode("utf-8", "replace") if text else ""


def _adapter_matches(candidate: str, adapter_name: str) -> bool:
    if not adapter_name:
        return True
    cand, target = candidate.casefold(), adapter_name.casefold()
    return cand == target or cand in target or target in cand


def query_video_memory(adapter_name: str) -> tuple[int, int] | None:
    """``(budget, current_usage)`` bytes for ``adapter_name`` on macOS, or None if unavailable."""
    if sys.platform != "darwin":
        return None
    try:
        objc, metal = _objc_runtime()
        if objc is None:
            return None
        devices = metal.MTLCopyAllDevices()
        if not devices:
            return None
        count = _send(objc, devices, "count")
        best: tuple[int, int] | None = None
        for index in range(count):
            device = _send_one(objc, devices, "objectAtIndex:", index)
            if not device:
                continue
            if not _adapter_matches(_device_name(objc, device), adapter_name):
                continue
            budget = int(_send(objc, device, "recommendedMaxWorkingSetSize"))
            used = int(_send(objc, device, "currentAllocatedSize"))
            if budget <= 0:
                continue
            candidate = (budget, used)
            if best is None or candidate[0] > best[0]:
                best = candidate
        return best
    except Exception:       # noqa: BLE001 - optional probe must never fail startup
        return None


def disable_retina_framebuffer() -> bool:
    """Tell glfw (the copy statically linked into slangpy's libsgl) not to create a
    retina-scale framebuffer. On macOS the Metal drawable is 2x the logical window
    size on Retina displays, but slangpy sizes its surface from glfwGetWindowSize
    (logical units): every viewport ends up half-sized and the scene renders
    compressed into a corner. Must be called before the first spy.Window is created.
    Returns True when the hint was applied."""
    if sys.platform != "darwin":
        return False
    try:
        import os
        import slangpy
        lib = ctypes.CDLL(os.path.join(os.path.dirname(slangpy.__file__), "libsgl.dylib"))
    except (OSError, ImportError):
        return False
    hint = getattr(lib, "glfwWindowHint", None)
    if hint is None:
        return False
    GLFW_COCOA_RETINA_FRAMEBUFFER = 0x00023001
    hint(GLFW_COCOA_RETINA_FRAMEBUFFER, 0)
    return True

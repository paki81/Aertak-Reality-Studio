# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Free video memory of a device's adapter, without CUDA: DXGI's budget minus usage on Windows
(any vendor), the probes of :mod:`engine.backend.platform` elsewhere. None where it cannot be asked."""
from __future__ import annotations

import ctypes
import sys
import uuid

import slangpy as spy

from engine.backend.platform import query_video_memory

_IID_FACTORY1 = "770aae78-f26f-4dba-a829-253c83d1b387"
_IID_ADAPTER3 = "645967a4-1392-4310-a798-8053ce3e93fd"


class _GUID(ctypes.Structure):
    _fields_ = [("data", ctypes.c_ubyte * 16)]


class _Desc1(ctypes.Structure):
    _fields_ = [("description", ctypes.c_wchar * 128), ("vendor", ctypes.c_uint), ("device", ctypes.c_uint),
                ("subsys", ctypes.c_uint), ("revision", ctypes.c_uint), ("dedicated_video", ctypes.c_size_t),
                ("dedicated_system", ctypes.c_size_t), ("shared_system", ctypes.c_size_t),
                ("luid", ctypes.c_ubyte * 8), ("flags", ctypes.c_uint)]


class _MemoryInfo(ctypes.Structure):
    _fields_ = [("budget", ctypes.c_uint64), ("usage", ctypes.c_uint64), ("available", ctypes.c_uint64),
                ("reservation", ctypes.c_uint64)]


def _guid(text: str) -> _GUID:
    guid = _GUID()
    guid.data[:] = uuid.UUID(text).bytes_le
    return guid


def _method(obj: ctypes.c_void_p, index: int, *argtypes):
    table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(table[index])


def _release(obj: ctypes.c_void_p) -> None:
    if obj:
        _method(obj, 2)(obj)


def adapter_luid(device: spy.Device) -> bytes | None:
    """The LUID of the adapter ``device`` runs on (the first of its name, as devices are made)."""
    for adapter in spy.Device.enumerate_adapters(device.info.type):
        if adapter.name == device.info.adapter_name:
            return bytes(list(adapter.luid)[:8])
    return None


def free_bytes(device: spy.Device) -> int | None:
    """Video memory the process may still use on ``device``'s adapter (budget - usage)."""
    if sys.platform != "win32":
        measured = query_video_memory(device.info.adapter_name)
        return None if measured is None else max(0, measured[0] - measured[1])
    luid = adapter_luid(device)
    if luid is None:
        return None
    factory = ctypes.c_void_p()
    try:
        dxgi = ctypes.WinDLL("dxgi")
        if dxgi.CreateDXGIFactory1(ctypes.byref(_guid(_IID_FACTORY1)), ctypes.byref(factory)) != 0:
            return None
        index = 0
        while True:
            adapter = ctypes.c_void_p()
            if _method(factory, 12, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))(
                    factory, index, ctypes.byref(adapter)) != 0:  # EnumAdapters1
                return None
            try:
                desc = _Desc1()
                _method(adapter, 10, ctypes.POINTER(_Desc1))(adapter, ctypes.byref(desc))  # GetDesc1
                if bytes(desc.luid) != luid:
                    continue
                adapter3 = ctypes.c_void_p()
                if _method(adapter, 0, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))(
                        adapter, ctypes.byref(_guid(_IID_ADAPTER3)), ctypes.byref(adapter3)) != 0:
                    return None
                try:
                    info = _MemoryInfo()
                    if _method(adapter3, 14, ctypes.c_uint, ctypes.c_int, ctypes.POINTER(_MemoryInfo))(
                            adapter3, 0, 0, ctypes.byref(info)) != 0:  # QueryVideoMemoryInfo, local
                        return None
                    return max(0, int(info.budget) - int(info.usage))
                finally:
                    _release(adapter3)
            finally:
                _release(adapter)
                index += 1
    except OSError:
        return None
    finally:
        _release(factory)

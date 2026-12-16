# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The options every device and session compiles shaders with."""
from __future__ import annotations

import pytest

from engine.backend.compute.device import create_slang_session

pytestmark = pytest.mark.gpu


def test_hot_reload_is_off(gpu_device) -> None:
    assert gpu_device.desc.enable_hot_reload is False


def test_the_sort_compiles_without_false_warnings(gpu_device, capfd) -> None:
    session = create_slang_session(gpu_device, {"COMPILED_AGAIN": "1"})
    program = session.load_program("sort/device_radix_sort.slang", ["downsweep"])
    gpu_device.create_compute_kernel(program)
    out, err = capfd.readouterr()
    assert "uninitialized" not in out + err

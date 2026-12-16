# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The viewer's "hide big splats": the median size sample and the size cull in bin_count."""

from __future__ import annotations

import math

import numpy as np

from _pipeline_testkit import TestPipeline
from engine.data.dataset import simple_camera


def test_gpu_hides_splats_larger_than_the_limit(gpu_device) -> None:
    n = 256
    pipeline = TestPipeline(device=gpu_device, width=128, height=128, max_splats=512)
    means = np.zeros((n, 3), dtype=np.float32)
    means[:, 0] = np.linspace(-1.0, 1.0, n)
    means[:, 2] = 5.0
    scales = np.full((n, 3), 0.02, np.float32)
    big = np.arange(n) % 16 == 0
    scales[big, 1] = 0.02 * 50  # One axis is enough to make a splat big.
    pipeline.set_primitive_from_numpy(
        means=means, log_scales=np.log(scales),
        rot_quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        opacities=np.full(n, 0.8, np.float32), color_logits=np.zeros((n, 3), np.float32))
    cam = simple_camera(width=128, height=128, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0))

    def tile_counts():
        pipeline.rasterize(cam)
        pipeline.device.wait_for_idle()
        return pipeline.buffers.raster.tile_count_per_gaussian.storage.to_numpy().view(np.uint32)[:n]

    median = pipeline.rasterizer.median_log_scale(samples=1024)
    assert math.isclose(median, math.log(0.02), rel_tol=1e-5)
    assert np.all(tile_counts() > 0)
    pipeline.rasterizer.max_log_scale = median + math.log(20.0)
    counts = tile_counts()
    assert np.all(counts[~big] > 0) and np.all(counts[big] == 0)
    pipeline.rasterizer.max_log_scale = None
    assert np.all(tile_counts() > 0)

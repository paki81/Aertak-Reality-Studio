# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Multi-step synthetic convergence guard on both Vulkan and D3D12.

Single-step gradient checks verify instantaneous derivatives; this test runs
real optimization steps (forward -> L1+SSIM loss -> backward -> Adam) on a
self-contained toy scene to catch multi-step optimizer, LR, or gradient-scale
regressions without requiring an external dataset.
"""

from __future__ import annotations

import numpy as np
from _pipeline_testkit import TestPipeline

from engine.common.metrics import psnr
from engine.config.config import AdamLRs, LossConfig
from engine.data.dataset import simple_camera


def _ground_truth_scene() -> dict[str, np.ndarray]:
    means = np.array([
        [-0.35, -0.25, 2.5],
        [0.35, -0.20, 2.7],
        [-0.20, 0.35, 2.4],
        [0.25, 0.30, 2.6],
    ], dtype=np.float32)
    log_scales = np.log(np.array([
        [0.22, 0.18, 0.20],
        [0.20, 0.24, 0.20],
        [0.25, 0.20, 0.20],
        [0.18, 0.22, 0.20],
    ], dtype=np.float32))
    rot_quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (4, 1))
    opacities = np.array([0.85, 0.80, 0.90, 0.75], dtype=np.float32)
    color_logits = np.array([
        [1.4, -1.0, -1.0],
        [-1.0, 1.3, -0.8],
        [-0.8, -0.9, 1.4],
        [1.1, 0.9, -1.0],
    ], dtype=np.float32)
    return {
        "means": means,
        "log_scales": log_scales,
        "rot_quats": rot_quats,
        "opacities": opacities,
        "color_logits": color_logits,
    }


def _perturbed_scene(truth: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    return {
        "means": (truth["means"] + rng.uniform(-0.12, 0.12, truth["means"].shape)).astype(np.float32),
        "log_scales": (truth["log_scales"] + rng.uniform(-0.25, 0.25, truth["log_scales"].shape)).astype(np.float32),
        "rot_quats": truth["rot_quats"].copy(),
        "opacities": np.full_like(truth["opacities"], 0.45),
        "color_logits": np.zeros_like(truth["color_logits"]),
    }


def test_synthetic_scene_converges_over_multiple_steps(gpu_device) -> None:
    size = 32
    camera = simple_camera(
        width=size, height=size,
        eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0), up=(0.0, 1.0, 0.0),
        fovy_degrees=60.0,
    )
    pipeline = TestPipeline(
        device=gpu_device,
        width=size,
        height=size,
        max_splats=32,
        loss_config=LossConfig(ssim_weight=0.2, alpha_weight=0.0),
    )

    truth = _ground_truth_scene()
    pipeline.set_primitive_from_numpy(**truth)
    pipeline.render(camera)
    target = np.clip(pipeline.read_output_image()[..., :3], 0.0, 1.0).astype(np.float32)
    pipeline.targets.set_image(target)

    pipeline.set_primitive_from_numpy(**_perturbed_scene(truth))
    pipeline.render(camera)
    initial_psnr = psnr(np.clip(pipeline.read_output_image()[..., :3], 0.0, 1.0), target)
    pipeline.forward_and_loss(camera)
    initial_loss = pipeline.read_loss()

    lrs = AdamLRs(mean=2e-2, scale=2e-2, rot=5e-3, opacity=5e-2, color=8e-2)
    for _ in range(80):
        pipeline.train_step(camera, lrs=lrs)
    gpu_device.wait_for_idle()

    pipeline.render(camera)
    final_render = np.clip(pipeline.read_output_image()[..., :3], 0.0, 1.0)
    final_psnr = psnr(final_render, target)
    pipeline.forward_and_loss(camera)
    final_loss = pipeline.read_loss()

    params = pipeline.buffers.primitive.values.storage.to_numpy().view(np.float32)
    assert np.isfinite(params).all(), "optimization produced non-finite Gaussian parameters"
    assert final_loss < initial_loss * 0.35, (
        f"loss did not drop enough: {initial_loss:.3f} -> {final_loss:.3f}"
    )
    assert final_psnr - initial_psnr >= 8.0, (
        f"PSNR gain too small: {initial_psnr:.2f} dB -> {final_psnr:.2f} dB"
    )
    assert final_psnr >= 26.0, f"final synthetic PSNR too low: {final_psnr:.2f} dB"

"""What the photos show becomes solid whatever its colour: splats are drawn over black, so a black
surface and a hole look the same to the photometric loss."""
import numpy as np
import pytest

from _pipeline_testkit import TestPipeline
from engine.config.config import AdamLRs, LossConfig
from engine.data import sky
from engine.data.dataset import simple_camera
from engine.frontend.cli import build_parser

SIZE = 48
WEIGHT = build_parser().get_default("w_solid")


def _wall(device, ssim: float, weight: float, opacity: float = 0.2):
    """A see-through grey wall of splats that fills the view, and the camera."""
    x, y = (v.ravel() for v in np.meshgrid(np.linspace(-2, 2, 14), np.linspace(-2, 2, 14)))
    n = len(x)
    pipe = TestPipeline(device=device, width=SIZE, height=SIZE, max_splats=256,
                        loss_config=LossConfig(ssim_weight=ssim, solid_weight=weight))
    pipe.set_primitive_from_numpy(
        means=np.c_[x, y, np.full(n, 3.0)].astype(np.float32), log_scales=np.full((n, 3), np.log(0.25), np.float32),
        rot_quats=np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32), opacities=np.full(n, opacity, np.float32),
        color_logits=np.full((n, 3), -1.0, np.float32))
    return pipe, simple_camera(width=SIZE, height=SIZE, eye=(0, 0, 0), target=(0, 0, 1), up=(0, 1, 0))


@pytest.mark.gpu
@pytest.mark.parametrize("ssim", [0.0, 0.3])
def test_only_learned_pixels_are_made_solid(gpu_device, ssim):
    pipe, camera = _wall(gpu_device, ssim, WEIGHT)
    target = np.random.default_rng(0).integers(0, 255, (SIZE, SIZE, 4)).astype(np.uint8)
    target[..., 3] = 255
    target[:12, :, 3], target[12:20, :, 3] = sky.SKY_ALPHA, sky.IGNORED
    pipe.targets.select(pipe.targets.upload(target))
    pipe.forward_and_loss(camera)
    gpu_device.wait_for_idle()
    drawn = pipe.buffers.raster.output_image.to_numpy()[..., 3]
    grad = pipe.buffers.loss.image_gradient.to_numpy()[..., 3]
    dark = 1.0 - target[..., :3].max(-1) / 255.0    # Bright colours ask for opacity themselves.
    np.testing.assert_allclose(grad[20:], (WEIGHT * np.maximum(0.1, dark ** 3) * (drawn - 1.0))[20:], atol=1e-6)
    assert (grad[:12][drawn[:12] > 0] > 0).all() and (grad[12:20] == 0).all()


@pytest.mark.gpu
@pytest.mark.parametrize("shade", [0, 40, 128, 255])
def test_a_surface_becomes_solid_whatever_its_colour(gpu_device, shade):
    pipe, camera = _wall(gpu_device, 0.3, WEIGHT)
    pipe.targets.set_image(np.full((SIZE, SIZE, 3), shade / 255.0, np.float32))
    for _ in range(1500):
        pipe.train_step(camera, lrs=AdamLRs(mean=1e-3, scale=5e-3, rot=1e-3, opacity=5e-2, color=2e-2))
    gpu_device.wait_for_idle()
    pipe.render(camera)
    out = pipe.read_output_image()[8:-8, 8:-8]
    assert out[..., 3].min() > 0.95
    assert abs(out[..., :3].mean() - shade / 255.0) < 0.03

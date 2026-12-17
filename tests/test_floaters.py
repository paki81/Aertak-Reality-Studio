"""What the viewer hides as floaters: strays, never a surface that something stands or hangs over."""
import numpy as np
import pytest

from engine.frontend.viewer.floaters import visible_mask
from engine.frontend.viewer.workspace import Workspace


def _site(over: np.ndarray, *, scale: float = 1.0, shift=(0.0, 0.0, 0.0)):
    """Flat ground 40 x 40 m with ``over`` standing on it and strays far below, flown at 16 m."""
    rng = np.random.default_rng(0)
    ground = np.c_[rng.uniform(-20, 20, (60_000, 2)), rng.normal(0, 0.02, 60_000)]
    strays = np.c_[rng.uniform(-15, 15, (100, 2)), rng.uniform(-30, -6, 100)]
    x, y = (v.ravel() for v in np.meshgrid(np.linspace(-20, 20, 8), np.linspace(-20, 20, 8)))
    eyes = np.c_[x, y, np.full(len(x), 16.0)]
    means = np.concatenate([ground, over, strays])
    data = {"means": (means * scale + shift).astype(np.float32), "opacities": np.full(len(means), 0.9, np.float32),
            "log_scales": np.full((len(means), 3), np.log(0.05 * scale), np.float32)}
    keep = visible_mask(data, eyes * scale + shift, np.tile([0.0, 0.0, -1.0], (len(eyes), 1)))
    return keep[:len(ground)], keep[len(ground):-len(strays)], keep[-len(strays):]


def _tree() -> np.ndarray:
    d = np.random.default_rng(1).normal(size=(40_000, 3))
    return d / np.linalg.norm(d, axis=1)[:, None] * [4.0, 4.0, 1.5] + [-8.0, 6.0, 6.5]


def _cables() -> np.ndarray:
    rng = np.random.default_rng(2)
    return np.c_[8 + rng.normal(0, 0.1, 20_000), rng.uniform(-20, 20, 20_000), rng.normal(6.5, 0.02, 20_000)]


def _roof() -> np.ndarray:
    rng = np.random.default_rng(3)
    return np.c_[rng.uniform(0, 6.3, 20_000), rng.uniform(0, 5.1, 20_000), rng.normal(5.0, 0.02, 20_000)]


@pytest.mark.parametrize("over", [_tree, _cables, _roof])
@pytest.mark.parametrize("scale, shift", [(1.0, (0, 0, 0)), (0.01, (3, -2, 5)), (40.0, (0, 0, 900))])
def test_the_ground_under_something_taller_is_shown_and_strays_are_not(over, scale, shift):
    ground, above, strays = _site(over(), scale=scale, shift=shift)
    assert ground.all() and above.all()
    assert not strays.any()


def test_a_tower_taller_than_the_flight_is_shown():
    rng = np.random.default_rng(4)
    tower = np.c_[rng.uniform(-1, 1, (20_000, 2)), rng.uniform(0, 22, 20_000)]
    ground, above, strays = _site(tower)
    assert ground.all() and above.all() and not strays.any()


def test_only_a_see_through_splat_is_haze():
    rng = np.random.default_rng(5)
    means = np.c_[rng.uniform(-5, 5, (4000, 2)), np.zeros(4000)].astype(np.float32)
    logs = np.full((4000, 3), np.log(0.05), np.float32)
    logs[:2] = np.log([2.0, 2.0, 0.01])
    opacities = np.full(4000, 0.9, np.float32)
    opacities[1] = 0.1
    eyes = np.array([[0, 0, 8.0], [1, 0, 8.0], [0, 1, 8.0]])
    keep = visible_mask({"means": means, "opacities": opacities, "log_scales": logs}, eyes)
    assert keep[0] and not keep[1]


def test_floaters_are_shown_unless_asked():
    assert Workspace(rig=None).hide_floaters is False

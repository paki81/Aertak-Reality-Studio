"""The baseline script's comparison: what it must ignore, and what it must find."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from engine.sfm.reference import so3_exp
from engine.survey import colmap_io as io

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import baseline  # noqa: E402


def _model(path: Path, rotations: np.ndarray, centres: np.ndarray, suffix: str = ".JPG") -> Path:
    n = len(centres)
    io.write_model(io.Model(names=[f"photo_{i}{suffix}" for i in range(n)], image_ids=list(range(1, n + 1)),
                            camera_ids=[1] * n, rotations=rotations, centres=centres, points=np.zeros((1, 3)),
                            colours=np.zeros((1, 3), np.uint8),
                            cameras_bin=io.write_cameras([(1, 1, 100, 100, (90.0, 90.0, 50.0, 50.0))])), path)
    return path


@pytest.fixture
def cameras() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    return so3_exp(rng.normal(size=(12, 3))), rng.uniform(-50.0, 50.0, (12, 3))


def test_another_frame_and_scale_is_the_same_alignment(tmp_path, cameras) -> None:
    rotations, centres = cameras
    turn = so3_exp(np.array([[0.3, -1.1, 0.7]]))[0]
    ref = _model(tmp_path / "a" / "sparse" / "0", rotations, centres)
    run = _model(tmp_path / "b", rotations @ turn.T, 0.04 * centres @ turn.T + [500.0, -20.0, 3.0], ".png")
    result = baseline.compare(tmp_path / "a", run)
    assert ref.is_dir() and result["photos_compared"] == 12 and not result["missing"]
    assert result["position"]["max"] < 1e-8 and result["rotation_deg"]["max"] < 1e-6
    assert result["scale"] == pytest.approx(25.0)


def test_a_moved_and_a_turned_camera_are_found(tmp_path, cameras) -> None:
    rotations, centres = cameras
    ref = _model(tmp_path / "a", rotations, centres)
    moved, turned = centres.copy(), rotations.copy()
    moved[4, 2] += 1.0
    turned[7] = so3_exp(np.radians([[0.0, 0.5, 0.0]]))[0] @ turned[7]
    result = baseline.compare(ref, _model(tmp_path / "b", turned, moved))
    assert result["position"]["worst"] == "photo_4" and 0.7 < result["position"]["max"] < 1.0
    assert result["rotation_deg"]["worst"] == "photo_7"
    assert 0.3 < result["rotation_deg"]["max"] < 1.2


def test_photos_left_out_are_named(tmp_path, cameras) -> None:
    rotations, centres = cameras
    result = baseline.compare(_model(tmp_path / "a", rotations, centres),
                              _model(tmp_path / "b", rotations[:10], centres[:10]))
    assert result["photos_compared"] == 10 and result["missing"] == ["photo_10", "photo_11"]


def test_a_turn_shared_by_every_photo_is_told_apart(tmp_path, cameras) -> None:
    rotations, centres = cameras
    lens = so3_exp(np.radians([[0.0, 0.2, 0.0]]))[0]
    result = baseline.compare(_model(tmp_path / "a", rotations, centres),
                              _model(tmp_path / "b", lens @ rotations, centres))
    assert result["rotation_common_deg"] == pytest.approx(0.2)
    assert result["rotation_deg"]["median"] == pytest.approx(0.2) and result["rotation_rest_deg"]["max"] < 1e-6

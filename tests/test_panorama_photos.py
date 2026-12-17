# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""360 panoramas around the alignment: which photos are panoramas, the pictures training gets of them,
and what keeps the six of one photo together."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from engine.data import sky
from engine.frontend.scene import holdout_split
from engine.sfm import cube
from engine.sfm.undistort import undistort_model
from engine.survey import colmap_io as io
from engine.survey import tiles
from engine.survey.photos import read_photo


def sphere(width: int = 768, seed: int = 0) -> np.ndarray:
    """A panorama of a smooth colour field over all directions: its edges meet, its poles are even."""
    lon = ((np.arange(width) + 0.5) / width - 0.5) * 2 * np.pi
    lat = ((np.arange(width // 2) + 0.5) / (width // 2) - 0.5) * np.pi
    d = np.stack([np.cos(lat)[:, None] * np.sin(lon), np.repeat(np.sin(lat)[:, None], width, 1),
                  np.cos(lat)[:, None] * np.cos(lon)], -1)
    waves = np.random.default_rng(seed).normal(0, 14, (3, 3))
    return (127 + 120 * np.sin(d @ waves.T)).astype(np.uint8)


def save(path, picture, xmp: dict | None = None):
    data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 98])[1].tobytes()
    if xmp:
        block = b"http://ns.adobe.com/xap/1.0/\0" + "".join(f'GPano:{k}="{v}" ' for k, v in xmp.items()).encode()
        data = data[:2] + b"\xff\xe1" + (len(block) + 2).to_bytes(2, "big") + block + data[2:]
    path.write_bytes(data)
    return path


def kind(path, which: str = "auto") -> str:
    photo = read_photo(path, path.parent, need_gps=False, panoramas=which)
    return "whole" if photo.panorama else "part" if photo.partial else ""


def test_panoramas_are_recognized(tmp_path):
    whole = sphere()
    plain = save(tmp_path / "plain.jpg", whole)
    crop = save(tmp_path / "crop.jpg", cv2.resize(whole[100:300, 80:480], (768, 384)))
    wide = save(tmp_path / "wide.jpg", whole[:300])
    assert [kind(p) for p in (plain, crop, wide)] == ["whole", "", ""]
    assert [kind(p, "all") for p in (plain, crop, wide)] == ["whole", "whole", ""]
    assert kind(plain, "never") == ""


def test_the_file_says_whether_a_panorama_is_whole(tmp_path):
    said = {"ProjectionType": "equirectangular", "FullPanoWidthPixels": 768, "FullPanoHeightPixels": 384}
    noise = np.random.default_rng(0).integers(0, 256, (384, 768, 3), np.uint8)
    whole = save(tmp_path / "whole.jpg", noise, said)
    part = save(tmp_path / "part.jpg", noise, {**said, "FullPanoHeightPixels": 900, "CroppedAreaImageHeightPixels": 384})
    assert kind(whole) == "whole" and kind(part) == "part"
    assert kind(whole, "never") == ""


def test_a_panorama_becomes_six_photos_at_one_place(tmp_path):
    original = tmp_path / "p.png"
    cv2.imwrite(str(original), sphere())
    tile, _ = cube.sheet_tile(768)
    turn = cube.ROTATIONS[1] @ cube.ROTATIONS[4]
    images = tmp_path / "images"
    images.mkdir()
    cv2.imwrite(str(images / "a.jpg"), sphere(200)[:80, :100])
    model = io.Model(names=["p.360.png", "a.jpg"], image_ids=[1, 2], rotations=np.stack([turn, np.eye(3)]),
                     centres=np.array([[1.0, 2, 3], [4, 5, 6]]), camera_ids=[1, 2], points=np.zeros((0, 3)),
                     colours=np.zeros((0, 3), np.uint8), cameras_bin=io.write_cameras([
                         (1, cube.CUBE, tile, tile, tuple(cube.camera_params(tile))),
                         (2, 4, 100, 80, (90.0, 90, 50, 40, 0, 0, 0, 0))]))
    io.write_model(model, tmp_path / "sparse")
    seen = []
    undistort_model(tmp_path / "sparse", images, tmp_path / "out", 200, lambda k, n: seen.append((k, n)),
                    originals={"p.360.png": original})
    out = io.read_model(tmp_path / "out" / "sparse")
    assert seen == [(1, 2), (2, 2)]
    faces = [cube.face_name("p.360.png", k) for k in range(6)]
    assert sorted(out.names) == sorted([*faces, "a.jpg"])
    at = [out.names.index(name) for name in faces]
    assert np.allclose(out.centres[at], [1, 2, 3]) and np.allclose(out.centres[out.names.index("a.jpg")], [4, 5, 6])
    assert np.allclose(out.rotations[at], cube.ROTATIONS @ turn, atol=1e-6)
    cameras = {c[0]: c for c in io.read_cameras(out.cameras_bin)}
    size = cameras[1][2]
    assert size == cube.face_size(768, 200) and np.allclose(cameras[1][4], size / 2)
    for name in faces:
        assert cv2.imread(str(tmp_path / "out" / "images" / name)).shape == (size, size, 3)


def test_a_panorama_is_held_out_whole():
    names = [cube.face_name(f"{p}.360.jpg", k) for p in "abcd" for k in range(6)] + ["e.jpg"]
    test, train = holdout_split(len(names), 4, True, names)
    assert test == [*range(6), 24] and train == list(range(6, 24))
    assert holdout_split(9, 8, True) == ([0, 8], list(range(1, 8)))


def test_tiles_count_panoramas_as_photos_and_not_as_six():
    names = [cube.face_name(f"{p}.360.jpg", k) for p in "ab" for k in range(6)] + ["c.jpg"]
    assert tiles.load(names) == 2 * tiles.PANORAMA + 1
    looks = np.column_stack([np.arange(80.0), np.zeros(80)])
    parts = tiles.split(looks, 100, np.full(80, 2))
    assert [len(p[0]) for p in parts] == [40, 40]


def test_the_sky_straight_up_may_fill_the_picture():
    sure = np.full((32, 32), 5, np.int8)
    assert sky.supported(sure) is None
    assert (sky.supported(sure, overhead=True) > 0).all()


@pytest.mark.parametrize("degrees", [0, 30])
def test_training_reads_what_is_hidden_below(tmp_path, degrees):
    cube.hidden_in.cache_clear()
    assert cube.hidden_in(tmp_path, 64) is None
    cube.hidden_in.cache_clear()
    (tmp_path / cube.BELOW_FILE).write_text(json.dumps({"hide_below": degrees}))
    hidden = cube.hidden_in(tmp_path, 64)
    if not degrees:
        assert hidden is None
        return
    assert hidden[5, 32, 32] and not hidden[5, 0, 0] and not hidden[:5].any()


def test_a_panorama_levels_the_survey_like_a_photo_straight_down():
    turned = cube.looking_down(np.eye(3)[None])[0]
    assert np.allclose(turned[2], [0, 1, 0])  # Its axis is the panorama's down.
    assert np.allclose(turned @ turned.T, np.eye(3)) and np.linalg.det(turned) > 0

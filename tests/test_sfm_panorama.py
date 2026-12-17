# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Panoramas: the cube's geometry, one pose per panorama in the adjustment, the tracks, the
verification and the start from rays, on synthetic scenes with known answers."""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from engine.sfm import cube, mapper
from engine.sfm import reference as ref
from engine.sfm.bundle import bundle_adjust
from engine.sfm.state import SceneState
from engine.sfm.tracks import Tracks

TILE, FOCAL = cube.sheet_tile(4096)
PHOTO = np.array([900.0, 905.0, 600.0, 450.0, -0.05, 0.02, 0.001, -0.001])
SIZE = (1200, 900)
MIDDLE = np.array([40.0, -25.0, 3.0])


def make_scene(seed: int, panoramas: int = 8, photos: int = 6, n_points: int = 500, noise: float = 0.4,
               photo=PHOTO):
    """Panoramas, then ordinary photos, inside a cloud of points; every image's keypoints are its
    visible points in order."""
    rng = np.random.default_rng(seed)
    n = panoramas + photos
    params = np.stack([cube.camera_params(TILE), photo])
    camera = np.r_[np.zeros(panoramas, int), np.ones(photos, int)]
    rotations = ref.so3_exp(rng.normal(0, 1.0, (n, 3)))
    centres = MIDDLE + rng.uniform(-3, 3, (n, 3))
    ways = rng.normal(size=(n_points, 3))
    points = MIDDLE + ways / np.linalg.norm(ways, axis=1, keepdims=True) * rng.uniform(6, 14, (n_points, 1))
    translations = -np.einsum("nij,nj->ni", rotations, centres)
    keypoints, faces, owner = [], [], []
    for i in range(n):
        x = points @ rotations[i].T + translations[i]
        face = cube.face_of(x) if i < panoramas else np.zeros(n_points, int)
        x = np.einsum("nij,nj->ni", cube.ROTATIONS[face], x)
        xy, valid = ref.project("OPENCV", np.repeat(params[camera[i]][None], n_points, 0), x)[:2]
        if i >= panoramas:
            valid = valid & (xy > 0).all(1) & (xy < SIZE).all(1) & (np.abs(x[:, 0] / x[:, 2]) < 0.8)
        ids = np.flatnonzero(valid & (rng.random(n_points) < 0.8))
        keypoints.append(xy[ids] + rng.normal(0, noise, (len(ids), 2)))
        faces.append(face[ids] if i < panoramas else None)
        owner.append(ids)
    return SimpleNamespace(params=params, camera=camera, rotations=rotations, translations=translations,
                           centres=centres, points=points, keypoints=keypoints, faces=faces, owner=owner, n=n,
                           panoramas=panoramas)


def observations(s):
    image = np.concatenate([np.full(len(o), i) for i, o in enumerate(s.owner)])
    point = np.concatenate(s.owner)
    xy = np.concatenate(s.keypoints)
    face = np.concatenate([np.zeros(len(o), int) if f is None else f for o, f in zip(s.owner, s.faces)])
    order = np.argsort(point, kind="stable")
    return image[order], point[order], xy[order], face[order]


def pairs_of(s):
    out = []
    for i in range(s.n):
        for j in range(i + 1, s.n):
            _, a, b = np.intersect1d(s.owner[i], s.owner[j], return_indices=True)
            if len(a) >= 15:
                out.append((i, j, np.stack([a, b], 1)))
    return out


# --- the cube ------------------------------------------------------------------------------------


def test_the_shader_and_python_hold_the_same_cube():
    text = (Path(__file__).parents[1] / "shaders/sfm/camera.slang").read_text(encoding="utf-8")
    table = text[text.index("FACES[6]"):text.index("};", text.index("FACES[6]"))]
    values = [[float(v) for v in m.split(",")] for m in re.findall(r"float3x3\(([^)]*)\)", table)]
    np.testing.assert_array_equal(np.array(values).reshape(6, 3, 3), cube.ROTATIONS)
    np.testing.assert_allclose(np.linalg.det(cube.ROTATIONS), 1.0)


@pytest.mark.parametrize("width", [512, 2048, 4096, 5760, 8192, 11904])
def test_the_sheet_says_its_own_focal_length(width):
    tile, focal = cube.sheet_tile(width)
    assert cube.focal_of(tile) == focal and 2 * focal <= cube.MAX_FACE
    assert focal <= width / (2 * np.pi)


def test_directions_survive_the_sheet():
    d = np.random.default_rng(0).normal(size=(2000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    face = cube.face_of(d)
    x = np.einsum("nij,nj->ni", cube.ROTATIONS[face], d)
    xy = FOCAL * x[:, :2] / x[:, 2:] + TILE / 2
    corner = np.array([cube.tile_corner(f, TILE) for f in face])
    local, got = cube.from_sheet(xy + corner, TILE)
    np.testing.assert_array_equal(got, face)
    np.testing.assert_allclose(cube.rays(local, got, TILE, FOCAL), d, atol=1e-9)


def test_faces_show_what_the_panorama_shows():
    def colour(d):  # A smooth picture of the direction itself.
        return 127.5 + 100 * d

    width, height = 1024, 512
    across = ((np.arange(width) + 0.5) / width - 0.5) * 2 * np.pi
    down = ((np.arange(height) + 0.5) / height - 0.5) * np.pi
    a, b = np.meshgrid(across, down)
    d = np.stack([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)], -1)
    panorama = np.rint(colour(d)).astype(np.uint8)
    size = cube.face_size(width, 4000)
    v, u = np.mgrid[0:size, 0:size].reshape(2, -1) + 0.5
    for face, got in enumerate(cube.cut(panorama, size, size / 2)):
        want = colour(cube.rays(np.column_stack([u, v]), np.full(len(u), face), size, size / 2))
        assert np.abs(got.reshape(-1, 3).astype(float) - want).max() < 2.0


def test_names_tell_the_photo_and_the_face():
    name = cube.photo_name("trip/a b.1.jpg")
    assert name == "trip/a b.1.360.jpg" and cube.original_name(name) == "trip/a b.1.jpg"
    assert cube.original_name("trip/a.jpg") == "trip/a.jpg"
    assert cube.split_name(cube.face_name(name, 5)) == (name, 5)
    assert cube.split_name("front/a.jpg") == ("front/a.jpg", None)
    names = [cube.face_name(name, 0), "x.jpg", cube.face_name(name, 1)]
    assert cube.photo_groups(names) == [[0, 2], [1]]


def test_the_part_below_is_a_cone_around_the_feet():
    hidden = cube.hidden_below(100, 50.0, 30.0)
    assert cube.hidden_below(100, 50.0, 0.0) is None
    assert hidden[5, 50, 50] and not hidden[5, 1, 50] and not hidden[:5].any()
    wide = cube.hidden_below(100, 50.0, 60.0)
    assert wide[0, 99, 50] and not wide[0, 50, 50] and not wide[4].any()


# --- the adjustment ------------------------------------------------------------------------------


def test_residuals_and_derivatives_match_the_reference(gpu_device):
    s = make_scene(1)
    image, point, xy, face = observations(s)
    origin = s.centres.mean(0)  # The GPU's derivatives are about the state's origin.
    state = SceneState(gpu_device, "OPENCV", s.params, s.camera, s.rotations, s.translations, s.points,
                       image, point, xy)
    state.set_observations(image, point, xy, face)
    r, valid, jc, jp = state.jacobians()
    local = s.translations + s.rotations @ origin
    want = ref.residuals("OPENCV", s.params, s.rotations, local, s.points - origin, s.camera, image, point, xy,
                         True, face)
    assert valid.all() and want[1].all() and (face > 0).any()
    np.testing.assert_allclose(r, want[0], atol=2e-3)
    np.testing.assert_allclose(jc, want[2], rtol=1e-4, atol=1e-2)
    np.testing.assert_allclose(jp, want[3], rtol=1e-4, atol=1e-2)


@pytest.mark.parametrize("implicit", [False, True])
def test_the_adjustment_gives_each_panorama_one_pose(gpu_device, implicit):
    s = make_scene(2)
    image, point, xy, face = observations(s)
    rng = np.random.default_rng(3)
    rotations = ref.so3_exp(rng.normal(0, 3e-3, (s.n, 3))) @ s.rotations
    translations = s.translations + rng.normal(0, 0.03, (s.n, 3))
    points = s.points + rng.normal(0, 0.03, s.points.shape)
    constant = np.arange(s.n) == 0
    known = np.array([True, False])
    free = [0, 1, 4, 5]
    best, _ = ref.bundle_adjust("OPENCV", s.params, s.camera, rotations, translations, points, image, point, xy,
                                free, constant, [(1, 0)], known, 200, 1e-14, 1e-10, obs_face=face)
    problem = ref.Problem("OPENCV", s.params, s.camera, image, point, xy, free, constant, [(1, 0)], known, face)
    state = SceneState(gpu_device, "OPENCV", s.params, s.camera, rotations, translations, points, image, point, xy)
    state.set_observations(image, point, xy, face)
    more = dict(direct_max=0, cg_max_iterations=500, eta=0.01) if implicit else {}
    bundle_adjust(state, free, constant, [(1, 0)], known, max_iterations=60, function_tolerance=1e-7, **more)
    minimum = problem.evaluate(best)
    cost = problem.evaluate((state.rotations, state.translations, state.params, state.read_points()))
    assert cost - minimum < 1e-5 * minimum
    np.testing.assert_array_equal(state.params[0], s.params[0])
    centres = -np.einsum("nji,nj->ni", state.rotations, state.translations)
    assert np.linalg.norm(centres + np.einsum("nji,nj->ni", best[0], best[1]), axis=1).max() < 2e-3


def test_two_sights_of_a_point_in_one_panorama_both_count(gpu_device):
    s = make_scene(7, panoramas=6, photos=0)
    image, point, xy, face = observations(s)
    twice = np.random.default_rng(0).random(len(image)) < 0.2  # As when two tracks merge.
    order = np.argsort(np.r_[point, point[twice]], kind="stable")
    image, point, face = (np.r_[v, v[twice]][order] for v in (image, point, face))
    xy = np.concatenate([xy, xy[twice] + 0.5])[order]
    constant = np.arange(s.n) == 0
    start = s.translations + np.random.default_rng(1).normal(0, 0.02, (s.n, 3))
    args = (s.params, s.camera, s.rotations, start, s.points, image, point, xy)
    best, _ = ref.bundle_adjust("OPENCV", *args, [], constant, [(1, 0)], None, 200, 1e-14, 1e-10, obs_face=face)
    problem = ref.Problem("OPENCV", s.params, s.camera, image, point, xy, [], constant, [(1, 0)], None, face)
    state = SceneState(gpu_device, "OPENCV", *args)
    state.set_observations(image, point, xy, face)
    bundle_adjust(state, [], constant, [(1, 0)], max_iterations=40, function_tolerance=1e-7)
    minimum = problem.evaluate(best)
    cost = problem.evaluate((state.rotations, state.translations, state.params, state.read_points()))
    assert cost - minimum < 1e-5 * minimum


def test_tracks_see_the_faces_as_the_reference_sees_separate_photos(gpu_device):
    s = make_scene(4)
    rng = np.random.default_rng(5)
    for xy in s.keypoints:  # Some keypoints far off.
        wrong = rng.random(len(xy)) < 0.03
        xy[wrong] += rng.uniform(-60, 60, (wrong.sum(), 2))
    for i in range(s.n):  # By face, so that the reference's photos keep the same keypoint numbers.
        if s.faces[i] is not None:
            order = np.argsort(s.faces[i], kind="stable")
            s.keypoints[i], s.faces[i], s.owner[i] = s.keypoints[i][order], s.faces[i][order], s.owner[i][order]
    pairs = pairs_of(s)
    offsets = np.cumsum([0] + [len(k) for k in s.keypoints])
    matches = np.concatenate([m + offsets[[i, j]] for i, j, m in pairs])
    which = np.repeat(np.arange(len(pairs)), [len(m) for *_, m in pairs])
    sizes = np.array([(TILE, TILE)] * s.panoramas + [SIZE[::-1]] * (s.n - s.panoramas))
    state = SceneState(gpu_device, "OPENCV", s.params, s.camera, s.rotations, s.translations, np.zeros((0, 3)),
                       np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)))
    gpu = Tracks(state, s.keypoints, matches, which, [(i, j) for i, j, _ in pairs], sizes, faces=s.faces)

    turns, shifts = gpu.view_poses()
    views, flat = gpu.view_image, np.concatenate(s.keypoints)
    first = np.array([np.flatnonzero(views == i)[0] for i in range(s.n)])
    cpu = ref.TrackState("OPENCV", s.params, s.camera[views], turns, shifts,
                         [flat[gpu.view_of == v] for v in range(len(views))], matches, which,
                         [(first[i], first[j]) for i, j, _ in pairs], sizes[views])
    everything = np.ones(s.n, bool)
    gpu.triangulate_images(everything)
    cpu.triangulate_images(everything[views])
    for step in ("complete_tracks", "merge_tracks", "retriangulate", "filter_points", "filter_negative_depth"):
        assert getattr(gpu, step)() == getattr(cpu, step)(), step
    point_of, xyz, alive = gpu.read()
    np.testing.assert_array_equal(point_of, cpu.point_of)
    np.testing.assert_allclose(xyz[alive], cpu.xyz[cpu.alive], rtol=0, atol=1e-6)
    good = point_of >= 0
    assert good.mean() > 0.8
    assert np.median(np.linalg.norm(xyz[point_of[good]] - s.points[np.concatenate(s.owner)[good]], axis=1)) < 0.03


# --- pairs and the start ---------------------------------------------------------------------------


def test_pairs_with_panoramas_are_verified_all_around(gpu_device):
    from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
    from engine.backend.compute.kernels import KernelLibrary
    from engine.sfm.features import Features
    from engine.sfm.matching import DEGENERATE, Matcher
    from engine.sfm.state import _USAGE

    photo = make_scene(8, panoramas=3, photos=3, n_points=4000, noise=0.3, photo=np.r_[PHOTO[:4], np.zeros(4)])
    rng = np.random.default_rng(9)
    looks = rng.integers(0, 60, (4000, 128), dtype=np.uint8)  # One descriptor per point, norm 512.
    looks = np.rint(looks / np.linalg.norm(looks, axis=1, keepdims=True) * 512).clip(0, 255).astype(np.uint8)
    features, owners = [], []
    for i in range(photo.n):
        xy, owner = photo.keypoints[i].copy(), photo.owner[i].copy()
        lost = rng.random(len(owner)) < 0.25  # Matched by look, yet elsewhere.
        if i == 1 or i >= 3:
            xy[lost] = xy[rng.permutation(len(xy))[:lost.sum()]]
            if photo.faces[i] is not None:
                photo.faces[i][lost] = rng.integers(0, 6, lost.sum())
        else:
            lost[:] = False
        if photo.faces[i] is not None:
            xy = xy + np.array([cube.tile_corner(f, TILE) for f in photo.faces[i]])
        data = looks[owner]
        buffer = gpu_device.create_buffer(size=data.nbytes, usage=_USAGE)
        buffer.copy_from_numpy(data.copy())
        features.append(Features(np.column_stack([xy, np.zeros((len(xy), 4))]).astype(np.float32), buffer))
        owners.append((owner, lost))
    sizes = np.array([(3 * TILE, 2 * TILE)] * 3 + [SIZE] * 3)
    matcher = Matcher(CommandRecorder(GpuRuntime(gpu_device)), KernelLibrary(gpu_device))
    pairs = np.array([(0, 1), (0, 2), (0, 3), (4, 2)])
    found = matcher.match(features, sizes, pairs, sheets=np.arange(6) < 3)
    for (i, j), r in zip(pairs, found):
        assert r.config != DEGENERATE and len(r.matches) >= 30
        (a, lost_a), (b, lost_b) = owners[i], owners[j]
        true = (a[r.matches[:, 0]] == b[r.matches[:, 1]]) & ~lost_a[r.matches[:, 0]] & ~lost_b[r.matches[:, 1]]
        kept = np.zeros(len(r.matches), bool)
        kept[r.inliers] = True
        assert kept[true].mean() > 0.97, (i, j)
        assert kept[~true].sum() <= 0.15 * max(1, (~true).sum()) + 2, (i, j)


def seen_pair(rng, kind: str, n: int = 900, noise: float = 0.5, focal: float = 900.0):
    """Directions of points in two panoramas with a known pose between them; a few far off."""
    R = ref.so3_exp(rng.normal(0, 1.2, (1, 3)))[0]
    centre = rng.normal(0, 1, 3)
    centre[2] = abs(centre[2]) * 0.3
    if kind == "ground":  # 20 below, nearly flat: a perfect plane allows two poses.
        x = np.column_stack([rng.uniform(-40, 40, (n, 2)), rng.normal(-20, 1.0, n)])
        centre *= 4
    else:
        x = rng.normal(size=(n, 3))
        x *= rng.uniform(5, 25, (n, 1)) / np.linalg.norm(x, axis=1, keepdims=True)
    a, b = x, (x - centre) @ R.T
    a, b = (v / np.linalg.norm(v, axis=1, keepdims=True) + rng.normal(0, noise / focal, v.shape) for v in (a, b))
    b[:n // 30] = rng.normal(size=(n // 30, 3))
    a, b = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (a, b))
    way = R @ -centre
    return a, b, R, way / np.linalg.norm(way)


def test_the_gpu_and_the_processor_find_the_same_pose_from_rays(gpu_device):
    from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
    from engine.backend.compute.kernels import KernelLibrary
    from engine.sfm.rays import PairPoses, pose_from_rays

    rng = np.random.default_rng(11)
    cases = [seen_pair(rng, "ground" if k % 2 else "around", n) for k, n in enumerate([900, 900, 40, 60, 3000, 2500] * 4)]
    rays = {2 * k + side: case[side] for k, case in enumerate(cases) for side in (0, 1)}
    pairs = [(2 * k, 2 * k + 1, np.repeat(np.arange(len(c[0]))[:, None], 2, 1)) for k, c in enumerate(cases)]
    found = PairPoses(CommandRecorder(GpuRuntime(gpu_device)), KernelLibrary(gpu_device)).find(
        rays, pairs, np.full(len(rays), 900.0), 2.0)
    for k, ((a, b, R, way), (gR, gt, gfits)) in enumerate(zip(cases, found)):
        cR, ct, cfits = pose_from_rays(a, b, 2.0, (900.0, 900.0))
        loose = 1.0 if len(a) > 500 else 4.0
        for name, r, t, fits in (("gpu", gR, gt, gfits), ("cpu", cR, ct, cfits)):
            assert np.degrees(np.linalg.norm(mapper._log((r @ R.T)[None]))) < 0.15 * loose, (name, k)
            assert np.degrees(np.arccos(np.clip(t @ way, -1, 1))) < 1.0 * loose, (name, k)
            assert fits.mean() > 0.9, (name, k)
        assert np.degrees(np.linalg.norm(mapper._log((gR @ cR.T)[None]))) < 0.02, k
        assert (gfits != cfits).mean() < 0.02, k


def soft_panorama(width: int) -> np.ndarray:
    noise = np.random.default_rng(3).integers(0, 256, (width // 32, width // 16, 3), np.uint8)
    noise = np.concatenate([noise, noise[:, :1]], 1)
    return cv2.resize(noise, (width, width // 2), interpolation=cv2.INTER_CUBIC)


@pytest.mark.parametrize("width, size", [(1024, 400), (2048, 300)])
def test_the_gpu_cuts_the_faces_the_processor_cuts(gpu_device, width, size):
    """At the panorama's own sharpness, and reduced first."""
    from types import SimpleNamespace

    from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
    from engine.backend.compute.kernels import KernelLibrary
    from engine.sfm.cutting import GpuCutter

    panorama = soft_panorama(width)
    gpu = SimpleNamespace(commands=CommandRecorder(GpuRuntime(gpu_device)), kernels=KernelLibrary(gpu_device))
    for k, (a, b) in enumerate(zip(GpuCutter(gpu).cut(panorama, size, size / 2), cube.cut(panorama, size, size / 2))):
        off = np.abs(a.astype(int) - b.astype(int))  # OpenCV samples at whole 32nds of a pixel.
        assert off.mean() < 0.6 and np.percentile(off, 99.9) <= 4, (cube.FACES[k], off.mean(), off.max())


def test_panoramas_are_cut_in_processes_without_a_gpu(tmp_path):
    from engine.sfm.cutting import Cut, cut_all

    panorama, done = soft_panorama(512), []
    cv2.imwrite(str(tmp_path / "p.png"), panorama)
    tile, focal = cube.sheet_tile(512)
    jobs = [Cut(tmp_path / "p.png", tile, focal, (tmp_path / "sheet.jpg",)),
            Cut(tmp_path / "p.png", 160, 80.0, tuple(tmp_path / "faces" / f"{f}.jpg" for f in cube.FACES))]
    cut_all(jobs, None, done.append)
    assert done == [1, 2]
    assert cv2.imread(str(tmp_path / "sheet.jpg")).shape == (2 * tile, 3 * tile, 3)
    for name, face in zip(cube.FACES, cube.cut(panorama, 160, 80.0)):
        got = cv2.imread(str(tmp_path / "faces" / f"{name}.jpg")).astype(int)
        assert np.abs(got - face).mean() < 4, name


class FakeSurvey:
    """What the mapper reads of ``engine.sfm.survey.Survey``."""

    def __init__(self, s):
        self.names = [str(i) for i in range(s.n)]
        self.kp, self.faces, self.params, self.cameras = s.keypoints, s.faces, s.params, s.camera
        self.pairs, self.groups = pairs_of(s), [np.arange(s.n)]

    def bearings(self, photo):
        from engine.sfm.survey import Survey
        return Survey.bearings(self, photo)


def test_the_matches_alone_place_panoramas_with_photos_among_them():
    from engine.sfm.survey import similarity
    s = make_scene(6, panoramas=12, photos=4, n_points=4000, noise=0.5, photo=np.r_[PHOTO[:4], np.zeros(4)])
    sv = FakeSurvey(s)
    edges = mapper.relative_poses(sv, np.arange(s.n))
    assert {(e.i < 12, e.j < 12) for e in edges} >= {(True, True), (True, False)}
    for e in edges:
        off = mapper._log((e.rotation @ s.rotations[e.i] @ s.rotations[e.j].T)[None])
        assert np.degrees(np.linalg.norm(off)) < 1.0, (e.i, e.j)
        way = s.rotations[e.j] @ (s.centres[e.i] - s.centres[e.j])
        assert e.direction @ way / np.linalg.norm(way) > 0.99, (e.i, e.j)
    _, pos, ok = mapper.start(sv, say=lambda _: None)
    assert ok.all()
    scale, turn, shift, _ = similarity(pos, s.centres)
    assert np.linalg.norm(scale * pos @ turn.T + shift - s.centres, axis=1).max() < 0.1

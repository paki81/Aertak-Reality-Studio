"""Photos without GPS: aligned from the matches alone, in a level frame with no coordinate system."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from engine.survey import align as A
from engine.survey.frame import SiteFrame
from engine.survey.pairs import ALL_PAIRS_UP_TO, UNLOCATED_WINDOW, PhotoSet
from engine.survey.photos import read_photo


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * k + (1 - c) * k @ k


def test_unplaced_frame_has_no_crs():
    f = SiteFrame.unplaced()
    assert f.local and f.crs == "local"
    assert SiteFrame.from_json(f.to_json()).local
    with pytest.raises(ValueError):
        f.to_lonlat(0.0, 0.0)
    assert not SiteFrame.around(45.0, 10.0, 100.0).local


def test_read_photo_without_gps(tmp_path: Path):
    path = tmp_path / "a.jpg"
    Image.new("RGB", (8, 8)).save(path)
    assert read_photo(path) is None
    p = read_photo(path, need_gps=False)
    assert p is not None and not p.located


@pytest.mark.parametrize("tilt", [0.0, 35.0, 170.0])
def test_level_turns_cameras_up(tilt):
    # Nadir cameras 30 m over a ground plane, in a frame tilted and scaled at random.
    rng = np.random.default_rng(1)
    nadir = np.diag([1.0, -1.0, -1.0])  # camera z looks down, x level
    centres = np.c_[rng.uniform(0, 100, (20, 2)), np.full(20, 30.0)]
    ground = np.c_[rng.uniform(0, 100, (200, 2)), np.zeros(200)]
    r = _rot(np.array([1.0, 0.0, 0.0]), tilt) @ _rot(np.array([0.0, 0.0, 1.0]), 40.0)
    s = 0.07
    rotations = np.array([nadir @ _rot(np.array([0.0, 0.0, 1.0]), h).T @ r.T for h in rng.uniform(0, 360, 20)])
    fit = A.level(s * centres @ r.T, rotations, ground=s * ground @ r.T)
    placed, floor = fit.apply(s * centres @ r.T), fit.apply(s * ground @ r.T)
    assert fit.local and fit.trusted
    assert np.allclose(placed[:, 2], placed[0, 2]) and placed[0, 2] > 0
    assert abs(np.median(floor[:, 2])) < 1e-6
    assert np.allclose(placed[:, :2].mean(axis=0), 0.0, atol=1e-9)


def test_level_one_heading():
    # A straight line flown with one heading: the x axes alone do not fix up.
    r = _rot(np.array([0.0, 1.0, 0.0]), 50.0)
    nadir = np.diag([1.0, -1.0, -1.0])
    centres = np.c_[np.zeros(10), np.arange(10.0), np.full(10, 30.0)] @ r.T
    fit = A.level(centres, np.tile(nadir @ r.T, (10, 1, 1)))
    assert np.allclose(fit.rotation @ r @ [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], atol=1e-9)


def test_level_sets_spacing():
    centres = np.c_[np.arange(10) * 0.5, np.zeros(10), np.ones(10)]
    rotations = np.tile(np.diag([1.0, -1.0, -1.0]), (10, 1, 1))
    fit = A.level(centres, rotations, spacing=5.0)
    assert fit.scale == pytest.approx(10.0)


def _photos(n):
    from engine.survey.photos import Photo
    return [Photo(name=f"p{i:03d}.jpg", path=Path(f"p{i:03d}.jpg"), lat=float("nan"), lon=float("nan"),
                  alt=float("nan"), width=8, height=8, stream="s", order=i) for i in range(n)]


def test_unlocated_pairs():
    small = PhotoSet()
    ps = _photos(10)
    for p in ps:
        p.xyz = (0.0, 0.0, 0.0)
    small.add(ps)
    assert len(small.pairs()) == 45
    big = PhotoSet()
    ps = _photos(ALL_PAIRS_UP_TO + 50)
    for p in ps:
        p.xyz = (0.0, 0.0, 0.0)
    big.add(ps)
    pairs = big.pairs()
    assert ("p000.jpg", f"p{UNLOCATED_WINDOW:03d}.jpg") in pairs
    assert ("p000.jpg", f"p{UNLOCATED_WINDOW + 1:03d}.jpg") not in pairs


def _named(names):
    from engine.survey.photos import Photo
    out = []
    for name in names:
        p = Photo(name=name, path=Path(name), lat=float("nan"), lon=float("nan"), alt=float("nan"),
                  width=8, height=8, stream="s", order=0)
        p.xyz = (0.0, 0.0, 0.0)
        out.append(p)
    return out


def test_clip_and_frame_from_the_file_name():
    from engine.survey.pairs import clip_of
    (a, b, c, d) = _named(["out_0012 (2).png", "out2_0012.png", "DJI_0005.jpg", "photo.jpg"])
    assert clip_of(a) == ("out_# (2)", 12)
    assert clip_of(b) == ("out2_#", 12)
    assert clip_of(c) == ("DJI_#", 5)
    assert clip_of(d) == ("photo", 0)


def test_clips_are_matched_apart_only_when_asked():
    names = [f"out_{k:04d}{s}.png" for k in range(1, 101) for s in ("", " (2)")]
    plain, clips = PhotoSet(), PhotoSet(clips=True)
    plain.add(_named(names))
    clips.add(_named(names))
    mixed = [(a, b) for a, b in clips.pairs() if ("(2)" in a) != ("(2)" in b)]
    assert not mixed
    assert ("out_0001.png", f"out_{1 + UNLOCATED_WINDOW:04d}.png") in clips.pairs()
    assert any(("(2)" in a) != ("(2)" in b) for a, b in plain.pairs())  # file-name order, as before


def _scene(n_photos, n_points, seed=0, groups=1):
    """A fake survey of nadir cameras over a field of points: (sv, R, centres, tracks)."""
    from types import SimpleNamespace
    rng = np.random.default_rng(seed)
    centres = np.c_[np.repeat(np.arange(groups) * 60.0, n_photos // groups) + rng.uniform(-8, 8, n_photos),
                    rng.uniform(-8, 8, n_photos), rng.uniform(28, 32, n_photos)]
    R = np.tile(np.diag([1.0, -1.0, -1.0]), (n_photos, 1, 1))
    points = np.c_[np.repeat(np.arange(groups) * 60.0, n_points // groups) + rng.uniform(-12, 12, n_points),
                   rng.uniform(-12, 12, n_points), rng.uniform(-3, 3, n_points)]
    f, c = 1000.0, 500.0
    kp, tracks = [], []
    for p in range(n_photos):
        x = (points - centres[p]) @ R[p].T
        uv = f * x[:, :2] / x[:, 2:] + c
        seen = np.flatnonzero((np.abs(uv - c) < 450).all(1)
                              & (np.abs(points[:, 0] - centres[p, 0]) < 30))
        kp.append(uv[seen])
        tracks.append(seen)
    sv = SimpleNamespace(names=[f"p{k}" for k in range(n_photos)], kp=kp, cameras=np.zeros(n_photos, int),
                         params=np.array([[f, f, c, c, 0, 0, 0, 0]]),
                         bearings=lambda p: np.column_stack([(kp[p] - c) / f, np.ones(len(kp[p]))]))
    return sv, R, centres, np.concatenate(tracks)


def _similar(got, truth):
    """Largest distance after the best similarity of ``got`` onto ``truth``, over the scene size."""
    from engine.sfm.survey import similarity
    s, r, t, _ = similarity(got, truth)
    return np.linalg.norm(s * got @ r.T + t - truth, axis=1).max() / np.ptp(truth, 0).max()


def test_photos_are_placed_from_the_points_the_core_sees():
    from engine.sfm import mapper
    sv, R, centres, tracks = _scene(30, 3000)
    core = np.arange(8)
    photos, got = mapper.place_rest(sv, np.arange(30), core, centres[core], R, tracks)
    assert len(photos) == 30
    assert np.abs(got - centres[photos]).max() < 1e-6


def test_photos_the_tracks_do_not_tie_are_left_out_of_the_core():
    from engine.sfm import mapper
    sv, R, centres, tracks = _scene(32, 4000, groups=2)  # two sites sharing no point
    photos, got = mapper.consistent_positions(sv, np.arange(32), R, tracks)
    assert len(photos) >= 8 and len(set(photos < 16)) == 1  # one site only
    assert _similar(got, centres[photos]) < 1e-6


def test_another_sample_of_the_tracks_is_tried_when_one_does_not_place_every_photo(monkeypatch):
    from engine.sfm import mapper
    group, placed, said = np.arange(10), {0: 6, 1: 8, 2: 7, 3: 10, 4: 10}, []
    tried = []

    def place_all(sv, group, R, edges, kept, seed):
        tried.append(seed)
        n = placed[seed]
        return group[:n], R[:n], np.zeros((n, 3)), f"{n} placed"
    monkeypatch.setattr(mapper, "pose_tracks", lambda *a: None)
    monkeypatch.setattr(mapper, "consistent_positions", lambda *a: None)
    monkeypatch.setattr(mapper, "place_all", place_all)
    R = np.tile(np.eye(3), (10, 1, 1))
    assert len(mapper.place(None, group, R, [], None, said.append)[0]) == 10
    assert tried == [0, 1, 2, 3] and said == ["10 placed"]
    placed[3] = placed[4] = 5
    assert len(mapper.place(None, group, R, [], None, said.append)[0]) == 8
    monkeypatch.setattr(mapper, "SAMPLES_UP_TO", 5)  # A large group: one sample.
    assert len(mapper.place(None, group, R, [], None, said.append)[0]) == 6


def test_a_separately_placed_part_joins_through_the_pairs_between_them():
    from engine.sfm import mapper
    from engine.sfm import reference as ref
    rng = np.random.default_rng(5)
    n = 20
    centres = np.c_[rng.uniform(-20, 20, (n, 2)), rng.uniform(25, 35, n)]
    R = ref.so3_exp(np.c_[rng.normal(0, 0.1, (n, 2)), rng.uniform(-np.pi, np.pi, n)])
    main, part = set(range(10)), set(range(10, 20))
    turn = ref.so3_exp(np.array([[0.2, -0.4, 1.1]]))[0]
    scale, shift = 2.5, np.array([4.0, -3.0, 1.0])
    # The part's own frame: centres c with scale turn c + shift the true ones, rotations R turn.
    local = {p: turn.T @ (centres[p] - shift) / scale for p in part}
    seen = R.copy()
    for p in part:
        seen[p] = R[p] @ turn
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            t = R[j] @ (centres[i] - centres[j])
            edges.append(mapper.Edge(i, j, R[j] @ R[i].T, t / np.linalg.norm(t), 100, np.zeros((0, 2), int)))
    got = mapper.join({p: centres[p] for p in main}, local, seen, edges)
    assert got is not None
    s, G, t = got
    assert s == pytest.approx(scale) and np.allclose(G, turn, atol=1e-9) and np.allclose(t, shift, atol=1e-6)
    assert mapper.join({p: centres[p] for p in main}, local, seen, edges[:3]) is None  # too few pairs
    # Most pairs between the two wrong: the few that agree may do so by chance.
    across = [e for e in edges if (e.i in main) != (e.j in main)]
    for e in across[8:]:
        e.rotation = ref.so3_exp(rng.normal(0, 1, (1, 3)))[0]
    assert mapper.join({p: centres[p] for p in main}, local, seen, across) is None
    assert mapper.join({p: centres[p] for p in main}, local, seen, across[:16]) is not None


def test_photos_that_look_alike_are_paired():
    from engine.survey.retrieval import alike
    rng = np.random.default_rng(0)
    scenes = [rng.integers(0, 256, (400, 128)) for _ in range(3)]
    photos = [np.clip(scenes[k % 3][rng.permutation(400)[:300]] + rng.integers(-8, 9, (300, 128)), 0, 255)
              .astype(np.uint8) for k in range(9)]  # photo k shows scene k % 3
    pairs = alike(photos, nearest=2)
    assert pairs and all(i % 3 == j % 3 for i, j in pairs)

"""Only some photos have GPS: the others are placed by their matches, in the same coordinate system."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from engine.sfm import mapper
from engine.sfm import reference as ref
from engine.survey import align as A
from engine.survey import retrieval
from engine.survey.engine import SurveyEngine, SurveyOptions
from engine.survey.pairs import PhotoSet
from engine.survey.photos import Photo


def _survey(n=24, points=900, focal=1500.0, seed=0):
    """Drone photos over uneven ground with exact matches, as :mod:`engine.sfm.mapper` reads them."""
    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(n)))
    centres = np.array([(10.0 * (k % side), 10.0 * (k // side), 30.0) for k in range(n)]) + rng.normal(0, 1.5, (n, 3))
    zero = np.zeros(n)  # Held level, as a gimbal does: pitched about x only, whatever the heading.
    R = (ref.so3_exp(np.c_[rng.normal(0, 0.1, n), zero, zero]) @ np.diag([1.0, -1.0, -1.0])
         @ ref.so3_exp(np.c_[zero, zero, rng.uniform(-3, 3, n)]))
    X = np.c_[rng.uniform(-15, 10 * side + 5, (points, 2)), rng.uniform(0, 6, points)]
    kp, seen = [], []
    for k in range(n):
        v = (X - centres[k]) @ R[k].T
        uv = v[:, :2] / v[:, 2:]
        seen.append(np.flatnonzero((np.abs(uv) < 0.7).all(1)))
        kp.append(uv[seen[k]])
    pairs, edges = [], []
    for i in range(n):
        for j in range(i + 1, n):
            _, a, b = np.intersect1d(seen[i], seen[j], return_indices=True)
            if len(a) < 60:
                continue
            m = np.stack([a, b], 1)
            pairs.append((i, j, m))
            t = R[j] @ (centres[i] - centres[j])
            edges.append(mapper.Edge(i, j, R[j] @ R[i].T, t / np.linalg.norm(t), len(m), m))
    sv = SimpleNamespace(names=[f"{k}.jpg" for k in range(n)], kp=kp, pairs=pairs, groups=[np.arange(n)],
                         cameras=np.zeros(n, int), params=np.array([[focal, focal, 0.0, 0.0]]),
                         cubes=np.zeros(1, bool), faces=[None] * n,
                         bearings=lambda k: np.c_[kp[k], np.ones(len(kp[k]))])
    return sv, R, centres, edges


def _off(a, b):
    return np.degrees(np.linalg.norm(mapper._log(np.einsum("nab,ncb->nac", a, b)), axis=1)).max()


@pytest.mark.parametrize("hidden", [[3], list(range(8)), list(range(20))])
def test_photos_without_gps_are_placed_among_those_with_it(monkeypatch, hidden):
    sv, R, centres, edges = _survey()
    monkeypatch.setattr(mapper, "relative_poses", lambda *_a: edges)
    gps = centres.copy()
    gps[hidden] = np.nan
    rot, pos, ok = mapper.start(sv, gps, lambda _line: None)
    assert ok.all()
    assert np.linalg.norm(pos - centres, axis=1).max() < 0.05
    assert _off(rot, R) < 0.1


def test_they_are_placed_from_the_points_when_the_tracks_place_nothing(monkeypatch):
    sv, R, centres, edges = _survey()
    monkeypatch.setattr(mapper, "relative_poses", lambda *_a: edges)
    monkeypatch.setattr(mapper, "place", lambda *_a: (np.zeros(0, int), np.zeros((0, 3, 3)), np.zeros((0, 3))))
    gps = centres + np.random.default_rng(1).normal(0, 0.3, centres.shape)
    gps[:6] = np.nan
    _, pos, ok = mapper.start(sv, gps, lambda _line: None)
    assert ok.all()
    assert np.linalg.norm(pos - centres, axis=1).max() < 3.0  # a start, for the adjustment to finish


def test_the_fit_listens_to_the_gps_there_is():
    _, R, centres, _ = _survey()
    turn = ref.so3_exp(np.array([[0.2, -0.4, 1.1]]))[0]
    local, views = (centres - 5.0) @ turn / 3.0, R @ turn
    gps = centres.copy()
    gps[4:] = np.nan
    fit = A.fit(local, views, gps)
    assert fit.trusted and fit.used == fit.located == 4 and fit.inliers.all() and len(fit.inliers) == len(centres)
    assert np.allclose(fit.apply(local), centres, atol=1e-6)
    assert "20 without GPS" in fit.summary()
    gps[2:] = np.nan
    with pytest.raises(ValueError):
        A.fit(local, views, gps)


def _photos(n, without=()):
    out = []
    for k in range(n):
        there = k not in without
        at = 45.0 + k * 1e-4 if there else float("nan")
        out.append(Photo(path=Path(f"{k:03d}.jpg"), name=f"{k:03d}.jpg", lat=at, lon=at, alt=at, width=8, height=8,
                         stream="s", order=k, xyz=(0.0, 11.0 * k, 30.0) if there else None))
    return out


def test_photos_without_gps_leave_the_other_pairs_as_they_are():
    whole, some = PhotoSet(), PhotoSet()
    whole.add([p for p in _photos(300) if p.name != "150.jpg"])
    some.add(_photos(300, without={150}))
    pairs = set(some.pairs())
    assert {p for p in pairs if "150.jpg" not in p} <= set(whole.pairs())
    mine = {a if b == "150.jpg" else b for a, b in pairs if "150.jpg" in (a, b)}
    assert {"149.jpg", "151.jpg", "130.jpg", "170.jpg"} <= mine and "000.jpg" not in mine


def test_only_groups_without_gps_are_matched_again(monkeypatch):
    monkeypatch.setattr(retrieval, "tied_pairs", lambda _d: [("a", "b"), ("c", "d"), ("x", "y")])
    names, located = list("abcdxy"), set("abcd")
    groups, pairs = retrieval.pairs_between(Path(), names, located)
    assert groups == 1 and pairs == {(a, b) for a in "abcd" for b in "xy"}
    assert retrieval.pairs_between(Path(), list("abcd"), located) == (0, set())
    assert retrieval.matched_with(Path(), names, ["y"]) == ["x", "y"]


def test_no_photo_is_left_out_for_want_of_gps(tmp_path):
    for k in range(6):
        im = Image.new("RGB", (8, 8))
        exif = im.getexif()
        if k < 4:
            exif.get_ifd(0x8825).update({1: "N", 2: (45.0, 0.0, 0.4 * k), 3: "E", 4: (10.0, 0.0, 0.0), 5: 0, 6: 100.0})
        im.save(tmp_path / f"{k}.jpg", exif=exif)
    log = []
    e = SurveyEngine([tmp_path], tmp_path / "out", SurveyOptions(), log.append)
    e._read()
    assert len(e.photos.kept) == 6 and not e.unusable
    assert not e.frame.local
    assert np.isfinite(e._gps(e.photos.kept)).all(1).sum() == 4
    assert "2 without GPS" in log[-1]


def test_every_photo_with_gps_starts_from_it_and_the_others_join(tmp_path, monkeypatch):
    e = SurveyEngine([tmp_path], tmp_path / "out", SurveyOptions(), lambda _m: None)
    e.photos.add(_photos(5, without={1}))
    monkeypatch.setattr("engine.survey.engine.matched_with", lambda _d, names, _t: names[:3])
    asked = []

    def start(names, gps):
        asked.append(names)
        assert np.isnan(gps["001.jpg"]).all()
        return names, np.tile(np.eye(3), (len(names), 1, 1)), np.full((len(names), 3), 7.0)
    monkeypatch.setattr(e.adjuster, "start_from_matches", start)
    e.frame = SimpleNamespace(local=False)
    names = e.photos.kept
    got, rots, centres = e._with_unlocated(names, {"001.jpg"}, np.zeros((4, 3, 3)), np.zeros((4, 3)))
    assert got == ["000.jpg", "002.jpg", "003.jpg", "004.jpg", "001.jpg"] and len(asked) == 1
    assert len(rots) == 5 and centres[-1].tolist() == [7.0] * 3 and not centres[:-1].any()

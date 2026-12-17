"""Spatial tiles of an aligned survey, for training large sites in parts.

Photos are split by the ground they show, not by where they were taken: each is projected onto
the sparse points, so an oblique photo counts where it looks (:func:`seen_ground`). The set is
halved across its longer side until every tile has at most ``TILE_PHOTOS`` photos, so tiles stay
about square and balanced, and together they cover the whole plane (outer tiles reach to infinity).
A tile trains on its own photos, on those looking within a margin of it, and on those with a good
part of their picture on its ground (as BlockGaussian, arXiv 2504.09048) or through the air above it:
these show that nothing floats there. It starts from the points all of them show, around it too (both
as VastGaussian, arXiv 2402.17427). It then keeps only the splats above its own ground: the kept parts
fit together without gaps or doubles.

The six faces of a panorama are six pictures of one photo: they go to one tile together, by where it
was taken, and a tile next to it takes only the faces that show its ground."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from engine.sfm import cube
from engine.survey import colmap_io as io

TILE_PHOTOS = 250
LEAST_PHOTOS = 50
PANORAMA = 2  # Photos a panorama counts as: six pictures, but of one place.
BY = "ground and air"  # How photos are given to tiles; alignments that say otherwise are divided again.
SHARE = 0.3  # Of a photo's picture on a tile's ground, for the tile to train on it.
AIR = 0.25  # The same, through the air above the tile.
MOST_AROUND = 1.0  # Photos added to a tile's own, at most, as a part of them: the best ones.
CELLS = (16, 12)
MOST_POINTS = 150_000
INF = float("inf")


@dataclass
class Tile:
    lo: tuple[float, float]
    hi: tuple[float, float]
    core: int
    photos: int
    points: int
    scene: str

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "Tile":
        return Tile(tuple(d["lo"]), tuple(d["hi"]), d["core"], d["photos"], d["points"], d["scene"])


def load(names) -> int:
    """How many photos these pictures count as, for the size of a tile."""
    return sum(PANORAMA if len(g) > 1 else 1 for g in cube.photo_groups(names))


def look_points(model: io.Model) -> np.ndarray:
    """Where each camera's optical axis meets the ground (median height of the points)."""
    c = model.centres
    dirs = model.rotations[:, 2, :]
    ground = float(np.median(model.points[:, 2])) if len(model.points) else float(np.median(c[:, 2])) - 50.0
    h = np.maximum(c[:, 2] - ground, 1.0)
    t = np.minimum(h / np.maximum(-dirs[:, 2], 0.25), 4.0 * h)
    return c[:, :2] + dirs[:, :2] * t[:, None]


def seen_ground(model: io.Model) -> np.ndarray:
    """What each photo shows: for each cell of its picture the plan position of the nearer points
    there, (photos, cells, 2), NaN where it shows none (sky, water)."""
    from engine.data.parallel import map_ordered
    cams = {c[0]: c for c in io.read_cameras(model.cameras_bin)}
    points = model.points[:: max(1, -(-len(model.points) // MOST_POINTS))]
    middle = points.mean(axis=0) if len(points) else np.zeros(3)
    px, py, pz = (points - middle).astype(np.float32).T.copy()
    turns = model.rotations.astype(np.float32)
    shifts = np.einsum("nij,nj->ni", model.rotations, middle - model.centres).astype(np.float32)
    nx, ny = CELLS

    def one(i: int) -> np.ndarray:
        out = np.full((nx * ny, 2), np.nan)
        _, kind, w, h, p = cams[model.camera_ids[i]]
        fx, fy, cx, cy = p[:4] if kind not in (0, 2, 3) else (p[0], p[0], p[1], p[2])
        # Not as a matrix product: OpenBLAS crashes when many threads call it at once.
        x, y, z = (px * a + py * b + pz * c + d for (a, b, c), d in zip(turns[i], shifts[i]))
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = fx * x / z + cx, fy * y / z + cy
            at = np.flatnonzero((z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h))
        if not len(at):
            return out
        cell = (u[at] * nx / w).astype(np.int32) + nx * (v[at] * ny / h).astype(np.int32)
        order = np.lexsort((z[at], cell))
        found, first, count = np.unique(cell[order], return_index=True, return_counts=True)
        # The nearer ones, as what is behind them is hidden; not the very nearest, which may be noise.
        out[found] = points[at[order[first + (0.3 * count).astype(np.int64)]], :2]
        return out

    return np.array(list(map_ordered(one, range(len(model.names))))).reshape(-1, nx * ny, 2)


def looks_of(model: io.Model, seen: np.ndarray) -> np.ndarray:
    """The middle of the ground each photo shows; where its axis meets the ground if it shows little."""
    looks = look_points(model)
    enough = np.isfinite(seen[:, :, 0]).sum(axis=1) >= 12
    looks[enough] = np.nanmedian(seen[enough], axis=1)
    return looks


def share_inside(seen: np.ndarray, lo, hi) -> np.ndarray:
    """The part of each photo's picture that shows the ground between ``lo`` and ``hi``."""
    there = inside(seen.reshape(-1, 2), lo, hi).reshape(seen.shape[:2])
    return there.sum(axis=1) / np.maximum(np.isfinite(seen[:, :, 0]).sum(axis=1), 1)


def rays(model: io.Model) -> np.ndarray:
    """The viewing direction of the middle of each cell of each photo, (photos, cells, 3)."""
    cams = {c[0]: c for c in io.read_cameras(model.cameras_bin)}
    v, u = np.mgrid[0:CELLS[1], 0:CELLS[0]].reshape(2, -1) + 0.5
    local = {}
    for cid, (_, kind, w, h, p) in cams.items():
        fx, fy, cx, cy = p[:4] if kind not in (0, 2, 3) else (p[0], p[0], p[1], p[2])
        local[cid] = np.stack([(u * w / CELLS[0] - cx) / fx, (v * h / CELLS[1] - cy) / fy, np.ones(len(u))], 1)
    return np.einsum("nki,nij->nkj", np.array([local[c] for c in model.camera_ids]), model.rotations)


def share_through(model: io.Model, ways: np.ndarray, seen: np.ndarray, lo, hi) -> np.ndarray:
    """The part of each photo's picture that looks through the box between ``lo`` and ``hi`` (from the
    ground to the highest point), before it meets the ground."""
    eyes = model.centres[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (np.asarray(lo) - eyes) / ways, (np.asarray(hi) - eyes) / ways
        enter, leave = np.fmin(a, b).max(axis=2), np.fmax(a, b).min(axis=2)
        flat = np.linalg.norm(ways[:, :, :2], axis=2)
        stop = np.linalg.norm(seen - eyes[:, :, :2], axis=2) / flat  # Hidden behind what is there.
    stop = np.where(np.isfinite(stop) & (flat > 0.05), stop, np.inf)
    return ((leave > np.maximum(enter, 0.0)) & (enter < stop)).mean(axis=1)


def shown(points: np.ndarray, seen: np.ndarray, step: float) -> np.ndarray:
    """The points on ground that at least two of the photos show, by squares of ``step``."""
    at = np.floor(seen / step)
    photo = np.repeat(np.arange(len(seen)), seen.shape[1])
    flat = at.reshape(-1, 2)
    ok = np.isfinite(flat[:, 0])
    if not ok.any() or not len(points):
        return np.zeros(len(points), dtype=bool)
    flat, photo = flat[ok].astype(np.int64), photo[ok]
    lo = flat.min(axis=0) - 1
    wide = int(flat[:, 1].max() - lo[1]) + 2
    key = np.unique(np.stack([(flat[:, 0] - lo[0]) * wide + flat[:, 1] - lo[1], photo], 1), axis=0)[:, 0]
    squares, count = np.unique(key, return_counts=True)
    squares = squares[count >= 2]
    p = np.floor(points[:, :2] / step).astype(np.int64) - lo
    return np.isin(p[:, 0] * wide + p[:, 1], squares) & (p[:, 1] >= 0) & (p[:, 1] < wide)


def split(looks: np.ndarray, cap: int = TILE_PHOTOS,
          counts: np.ndarray | None = None) -> list[tuple[np.ndarray, tuple, tuple]]:
    """(photo indices, lower corner, upper corner) of every tile; the rectangles tile the plane.
    ``counts``: how many photos each counts as."""
    leaves = []
    counts = np.ones(len(looks), int) if counts is None else counts

    def go(idx: np.ndarray, lo: tuple, hi: tuple) -> None:
        if counts[idx].sum() <= cap or counts[idx].sum() < 2 * LEAST_PHOTOS:
            leaves.append((idx, lo, hi))
            return
        pts = looks[idx]
        a = int(np.argmax(np.ptp(pts, axis=0)))
        order = idx[np.argsort(pts[:, a], kind="stable")]
        m = len(order) // 2
        cut = 0.5 * float(looks[order[m - 1], a] + looks[order[m], a])
        left_hi, right_lo = list(hi), list(lo)
        left_hi[a] = right_lo[a] = cut
        go(order[:m], lo, tuple(left_hi))
        go(order[m:], tuple(right_lo), hi)

    go(np.arange(len(looks)), (-INF, -INF), (INF, INF))
    return leaves


def inside(xy: np.ndarray, lo, hi, margin: float = 0.0) -> np.ndarray:
    return ((xy[:, 0] >= lo[0] - margin) & (xy[:, 0] < hi[0] + margin)
            & (xy[:, 1] >= lo[1] - margin) & (xy[:, 1] < hi[1] + margin))


def owner(xy: np.ndarray, tiles: list[Tile]) -> np.ndarray:
    """Index of the tile whose ground each point lies above."""
    out = np.full(len(xy), -1, dtype=np.int32)
    for k, t in enumerate(tiles):
        out[(out < 0) & inside(xy, t.lo, t.hi)] = k
    return out


def footprint(model: io.Model) -> float:
    """Median ground width one photo covers."""
    cams = {c[0]: c for c in io.read_cameras(model.cameras_bin)}
    widths = [cams[c][2] / cams[c][4][0] for c in model.camera_ids if c in cams]
    ground = float(np.median(model.points[:, 2])) if len(model.points) else float(np.median(model.centres[:, 2])) - 50.0
    height = max(1.0, float(np.median(model.centres[:, 2])) - ground)
    return height * (float(np.median(widths)) if widths else 1.0)


def spacing(looks: np.ndarray) -> float:
    """Median distance from a look point to its nearest neighbour."""
    if len(looks) < 2:
        return 1.0
    from scipy.spatial import cKDTree
    d, _ = cKDTree(looks).query(looks, k=2)
    return max(0.1, float(np.median(d[:, 1])))


def _link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)], check=True,
                       capture_output=True)
    else:
        dst.symlink_to(src, target_is_directory=True)


def plan(scene: Path, out: Path, cap: int = TILE_PHOTOS, area=None,
         around: float = MOST_AROUND) -> tuple[list[Tile], dict]:
    """Write one COLMAP scene per tile under ``out`` (sharing ``scene``'s images).

    ``area(xy)`` tells which plan positions matter: photos that show none of them are left out.
    A tile adds at most ``around`` times its own photos."""
    model = io.read_model(scene / "sparse" / "0")
    seen = seen_ground(model)
    if area is not None:
        there = area(seen.reshape(-1, 2)).reshape(seen.shape[:2]).any(axis=1)
        if there.any():
            model, seen = io.subset(model, there), seen[there]
    looks = looks_of(model, seen)
    if area is not None:  # Split over the area: a photo at its edge may look mostly beyond it.
        looks = np.array([np.median(s[ok], axis=0) if (ok := area(s)).any() else look
                          for s, look in zip(seen, looks)])
    groups = cube.photo_groups(model.names)
    photo = np.empty(len(looks), int)
    for g, rows in enumerate(groups):
        photo[rows] = g
        if cube.split_name(model.names[rows[0]])[1] is not None:
            looks[rows] = model.centres[rows[0], :2]
    places = looks[[rows[0] for rows in groups]]
    counts = np.array([PANORAMA if len(rows) > 1 else 1 for rows in groups])
    foot = footprint(model)
    margin = max(2.0 * spacing(places), 0.15 * foot)
    point_margin = margin + 0.5 * foot
    shutil.rmtree(out, ignore_errors=True)
    ways, tiles = rays(model), []
    for k, (of_tile, lo, hi) in enumerate(split(places, cap, counts)):
        idx = np.flatnonzero(np.isin(photo, of_tile))
        worth = share_inside(seen, lo, hi) / SHARE
        own = model.points[inside(model.points[:, :2], lo, hi)]
        if len(own) >= 100:  # The outer tiles have no end: their box ends with their points.
            box = np.percentile(own, [1.0, 99.0], axis=0)
            box[1, 2] = np.percentile(own[:, 2], 99.9)
            worth = np.maximum(worth, share_through(model, ways, seen, *box) / AIR)
        worth[inside(looks, lo, hi, margin)] += 1.0
        worth[idx] = INF
        keep = worth >= 1.0
        most = len(idx) + int(around * len(idx))
        if keep.sum() > most:
            keep[np.argsort(-worth, kind="stable")[most:]] = False
        part = io.subset(model, keep)
        near = inside(model.points[:, :2], lo, hi, point_margin)
        pts = near | shown(model.points, seen[keep], max(0.05 * foot, 1e-6))
        part.points, part.colours = model.points[pts], model.colours[pts]
        d = out / f"tile_{k + 1}"
        io.write_model(part, d / "sparse" / "0")
        _link((scene / "images").resolve(), d / "images")
        tiles.append(Tile(lo, hi, len(idx), int(keep.sum()), int(near.sum()), str(d)))
    return tiles, {"margin": margin, "footprint": foot, "by": BY}


def concat(parts: list[dict]) -> dict:
    """One splat dict from several (per-splat arrays joined, the rest from the first)."""
    first = parts[0]
    n = len(first["means"])
    out = {}
    for key, value in first.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and len(value) == n:
            out[key] = np.concatenate([p[key] for p in parts], axis=0)
        else:
            out[key] = value
    return out


def crop(data: dict, mask: np.ndarray) -> dict:
    n = len(data["means"])
    return {k: (v[mask] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n else v)
            for k, v in data.items()}

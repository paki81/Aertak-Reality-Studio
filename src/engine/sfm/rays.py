# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The pose of one photo of a pair from the other, from the directions of their matched points, which
may lie all around as a panorama's do. :class:`PairPoses` finds it for many pairs at once on the GPU
(``shaders/sfm/pose.slang``); :func:`pose_from_rays` is the same on the CPU, for tests and for when the
GPU cannot."""
from __future__ import annotations

import numpy as np

from engine.backend.compute.passes import ComputePass
from engine.sfm import reference as ref
from engine.sfm.state import _Buffer
from engine.sfm.workers import count, processes

_SHADER = "sfm/pose.slang"
GROUP = 64
RESULT = 13  # Floats a pair: the rotation, the direction, how many matches fit.
MOST_MATCHES = 4_000_000  # At once: 32 MB of matches.
WAYS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]], float)
WAYS /= np.linalg.norm(WAYS, axis=1, keepdims=True)
LINEAR_STEPS, START_STEPS, STEPS = 3, 15, 15


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cross products of rows (np.cross costs several times as much for a pair's few hundred)."""
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], -1)


def _nearest_rotation(m: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(m)
    return u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt


class _Pair:
    """The errors of one pair's matches, unit directions ``a`` and ``b``."""

    def __init__(self, a: np.ndarray, b: np.ndarray, px: float, scale) -> None:
        self.a, self.b, self.px, self.scale = a, b, px, scale

    def errors(self, R: np.ndarray, t: np.ndarray):
        """The error of each match in pixels, and what its derivatives need."""
        turned, side = self.a @ R.T, _cross(self.b, t)
        line = _cross(t, turned)
        e = (self.b * line).sum(1)
        grad = (np.maximum((line * line).sum(1) - e * e, 0) / self.scale[1] ** 2
                + np.maximum((side * side).sum(1) - e * e, 0) / self.scale[0] ** 2)
        over = 1 / np.sqrt(np.maximum(grad, 1e-24))
        return e * over, turned, side, over

    def cost(self, e: np.ndarray) -> float:
        return float(np.log1p((e / self.px) ** 2).sum())

    def in_front(self, R: np.ndarray, t: np.ndarray) -> np.ndarray:
        turned = self.a @ R.T
        plane = _cross(turned, self.b)
        return ((_cross(self.b, t) * plane).sum(1) > 0) & ((_cross(turned, t) * plane).sum(1) > 0)

    def refine(self, R: np.ndarray, t: np.ndarray, steps: int):
        """(cost, R, t) by Gauss-Newton while the cost falls."""
        now = self.errors(R, t)
        least = self.cost(now[0])
        for _ in range(steps):
            e, turned, side, over = now
            w = 1 / (1 + (e / self.px) ** 2)
            tangent = np.linalg.svd(t[None])[2][1:]
            J = np.column_stack([_cross(turned, side), _cross(turned, self.b) @ tangent.T]) * over[:, None]
            step = -np.linalg.lstsq((J * w[:, None]).T @ J, (J * w[:, None]).T @ e, rcond=None)[0]
            moved = t + step[3:] @ tangent
            R_next, t_next = ref.so3_exp(step[None, :3])[0] @ R, moved / np.linalg.norm(moved)
            now = self.errors(R_next, t_next)
            after = self.cost(now[0])
            if not after < least:
                break
            settled = least - after < 1e-6 * least
            R, t, least = R_next, t_next, after
            if settled:
                break
        return least, R, t


def pose_from_rays(a: np.ndarray, b: np.ndarray, px: float, scale: tuple[float, float]):
    """(rotation, direction, which matches fit) of the second photo from the first: the direction is
    R_b (c_a - c_b). ``a``, ``b``: unit directions (n, 3) of the matches in each photo's frame;
    ``scale``: pixels per radian of each. The shader says how."""
    whole = _Pair(a, b, px, scale)
    stride = max(1, len(a) // 256)
    some = _Pair(a[::stride], b[::stride], px, scale)
    rows = (b[:, :, None] * a[:, None, :]).reshape(-1, 9)
    weight, best = np.ones(len(a)), None
    for _ in range(LINEAR_STEPS):
        E = np.linalg.eigh((rows * weight[:, None]).T @ rows)[1][:, 0].reshape(3, 3)
        u, _, vt = np.linalg.svd(E)
        W = np.array([[0, -1.0, 0], [1, 0, 0], [0, 0, 1]])
        R = u @ W @ vt
        R, t = R * np.sign(np.linalg.det(R)), u[:, 2]
        cost = some.cost(some.errors(R, t)[0])
        if best is None or cost < best[0]:
            best = cost, R, t
        weight = 1 / (1 + (whole.errors(R, t)[0] / px) ** 2)
    turn = _nearest_rotation(b.T @ a)
    starts = [best[1:]] + [(turn, way) for way in WAYS]
    _, R, t = min((some.refine(*start, START_STEPS) for start in starts), key=lambda found: found[0])
    _, R, t = whole.refine(R, t, STEPS)
    other = 2 * np.outer(t, t) @ R - R
    R, t = max(((R, t), (R, -t), (other, t), (other, -t)), key=lambda pose: whole.in_front(*pose).sum())
    return R, t, (np.abs(whole.errors(R, t)[0]) <= px) & whole.in_front(R, t)


def _job(job):
    return pose_from_rays(*job)


def poses_on_the_processor(jobs: list, workers: int | None = None) -> list:
    """:func:`pose_from_rays` of each (a, b, px, scale), on all cores. In processes: the arrays are
    small, so threads would mostly wait for each other's turn in Python."""
    workers = count(1 + len(jobs) // 100, workers)  # Starting one takes a second.
    if workers == 1:
        return [_job(job) for job in jobs]
    with processes(workers) as pool:
        return list(pool.map(_job, jobs, chunksize=max(1, len(jobs) // (8 * workers))))


class PairPoses(ComputePass):
    """:func:`pose_from_rays` of many pairs at once on the GPU."""

    KERNELS = {"pose": (_SHADER, "relativePose")}

    def find(self, rays: dict[int, np.ndarray], pairs: list, scale: np.ndarray, px: float) -> list:
        """``pairs``: (i, j, matches (n, 2)); ``rays``: the unit directions of each photo's keypoints;
        ``scale``: pixels per radian of each photo. A (rotation, direction, which fit) per pair."""
        out, start = [], 0
        ends = np.cumsum([len(m) for *_, m in pairs])
        while start < len(pairs):
            before = ends[start - 1] if start else 0
            stop = max(start + 1, int(np.searchsorted(ends, before + MOST_MATCHES, "right")))
            out += self._some(rays, pairs[start:min(stop, start + 65535)], scale, px)
            start = min(stop, start + 65535)
        return out

    def _some(self, rays, pairs, scale, px) -> list:
        runtime = self.commands.runtime
        buffers = {name: _Buffer(runtime.device, dtype, runtime) for name, dtype in (
            ("rays", "float4"), ("matches", "uint2"), ("pairs", "uint4"), ("scales", "float2"),
            ("results", "float"), ("fits", "uint"))}
        photos = sorted({k for i, j, _ in pairs for k in (i, j)})
        counts = [len(rays[k]) for k in photos]
        offset = dict(zip(photos, np.concatenate([[0], np.cumsum(counts)]).tolist()))
        sizes = np.array([len(m) for *_, m in pairs])
        place = np.concatenate([[0], np.cumsum(sizes)])
        every = np.concatenate([rays[k] for k in photos])
        buffers["rays"].write(np.column_stack([every, np.zeros(len(every))]).astype(np.float32))
        buffers["matches"].write(np.concatenate([m for *_, m in pairs]).astype(np.uint32))
        buffers["pairs"].write(np.array([(place[k], sizes[k], offset[i], offset[j])
                                         for k, (i, j, _) in enumerate(pairs)], np.uint32))
        buffers["scales"].write(np.array([(scale[i], scale[j]) for i, j, _ in pairs], np.float32))
        buffers["results"].ensure(RESULT * len(pairs))
        buffers["fits"].ensure(int(place[-1]))
        self.commands.dispatch(self._k.pose, "sfm_pose", thread_count=[len(pairs) * GROUP, 1, 1],
                               **{name: b.storage for name, b in buffers.items()}, first=0, max_error=float(px))
        runtime.wait_for_submit(self.commands.last_submit_id)
        found = buffers["results"].read(np.float32, RESULT * len(pairs)).reshape(-1, RESULT).astype(np.float64)
        fits = buffers["fits"].read(np.uint32, int(place[-1])) > 0
        return [(_nearest_rotation(r[:9].reshape(3, 3)), r[9:12] / np.linalg.norm(r[9:12]),
                 fits[place[k]:place[k + 1]]) for k, r in enumerate(found)]

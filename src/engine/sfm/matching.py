# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Matching and two-view geometry on the GPU (``shaders/sfm/match.slang``) with COLMAP's
settings: nearest neighbours of SIFT descriptors with the ratio test (0.8), distance (0.7) and
cross check, then per pair RANSAC for F and H (4 px, confidence 0.999) and COLMAP's choice of
configuration. Pairs with a panorama are verified on the directions of their points, in the same way
(the shader's SFM_RAYS). Without a focal length prior on the GPU the epipolar model is F, not E.
The nearest neighbours run where they are fastest on this computer, timed once per GPU: on the
GPU with DP4A or with the bytes multiplied by hand (some drivers emulate DP4A slowly), or on the
CPU (numpy); all three give the same matches."""
from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import repeat

import numpy as np
import slangpy as spy

from engine.backend.compute.gpu import CommandRecorder
from engine.backend.compute.device import create_slang_session
from engine.sfm.precision import real64_defines
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.sfm import cube
from engine.sfm.features import Features
from engine.sfm.state import _Buffer
from engine.sfm.workers import count, processes

_SHADER = "sfm/match.slang"
ROWS = 64
MATCH_GROUP = 256
VERIFY_GROUP = 128
BLOCK = 1024
DEGENERATE, UNCALIBRATED, PLANAR_OR_PANORAMIC = 1, 3, 6
NONE = 0xFFFFFFFF
DIST_NORM = np.float32(1.0 / (512.0 * 512.0))  # As the shader: descriptors have norm 512.
CPU_ROWS = 4096  # Rows of the score matrix at once on the CPU.
CPU_WORKERS = 8  # Processes that match on the CPU: more only wait for the memory.
DP4A, BYTES, CPU = "dp4a", "bytes", "cpu"
_ROUTE: dict[tuple, str] = {}  # (adapter, backend) -> where the nearest neighbours are fastest


class MatchKernels(ComputePass):
    KERNELS = {name: (_SHADER, name) for name in ("nearest", "crossCheck", "verify")}


@dataclass
class MatchOptions:
    max_ratio: float = 0.8
    max_distance: float = 0.7
    max_error: float = 4.0
    min_inliers: int = 15
    max_h_inlier_ratio: float = 0.8
    seed: int = 0


@dataclass
class PairResult:
    """Raw matches (k, 2) of a pair (i, j), its inliers (rows of ``matches``), COLMAP's
    configuration, and F and H in pixels (image j's from image i's)."""
    matches: np.ndarray
    inliers: np.ndarray
    config: int
    F: np.ndarray
    H: np.ndarray


def _normaliser(width: float, height: float) -> np.ndarray:
    """T with T @ (x, y, 1) the normalised point: (x - centre) * 2 / max(width, height)."""
    s = 2.0 / max(width, height)
    return np.array([[s, 0, -0.5 * width * s], [0, s, -0.5 * height * s], [0, 0, 1.0]])


def directions(keypoints: np.ndarray, width: float, height: float, sheet: bool) -> np.ndarray:
    """The shader's points (n, 4) with SFM_RAYS: the directions of a panorama's keypoints, on its
    ``sheet``, or an ordinary photo's normalised points."""
    if sheet:
        tile = int(height) // cube.ROWS
        focal = cube.focal_of(tile)
        ways = cube.rays(*cube.from_sheet(keypoints[:, :2], tile), tile, focal)
        return np.column_stack([ways, np.full(len(ways), 1.0 / focal)])
    s = 2.0 / max(width, height)
    xy = (keypoints[:, :2].astype(np.float64) - [0.5 * width, 0.5 * height]) * s
    return np.column_stack([xy, np.ones(len(xy)), np.full(len(xy), -s)])


def nearest_cpu(query: np.ndarray, train: np.ndarray, max_ratio: float, max_distance: float) -> np.ndarray:
    """The shader's ``nearest`` on the CPU: the dot products are integers below 2^24, exact in
    float32, and ties go to the lowest index as on the GPU."""
    best = np.full(len(query), NONE, np.uint32)
    if not len(query) or not len(train):
        return best
    train = train.astype(np.float32).T
    for r0 in range(0, len(query), CPU_ROWS):
        dots = query[r0:r0 + CPU_ROWS].astype(np.float32) @ train
        rows = np.arange(len(dots))
        index = dots.argmax(1)
        top1 = dots[rows, index].copy()
        dots[rows, index] = -1
        top2 = np.maximum(dots.max(1), 0)
        d1 = np.arccos(np.minimum(top1 * DIST_NORM, np.float32(1)))
        d2 = np.arccos(np.minimum(top2 * DIST_NORM, np.float32(1)))
        keep = (d1 <= np.float32(max_distance)) & (d1 < np.float32(max_ratio) * d2)
        best[r0:r0 + CPU_ROWS] = np.where(keep, index, NONE)
    return best


def _seconds(commands: CommandRecorder, kernels: list, size: int = 4096) -> list[float]:
    """The best of 5 runs of each nearest kernel (and of the CPU's, for None) on random
    descriptors, taken in turns so that the GPU's clock ramping up favours none."""
    device = commands.runtime.device
    usage = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
    data = np.random.default_rng(0).integers(0, 256, (2, size, 128), dtype=np.uint8)
    query, train = (device.create_buffer(size=d.nbytes, usage=usage) for d in data)
    query.copy_from_numpy(data[0])
    train.copy_from_numpy(data[1])
    best = device.create_buffer(size=4 * size, usage=usage)
    times = [[] for _ in kernels]
    for _ in range(6):
        for kernel, spent in zip(kernels, times):
            started = time.perf_counter()
            if kernel is None:
                nearest_cpu(data[0], data[1], 0.8, 0.7)
            else:
                commands.dispatch(kernel, "sfm_match", thread_count=[size // ROWS * MATCH_GROUP, 1, 1],
                                  query=query, train=train, best=best, n=size, m=size, offset=0,
                                  max_ratio=0.8, max_distance=0.7)
                commands.runtime.wait_for_submit(commands.last_submit_id)
            spent.append(time.perf_counter() - started)
    return [min(spent[1:]) for spent in times]


class Matcher:
    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, options: MatchOptions | None = None):
        self.commands, self.options = commands, options or MatchOptions()
        device = self.device = commands.runtime.device
        defines = real64_defines(device)
        library = KernelLibrary(device, create_slang_session(device, defines)) if defines else kernels
        self.k = MatchKernels(commands, library)._k
        self._defines, self._verify_rays, self._workers = defines, None, None
        key = (device.info.adapter_name, str(device.info.type))
        if _ROUTE.get(key) != DP4A:
            by_hand = KernelLibrary(device, create_slang_session(device, {**defines, "SFM_BYTE_DOT": "1"}))
            by_hand = by_hand.kernel(_SHADER, "nearest")
            if key not in _ROUTE:
                dp4a, bytes_, cpu = _seconds(commands, [self.k.nearest, by_hand, None])
                gpu = min(dp4a, bytes_ / 0.8)  # Bytes by hand only when clearly faster.
                _ROUTE[key] = CPU if cpu < 0.8 * gpu else DP4A if gpu == dp4a else BYTES
            if _ROUTE[key] == BYTES:
                self.k.nearest = by_hand
        self.route = _ROUTE[key]
        self.b = {name: _Buffer(device, dtype, commands.runtime) for name, dtype in (
            ("best", "uint"), ("pairs", "uint4"), ("place", "uint"), ("matches", "uint2"), ("counts", "uint"),
            ("kp", "float2"), ("rays", "float4"), ("verify_pairs", "uint4"), ("norms", "float4"), ("scales", "float2"), ("results", "float"), ("flags", "uint"), ("keys", "uint"))}

    def match(self, features: list[Features], sizes: np.ndarray, pairs: np.ndarray,
              keys: np.ndarray | None = None, sheets: np.ndarray | None = None) -> list[PairResult]:
        """Every pair (i, j) of ``pairs`` of the images with these features and (width, height).
        ``keys``: a number per pair that seeds its RANSAC (default: its index). ``sheets``: which
        images are sheets of a panorama (:mod:`engine.sfm.cube`)."""
        pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
        keys = np.arange(len(pairs)) if keys is None else np.asarray(keys)
        sizes = np.asarray(sizes, float)
        if sheets is None or not np.any(sheets):
            return self._match(features, sizes, pairs, keys, None)
        sheets = np.asarray(sheets, bool)
        with_rays = sheets[pairs].any(1)
        out: list[PairResult | None] = [None] * len(pairs)
        for rays in (False, True):
            some = np.flatnonzero(with_rays == rays)
            for k, result in zip(some, self._match(features, sizes, pairs[some], keys[some],
                                                   sheets if rays else None)):
                out[k] = result
        return out

    def _match(self, features: list[Features], sizes: np.ndarray, pairs: np.ndarray, keys: np.ndarray,
               sheets: np.ndarray | None) -> list[PairResult]:
        if not len(pairs):
            return []
        counts = np.array([len(f.keypoints) for f in features], np.int64)
        kp_offset = np.concatenate([[0], np.cumsum(counts)])
        if sheets is None:
            self.b["kp"].write(np.concatenate([f.keypoints[:, :2] for f in features] or [np.zeros((0, 2))])
                               .astype(np.float32).reshape(-1, 2))
        else:
            self.b["rays"].write(np.concatenate([directions(f.keypoints, *size, sheet) for f, size, sheet
                                                 in zip(features, sizes, sheets)]).astype(np.float32))
        out = []
        for start in range(0, len(pairs), BLOCK):
            out += self._block(features, counts, kp_offset, sizes, pairs[start:start + BLOCK],
                               keys[start:start + BLOCK], sheets)
        return out

    def _verifier(self, rays: bool):
        if not rays:
            return self.k.verify
        if self._verify_rays is None:
            session = create_slang_session(self.device, {**self._defines, "SFM_RAYS": "1"})
            self._verify_rays = KernelLibrary(self.device, session).kernel(_SHADER, "verify")
        return self._verify_rays

    def _block(self, features, counts, kp_offset, sizes, pairs, keys, sheets=None) -> list[PairResult]:
        o, b, k = self.options, self.b, self.k
        P = len(pairs)
        n, m = counts[pairs[:, 0]], counts[pairs[:, 1]]
        best_offset = np.concatenate([[0], np.cumsum(n + m)])
        b["best"].ensure(int(best_offset[-1]))
        b["pairs"].write(np.stack([best_offset[:-1], n, best_offset[:-1] + n, m], 1).astype(np.uint32))
        b["counts"].ensure(P)
        b["place"].ensure(P)
        b["matches"].ensure(1)
        if self.route == CPU:
            b["best"].write(self._nearest_cpu(features, pairs))
        with self.commands.recording("sfm_match"):
            for p, (i, j) in enumerate(pairs):
                if not n[p] or not m[p] or self.route == CPU:
                    continue
                for query, train, rows, cols, offset in ((i, j, n[p], m[p], best_offset[p]),
                                                         (j, i, m[p], n[p], best_offset[p] + n[p])):
                    self.commands.dispatch(k.nearest, "sfm_match", thread_count=[-(-int(rows) // ROWS) * MATCH_GROUP, 1, 1],
                                           query=features[query].descriptors, train=features[train].descriptors,
                                           best=b["best"].storage, n=int(rows), m=int(cols), offset=int(offset),
                                           max_ratio=float(o.max_ratio), max_distance=float(o.max_distance))
            self._cross(P, mode=0)
        self._wait()
        found = b["counts"].read(np.uint32, P).astype(np.int64)
        place = np.concatenate([[0], np.cumsum(found)])
        total = int(place[-1])
        b["place"].write(place[:-1].astype(np.uint32))
        b["matches"].ensure(total)
        b["flags"].ensure(total)
        b["results"].ensure(20 * P)
        ta = np.stack([_normaliser(*sizes[i]) for i in pairs[:, 0]]) if P else np.zeros((0, 3, 3))
        tb = np.stack([_normaliser(*sizes[j]) for j in pairs[:, 1]]) if P else np.zeros((0, 3, 3))
        if sheets is not None:  # A panorama's points are directions already.
            ta[sheets[pairs[:, 0]]] = tb[sheets[pairs[:, 1]]] = np.eye(3)
        verify = self._verifier(sheets is not None)
        centre = np.concatenate([sizes[pairs[:, 0]] / 2, sizes[pairs[:, 1]] / 2], 1)
        b["norms"].write(centre.astype(np.float32))
        b["scales"].write(np.stack([ta[:, 0, 0], tb[:, 0, 0]], 1).astype(np.float32))
        b["keys"].write((np.asarray(keys, np.int64) & 0xFFFFFFFF).astype(np.uint32))
        b["verify_pairs"].write(np.stack([place[:-1], found, kp_offset[pairs[:, 0]], kp_offset[pairs[:, 1]]], 1)
                                .astype(np.uint32))
        with self.commands.recording("sfm_verify"):
            self._cross(P, mode=1)
            for first in range(0, P, 65535):
                self.commands.dispatch(verify, "sfm_verify", thread_count=[min(P - first, 65535) * VERIFY_GROUP, 1, 1],
                                       kp=b["kp" if sheets is None else "rays"].storage, matches=b["matches"].storage, pairs=b["verify_pairs"].storage,
                                       norms=b["norms"].storage, scales=b["scales"].storage, counts=b["counts"].storage,
                                       keys=b["keys"].storage, results=b["results"].storage, flags=b["flags"].storage, first=first,
                                       max_error=float(o.max_error), min_inliers=int(o.min_inliers), seed=int(o.seed))
        self._wait()
        matches = b["matches"].read(np.uint32, 2 * total).reshape(total, 2).astype(np.int64)
        flags = b["flags"].read(np.uint32, total)
        results = b["results"].read(np.float32, 20 * P).reshape(P, 20).astype(np.float64)
        out = []
        for p in range(P):
            rows = slice(place[p], place[p + 1])
            out.append(self._decide(matches[rows], flags[rows], results[p], ta[p], tb[p]))
        return out

    def _nearest_cpu(self, features: list[Features], pairs: np.ndarray) -> np.ndarray:
        """``best`` of the pairs, both ways each, as the GPU's nearest writes it."""
        o = self.options
        host = {i: features[i].read_descriptors() for i in np.unique(pairs)}

        ways = [way for i, j in pairs for way in ((i, j), (j, i))]
        if len(ways) < 4 * CPU_WORKERS and self._workers is None:  # Not worth starting them.
            run = map
        else:
            self._workers = self._workers or processes(count(CPU_WORKERS))
            run = self._workers.map
        return np.concatenate([np.zeros(0, np.uint32), *run(
            nearest_cpu, [host[i] for i, _ in ways], [host[j] for _, j in ways],
            repeat(o.max_ratio), repeat(o.max_distance))])

    def close(self) -> None:
        if self._workers is not None:
            self._workers.shutdown()
            self._workers = None

    def _cross(self, P: int, mode: int) -> None:
        b = self.b
        for first in range(0, P, 65535):
            self.commands.dispatch(self.k.crossCheck, "sfm_match", thread_count=[min(P - first, 65535) * MATCH_GROUP, 1, 1],
                                   best=b["best"].storage, pairs=b["pairs"].storage, place=b["place"].storage,
                                   matches=b["matches"].storage, counts=b["counts"].storage, first=first, mode=mode)

    def _decide(self, matches, flags, result, ta, tb) -> PairResult:
        """COLMAP's configuration from the F and H inliers."""
        o = self.options
        f_in, h_in = (flags & 1) != 0, (flags & 2) != 0
        nf, nh = int(f_in.sum()), int(h_in.sum())
        F = tb.T @ result[:9].reshape(3, 3) @ ta
        H = np.linalg.solve(tb, result[9:18].reshape(3, 3) @ ta) if nh else np.zeros((3, 3))
        F = F / (np.linalg.norm(F) or 1.0)
        if H[2, 2]:
            H = H / H[2, 2]
        if nf >= o.min_inliers:
            if nh > o.max_h_inlier_ratio * nf:
                config, mask = PLANAR_OR_PANORAMIC, h_in if nh > nf else f_in
            else:
                config, mask = UNCALIBRATED, f_in
        elif nh >= o.min_inliers:
            config, mask = PLANAR_OR_PANORAMIC, h_in
        else:
            config, mask = DEGENERATE, np.zeros(len(flags), bool)
        return PairResult(matches, np.flatnonzero(mask), config, F, H)

    def _wait(self) -> None:
        self.commands.runtime.wait_for_submit(self.commands.last_submit_id)

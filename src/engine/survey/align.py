# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Placing a chunk's reconstruction in the site frame.

Three kinds of evidence, fitted together as one weighted similarity (scale, rotation, shift):

* the GPS position of every photo (noisy, but many),
* the positions neighbouring chunks already gave the photos this chunk shares with them
  (precise relative to the neighbour, so they get a high weight: this is what removes seams),
* gravity: a gimbal keeps each camera's x axis level, so the reconstruction's up direction is
  the one perpendicular to all of them. It fixes the roll about a straight flight line, which
  positions along one line cannot.

GPS outliers are dropped after a first fit (residual above 3x the median)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ANCHOR_WEIGHT = 10.0


@dataclass
class Fit:
    scale: float
    rotation: np.ndarray
    shift: np.ndarray
    gps_rms: float
    anchor_rms: float | None
    used: int
    anchors: int
    degenerate: bool
    inliers: np.ndarray | None = None
    tolerance: float = 0.0
    local: bool = False  # levelled only: no GPS
    located: int | None = None  # photos with GPS, when not all have it

    @property
    def trusted(self) -> bool:
        """Most photos agree with their GPS under one similarity, within the tolerance."""
        if self.located is not None:
            return self.used >= max(min(6, self.located), 0.5 * self.located) and self.gps_rms <= self.tolerance
        n = len(self.inliers) if self.inliers is not None else self.used
        return self.used >= max(6, 0.5 * n) and self.gps_rms <= self.tolerance

    def apply(self, x: np.ndarray) -> np.ndarray:
        return self.scale * np.asarray(x) @ self.rotation.T + self.shift

    def summary(self) -> str:
        if self.local:
            return f"no GPS: levelled from the cameras, scale {self.scale:.4g}, no coordinate system"
        a = f", neighbours {self.anchor_rms:.2f} m ({self.anchors} shared photos)" \
            if self.anchor_rms is not None else ""
        n = self.located if self.located is not None else len(self.inliers) if self.inliers is not None else self.used
        without = len(self.inliers) - self.located if self.located is not None else 0
        return (f"scale {self.scale:.4g}, GPS residual {self.gps_rms:.2f} m over {self.used} photos"
                + (f" (fitted on the {self.used} closest of {n})" if self.used < n else "")
                + (f", {without} without GPS placed by their matches" if without else "") + a + (", gravity fixed the roll (straight flight line)" if self.degenerate else ""))


def umeyama(src: np.ndarray, dst: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Weighted similarity minimising sum w |s R src + t - dst|^2."""
    w = np.asarray(w, dtype=np.float64) / np.sum(w)
    ms, md = w @ src, w @ dst
    a, b = src - ms, dst - md
    cov = (b * w[:, None]).T @ a
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        sign[2, 2] = -1.0
    r = u @ sign @ vt
    var = float(w @ np.sum(a * a, axis=1))
    s = float(np.trace(np.diag(d) @ sign) / max(var, 1e-12))
    return s, r, md - s * r @ ms


def reconstruction_up(rotations: np.ndarray) -> np.ndarray:
    """Up in the reconstruction's frame: perpendicular to every camera's (level) x axis, on the
    side opposite to where the cameras look."""
    x_axes = rotations[:, 0, :]
    z_axes = rotations[:, 2, :]
    _, _, vt = np.linalg.svd(x_axes, full_matrices=True)
    up = vt[-1]
    if up @ z_axes.mean(axis=0) > 0:
        up = -up
    return up / np.linalg.norm(up)


def level(centres: np.ndarray, rotations: np.ndarray, spacing: float | None = None,
          ground: np.ndarray | None = None) -> Fit:
    """For photos without GPS: turn the reconstruction's up to +z, scale it so neighbouring photos
    are ``spacing`` apart (else keep the scale), the photos centred on x, y = 0 and the ground
    (median of ``ground`` points, else the photos) at z = 0."""
    centres = np.asarray(centres, dtype=np.float64)
    rotations = np.asarray(rotations, dtype=np.float64)
    # Up is perpendicular to every (level) camera x axis; with one heading, also to the (level) line
    # the photos were taken along. Upright photos have their image's down (y) and view (z) axes
    # pointing down, from a drone or from the hand: that picks the side, or the direction when
    # nothing else does.
    down = (rotations[:, 1, :] + rotations[:, 2, :]).mean(axis=0)
    _, sv, vt = np.linalg.svd(rotations[:, 0, :], full_matrices=True)
    up = vt[-1]
    if len(sv) < 2 or sv[1] < 0.1 * sv[0]:
        spread = centres - centres.mean(axis=0)
        line = np.linalg.svd(spread, full_matrices=False)[2][0] if len(centres) > 1 else vt[0]
        across = np.cross(vt[0], line)
        if np.linalg.norm(across) > 0.3:
            up = across / np.linalg.norm(across)
        else:
            plane = vt[1:]
            up = -(plane.T @ (plane @ down))
            up = up / np.linalg.norm(up) if np.linalg.norm(up) > 1e-9 else vt[-1]
    if up @ down > 0:
        up = -up
    axis = np.cross(up, [0.0, 0.0, 1.0])
    sin, cos = float(np.linalg.norm(axis)), float(up[2])
    if sin < 1e-9:
        r = np.eye(3) if cos > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        k = axis / sin
        kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        r = np.eye(3) + sin * kx + (1 - cos) * kx @ kx
    s = 1.0
    if spacing and len(centres) > 1:
        from scipy.spatial import cKDTree
        d, _ = cKDTree(centres).query(centres, k=2)
        near = float(np.median(d[:, 1]))
        s = spacing / near if near > 1e-12 else 1.0
    moved = s * centres @ r.T
    base = s * np.asarray(ground, dtype=np.float64) @ r.T if ground is not None and len(ground) else moved
    t = -np.array([moved[:, 0].mean(), moved[:, 1].mean(), float(np.median(base[:, 2]))])
    n = len(centres)
    return Fit(scale=s, rotation=r, shift=t, gps_rms=0.0, anchor_rms=None, used=n, anchors=0, degenerate=False,
               inliers=np.ones(n, dtype=bool), tolerance=float("inf"), local=True)


VERTICAL = np.array([1.0, 1.0, 1.0 / 3.0])


def gps_error(placed: np.ndarray, gps: np.ndarray) -> np.ndarray:
    """Distance to the GPS fix with the vertical counted a third (GPS heights drift more)."""
    return np.linalg.norm((placed - gps) * VERTICAL, axis=1)


def consensus(centres: np.ndarray, gps: np.ndarray, tol: float, tries: int = 400,
              seed: int = 0) -> np.ndarray:
    """The largest set of cameras one similarity puts within ``tol`` of their GPS (RANSAC):
    what is left out was glued on wrongly by the mapper or has a wrong GPS fix."""
    n = len(centres)
    if n < 4:
        return np.ones(n, dtype=bool)
    rng = np.random.default_rng(seed)
    best = np.ones(n, dtype=bool)
    best_count = -1
    ones = np.ones(3)
    for _ in range(tries):
        idx = rng.choice(n, 3, replace=False)
        g = gps[idx]
        if np.linalg.norm(np.cross(g[1] - g[0], g[2] - g[0])) < 1e-6 * max(1.0, np.ptp(g) ** 2):
            continue
        try:
            sc, r, t = umeyama(centres[idx], g, ones)
        except np.linalg.LinAlgError:
            continue
        inl = gps_error(sc * centres @ r.T + t, gps) <= tol
        count = int(inl.sum())
        if count > best_count:
            best, best_count = inl, count
    if best_count >= 3:
        sc, r, t = umeyama(centres[best], gps[best], np.ones(int(best.sum())))
        best = gps_error(sc * centres @ r.T + t, gps) <= tol
    return best


def fit(centres: np.ndarray, rotations: np.ndarray, gps: np.ndarray,
        anchors: dict[int, np.ndarray] | None = None) -> Fit:
    """The similarity taking reconstruction ``centres`` (n, 3) to the site frame.

    ``gps`` (n, 3) is each photo's GPS position in the site frame; ``anchors`` maps an index
    to the position a neighbouring chunk already gave that photo. Photos without GPS (a row that
    is not finite) have no say in the fit and move with the others; at least 3 must have it."""
    there = np.isfinite(gps).all(axis=1)
    if not there.all():
        if there.sum() < 3:
            raise ValueError("fewer than 3 of these photos have GPS")
        index = np.cumsum(there) - 1
        found = fit(centres[there], rotations[there], gps[there],
                    {int(index[i]): a for i, a in (anchors or {}).items() if there[i]})
        found.inliers, found.located = np.ones(len(centres), dtype=bool), int(there.sum())
        return found
    anchors = anchors or {}
    n = len(centres)
    extent = float(np.sqrt(np.mean(np.sum((gps - gps.mean(0)) ** 2, axis=1))))
    tol = max(4.0, 0.03 * extent)
    keep = consensus(centres, gps, 2.0 * tol)
    if keep.sum() < 3:
        keep = np.ones(n, dtype=bool)
    anchors = {i: a for i, a in anchors.items() if keep[i]}
    up = reconstruction_up(rotations)
    spread = np.linalg.svd(gps - gps.mean(axis=0), compute_uv=False)
    degenerate = spread[1] < 0.15 * spread[0]
    result = None
    for _ in range(2):
        src, dst, w = [centres[keep]], [gps[keep]], [np.ones(int(keep.sum()))]
        if anchors:
            idx = np.array(sorted(anchors))
            src.append(centres[idx])
            dst.append(np.array([anchors[i] for i in idx]))
            w.append(np.full(len(idx), max(ANCHOR_WEIGHT, 4.0 * keep.sum() / len(idx))))
        s0 = np.sqrt(np.sum((gps[keep] - gps[keep].mean(0)) ** 2)
                     / max(1e-12, np.sum((centres[keep] - centres[keep].mean(0)) ** 2)))
        length = float(np.sqrt(np.mean(np.sum((centres - centres.mean(0)) ** 2, axis=1)))) or 1.0
        lift = 0.5 * length
        src.append(centres[keep] + lift * up)
        dst.append(gps[keep] + np.array([0.0, 0.0, lift * s0]))
        w.append(np.full(int(keep.sum()), 1.0 if degenerate else 0.25))
        s, r, t = umeyama(np.vstack(src), np.vstack(dst), np.concatenate(w))
        placed = s * centres @ r.T + t
        resid = gps_error(placed, gps)
        result = (s, r, t, placed, resid)
        med = float(np.median(resid[keep]))
        new_keep = keep & (resid <= max(3.0 * med, 1.0))
        if new_keep.sum() < 3 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    s, r, t, placed, resid = result
    anchor_rms = None
    if anchors:
        idx = np.array(sorted(anchors))
        anchor_rms = float(np.sqrt(np.mean(np.sum(
            (placed[idx] - np.array([anchors[i] for i in idx])) ** 2, axis=1))))
    return Fit(scale=s, rotation=r, shift=t, gps_rms=float(np.sqrt(np.mean(resid[keep] ** 2))),
               anchor_rms=anchor_rms, used=int(keep.sum()), anchors=len(anchors),
               degenerate=bool(degenerate), inliers=np.ones(n, dtype=bool), tolerance=tol)

# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Which splats the viewer hides as floaters. The model and its file keep all of them."""
from __future__ import annotations

import numpy as np

from engine.backend.export import floater_mask

HAZE_ANGLE = 0.12
HAZE_OPACITY = 0.5  # A large splat more solid than this is a plain surface, not haze.
MIN_CLUSTER = 200
GRID = 400


def visible_mask(data: dict, eyes: np.ndarray | None = None,
                 forwards: np.ndarray | None = None) -> np.ndarray:
    """True for the splats to show. Hides the invisible and the isolated ones
    (:func:`floater_mask`) and small clusters detached from everything else; with the training
    cameras also the haze (see-through splats covering a large part of the view of their nearest
    camera) and, for photos taken from above, what hangs far below the ground or over the cameras
    without touching the rest."""
    means = np.asarray(data["means"], dtype=np.float32)
    if len(means) < 1000:
        return np.ones(len(means), bool)
    op = np.asarray(data["opacities"], dtype=np.float64).reshape(-1).clip(1e-9, 1 - 1e-9)
    keep = floater_mask(means, np.log(op / (1.0 - op)))
    if eyes is not None and len(eyes) >= 3:
        eyes = np.asarray(eyes, dtype=np.float64)
        from scipy.spatial import cKDTree
        index = np.flatnonzero(keep)
        dist, _ = cKDTree(eyes).query(means[index], workers=-1)
        size = np.exp(np.asarray(data["log_scales"]).reshape(-1, 3).max(axis=1)[index])
        keep[index[(size > HAZE_ANGLE * dist) & (op[index] < HAZE_OPACITY)]] = False
        if _from_above(forwards):
            stray = _underground(means, keep, eyes) | (keep & (means[:, 2] >= eyes[:, 2].max()))
            if stray.any():
                keep &= ~(stray & ~_supported(means, keep, eyes))
    keep &= ~_detached(means, keep)
    return keep


def _from_above(forwards) -> bool:
    if forwards is None or not len(forwards):
        return False
    return float(np.mean(np.asarray(forwards, dtype=np.float64), axis=0)[2]) < -0.6


def _supported(means: np.ndarray, keep: np.ndarray, eyes: np.ndarray) -> np.ndarray:
    """Splats in a connected body of at least :data:`MIN_CLUSTER`. The ground under a tree, a roof or a
    cable lies far below most splats of its column, but it goes on beside it: only strays hang alone."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    out = np.zeros(len(means), bool)
    index = np.flatnonzero(keep)
    pts = means[index].astype(np.float64)
    height = float(np.median(eyes[:, 2]) - np.median(pts[:, 2]))
    if height <= 0:
        out[index] = True
        return out
    # 21 bits for each axis: what lies further out than that shares the last voxel.
    vox = np.clip(np.floor((pts - np.median(pts, axis=0)) / (height / 16.0)), -(1 << 20) + 2, (1 << 20) - 2)
    step = np.array([1 << 42, 1 << 21, 1], dtype=np.int64)
    used, voxel, counts = np.unique((vox.astype(np.int64) + (1 << 20)) @ step, return_inverse=True, return_counts=True)
    links = []
    for offset in np.ndindex(3, 3, 3):
        move = int((np.array(offset) - 1) @ step)
        if move > 0:  # Half of the 26 neighbours: the other half finds the same pairs.
            at = np.minimum(np.searchsorted(used, used + move), len(used) - 1)
            found = np.flatnonzero(used[at] == used + move)
            links.append(np.stack([found, at[found]]))
    a, b = np.concatenate(links, axis=1)
    _, body = connected_components(coo_matrix((np.ones(len(a), bool), (a, b)), (len(used), len(used))), directed=False)
    out[index] = np.bincount(body, weights=counts)[body][voxel.reshape(-1)] >= MIN_CLUSTER
    return out


def _underground(means: np.ndarray, keep: np.ndarray, eyes: np.ndarray) -> np.ndarray:
    index = np.flatnonzero(keep)
    out = np.zeros(len(means), bool)
    if not len(index):
        return out
    z = means[index, 2]
    height = float(np.median(eyes[:, 2]) - np.median(z))
    if height <= 0:
        return out
    cell = np.floor(means[index, :2] / (height / 8.0)).astype(np.int64)
    key = cell[:, 0] * (1 << 32) + cell[:, 1]
    order = np.lexsort((z, key))
    starts = np.flatnonzero(np.r_[True, np.diff(key[order]) != 0])
    counts = np.diff(np.r_[starts, len(order)])
    ground = np.repeat(z[order][starts + counts // 2], counts)
    out[index[order[z[order] < ground - height / 4.0]]] = True
    out[index[z < np.median(z) - height]] = True
    return out


def _detached(means: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Small clusters of splats that touch nothing, on a grid over the bulk of the model."""
    from scipy.ndimage import label
    out = np.zeros(len(means), bool)
    index = np.flatnonzero(keep)
    if not len(index):
        return out
    pts = means[index]
    lo, hi = np.percentile(pts[:: max(1, len(pts) // 200_000)], [0.5, 99.5], axis=0)
    lo, hi = lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)
    cell = float((hi - lo).max()) / min(GRID, np.sqrt(len(pts) / 10.0))
    if cell <= 0:
        return out
    shape = np.maximum(1, np.ceil((hi - lo) / cell).astype(int))
    inside = ((pts >= lo) & (pts <= hi)).all(axis=1)
    vox = np.minimum(((pts[inside] - lo) / cell).astype(int), shape - 1)
    flat = np.ravel_multi_index(vox.T, shape)
    grid = np.bincount(flat, minlength=int(np.prod(shape))).reshape(shape)
    groups, _ = label(grid > 0, structure=np.ones((3, 3, 3)))
    group = groups.reshape(-1)[flat]
    sizes = np.bincount(group)
    small = sizes[group] < MIN_CLUSTER
    if small.mean() < 0.05:
        out[index[inside][small]] = True
    return out

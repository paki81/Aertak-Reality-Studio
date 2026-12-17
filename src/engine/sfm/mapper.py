# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Starting poses for Keystone's rounds from the matches alone, as a global mapper does (in the
manner of GLOMAP): relative poses of the verified pairs, rotation averaging, then the positions,
from GPS when the photos have it, else from the feature tracks with the rotations known. Without
GPS, photos whose scale the tracks do not tie to the rest (weakly linked clips, hovering or
panning) are left out of that solve and then placed one round at a time from the points the
others see, as an incremental mapper does.

The rounds (``engine.sfm.survey.run_group``) then triangulate, adjust and filter on the GPU, so
this replaces COLMAP's global mapper and the refinement after it. When only some photos have GPS, all
are placed from the tracks and then moved onto it (:func:`place_among`). The graph solves here are small
sparse systems (one row per pair or per observation of a few hundred tracks a photo)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
from scipy.sparse import identity
from scipy.spatial import cKDTree
from scipy.sparse.linalg import eigsh, spsolve

from engine.sfm import cube
from engine.sfm import reference as ref
from engine.sfm.rays import PairPoses, poses_on_the_processor

MIN_INLIERS = 30
MAX_ROTATION_ERROR = 5.0  # degrees, pairs disagreeing more with the averaged rotations are dropped
EPIPOLAR_PX = 2.0
TRACKS_PER_PHOTO = 300
SAMPLES, SAMPLES_UP_TO = 5, 500  # samples of the tracks to try when one does not place every photo, in so small a group
THREADS = 8
FAR = 20.0  # times the median distance from the middle: a camera the track solve flung away
MIN_CORE = 8
PLACE_PX = 4.0  # reprojection error of a point that supports a photo's centre
GPS_ANGLE = np.radians(3.0)  # the same where the points come from photos standing at their GPS, metres off
MIN_PLACED = 30  # points a photo needs to be placed by
MIN_PARALLAX = np.radians(1.0)  # widest angle between a point's rays for it to be used
MIN_JOIN = 6  # pairs between two parts that must agree to join them,
JOIN_SHARE = 0.2  # and their share of all the pairs between them: fewer agree by chance
JOIN_DEGREES = 3.0  # how far a joining pair's direction may be off
STACKED, STACKED_SHARE = 1e-3, 0.05  # more than 5% of the photos within 1e-3 of the scale of another


@dataclass
class Edge:
    i: int
    j: int
    rotation: np.ndarray     # R_j R_i^T
    direction: np.ndarray    # c_i - c_j in camera j, unit
    inliers: int
    matches: np.ndarray      # keypoint pairs that fit the pose


def _poses_from_rays(sv, pairs: list, gpu, say: Callable[[str], None]) -> list[Edge]:
    """The poses of pairs with a panorama (:mod:`engine.sfm.rays`), all at once on the GPU; on the
    processor's cores without one, or when it cannot."""
    scale = sv.params[sv.cameras, 0]
    rays = {}
    for k in {k for i, j, _ in pairs for k in (i, j)}:
        d = sv.bearings(int(k))
        rays[k] = d / np.linalg.norm(d, axis=1, keepdims=True)
    found = None
    if gpu is not None:
        try:
            found = PairPoses(gpu.commands, gpu.kernels).find(rays, pairs, scale, EPIPOLAR_PX)
        except RuntimeError as error:
            say(f"the graphics card could not place the pairs of panoramas ({error}): using the processor")
    if found is None:
        found = poses_on_the_processor([(rays[i][m[:, 0]], rays[j][m[:, 1]], EPIPOLAR_PX, (scale[i], scale[j]))
                                        for i, j, m in pairs])
    return [Edge(i, j, *pose[:2], int(pose[2].sum()), m[pose[2]]) for (i, j, m), pose in zip(pairs, found)
            if pose[2].sum() >= MIN_INLIERS]


def relative_poses(sv, photos: np.ndarray, stopped: Callable[[], bool] = lambda: False, gpu=None,
                   say: Callable[[str], None] = print) -> list[Edge]:
    """The essential matrix of each verified pair (five points, RANSAC) and its pose; with a
    panorama, from rays (:func:`_poses_from_rays`)."""
    member = np.zeros(len(sv.names), bool)
    member[photos] = True
    pairs = [(i, j, m) for i, j, m in sv.pairs if member[i] and member[j] and len(m) >= MIN_INLIERS]
    whole = np.array([f is not None for f in sv.faces], bool)
    around = [p for p in pairs if whole[p[0]] or whole[p[1]]]
    pairs = [p for p in pairs if not (whole[p[0]] or whole[p[1]])]
    points = {int(k): sv.bearings(int(k))[:, :2] for k in photos if not whole[k]}
    focal = sv.params[:, 0]

    def one(pair) -> Edge | None:
        if stopped():
            return None
        i, j, m = pair
        a, b = points[i][m[:, 0]], points[j][m[:, 1]]
        threshold = EPIPOLAR_PX / np.sqrt(focal[sv.cameras[i]] * focal[sv.cameras[j]])
        E, mask = cv2.findEssentialMat(a, b, np.eye(3), cv2.RANSAC, 0.999, threshold, 1000)
        if E is None or E.shape[0] < 3:
            return None
        count, R, t, mask = cv2.recoverPose(E[:3], a, b, np.eye(3), mask=mask)
        if count < MIN_INLIERS:
            return None
        fit = m[mask.reshape(-1) > 0]
        return Edge(i, j, R, t.reshape(3) / max(np.linalg.norm(t), 1e-12), int(count), fit)  # t = R_j (c_i - c_j)

    with ThreadPoolExecutor(THREADS) as pool:
        edges = [e for e in pool.map(one, pairs) if e is not None]
    if around:
        edges += _poses_from_rays(sv, around, gpu, say)
    if stopped():
        raise RuntimeError("stopped")
    return edges


def _log(R: np.ndarray) -> np.ndarray:
    """so(3) vectors of rotations (n, 3, 3)."""
    cos = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)
    theta = np.arccos(cos)
    w = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    s = np.sin(theta)
    scale = np.where(s > 1e-7, theta / np.maximum(2 * s, 1e-300), 0.5)
    out = w * scale[:, None]
    near_pi = (s <= 1e-7) & (theta > 1)
    if near_pi.any():  # Axis from the diagonal.
        for k in np.flatnonzero(near_pi):
            d = np.sqrt(np.maximum((np.diag(R[k]) + 1) / 2, 0))
            axis = d * np.sign(np.where(w[k] == 0, 1, w[k]))
            out[k] = np.pi * axis / max(np.linalg.norm(axis), 1e-12)
    return out


def average_rotations(n: int, edges: list[Edge], iterations: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera rotations of the n photos (spanning tree, then iteratively reweighted
    least squares on the pairs' errors in so(3)) and which photos the pairs reach."""
    ii = np.array([e.i for e in edges])
    jj = np.array([e.j for e in edges])
    Rij = np.stack([e.rotation for e in edges])
    weight = np.array([e.inliers for e in edges], float)
    graph = coo_matrix((-weight, (ii, jj)), shape=(n, n)).tocsr()
    tree = minimum_spanning_tree(graph)
    tree = (tree + tree.T).tocsr()
    root = int(np.argmax(np.bincount(np.r_[ii, jj], minlength=n)))
    order, parent = breadth_first_order(tree, root, directed=False)
    reached = np.zeros(n, bool)
    reached[order] = True
    R = np.tile(np.eye(3), (n, 1, 1))
    lookup = {(e.i, e.j): e.rotation for e in edges}
    for k in order[1:]:
        p = parent[k]
        R[k] = lookup[(p, k)] @ R[p] if (p, k) in lookup else lookup[(k, p)].T @ R[p]
    use = reached[ii] & reached[jj]
    index = np.full(n, -1)
    free = reached.copy()
    free[root] = False
    index[free] = np.arange(free.sum())
    for _ in range(iterations):
        r = _log(np.einsum("nab,ncb,ndc->nad", R[jj], R[ii], Rij))  # R_j R_i^T R_ij^T
        angle = np.linalg.norm(r, axis=1)
        w = weight / np.sqrt(angle ** 2 + np.radians(0.5) ** 2) * use  # L1-like IRLS
        rhs = -np.einsum("nba,nb->na", R[jj], r)                         # d_j - d_i = -R_j^T r
        rows, cols, vals = [], [], []
        b = np.zeros(3 * free.sum())
        for a, sign in ((ii, -1.0), (jj, 1.0)):
            for c, other in ((ii, -1.0), (jj, 1.0)):
                ok = (index[a] >= 0) & (index[c] >= 0) & (w > 0)
                for d in range(3):
                    rows.append(3 * index[a[ok]] + d)
                    cols.append(3 * index[c[ok]] + d)
                    vals.append(sign * other * w[ok])
            ok = (index[a] >= 0) & (w > 0)
            np.add.at(b, (3 * index[a[ok]][:, None] + np.arange(3)).reshape(-1), (sign * w[ok, None] * rhs[ok]).reshape(-1))
        A = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(b), len(b)))
        delta = np.zeros((n, 3))
        delta[free] = spsolve((A + 1e-12 * identity(len(b))).tocsc(), b).reshape(-1, 3)
        R = np.einsum("nab,nbc->nac", R, ref.so3_exp(delta))
        if np.abs(delta).max() < 1e-7:
            break
    r = _log(np.einsum("nab,ncb,ndc->nad", R[jj], R[ii], Rij))
    good = np.degrees(np.linalg.norm(r, axis=1)) <= MAX_ROTATION_ERROR
    return R, reached, use & good


def align_to_gps(R: np.ndarray, edges: list[Edge], kept: np.ndarray, gps: np.ndarray) -> np.ndarray:
    """The averaged rotations turned into the GPS frame: the world rotation that best takes the
    pairs' baseline directions to the GPS ones (long baselines only)."""
    ii = np.array([e.i for e in edges])[kept]
    jj = np.array([e.j for e in edges])[kept]
    d = np.einsum("nba,nb->na", R[jj], np.stack([e.direction for e in edges])[kept])
    g = gps[ii] - gps[jj]
    length = np.linalg.norm(g, axis=1)
    w = (length > np.percentile(length, 25)).astype(float)
    g = g / np.maximum(length, 1e-9)[:, None]
    for _ in range(4):
        u, _, vt = np.linalg.svd((g * w[:, None]).T @ d)
        G = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
        err = np.degrees(np.arccos(np.clip(np.einsum("na,na->n", d @ G.T, g), -1, 1)))
        w = w * (err < max(10.0, 3 * np.median(err[w > 0])))
    return np.einsum("nab,cb->nac", R, G)  # R_k G^T


def _skew(v: np.ndarray) -> np.ndarray:
    z = np.zeros(len(v))
    return np.stack([np.stack([z, -v[:, 2], v[:, 1]], 1), np.stack([v[:, 2], z, -v[:, 0]], 1),
                     np.stack([-v[:, 1], v[:, 0], z], 1)], 1)


def pose_tracks(sv, edges: list[Edge], kept: np.ndarray) -> np.ndarray:
    """Track of every keypoint (-1 for none) from the matches that fit the kept pairs' poses;
    tracks through one photo twice are dropped."""
    offset = np.cumsum([0] + [len(k) for k in sv.kp])
    pairs = [e for e, k in zip(edges, kept) if k]
    a = np.concatenate([e.matches[:, 0] + offset[e.i] for e in pairs])
    b = np.concatenate([e.matches[:, 1] + offset[e.j] for e in pairs])
    total = int(offset[-1])
    _, label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(total, total)), directed=False)
    linked = np.zeros(total, bool)
    linked[a] = linked[b] = True
    photo = np.searchsorted(offset, np.arange(total), side="right") - 1
    label[~linked] = -1
    seen = np.unique(np.stack([label[linked], photo[linked]], 1), axis=0)
    twice = np.bincount(seen[:, 0], minlength=label.max() + 1) != np.bincount(label[linked], minlength=label.max() + 1)
    label[linked & twice[np.maximum(label, 0)]] = -1
    return label


def positions_from_tracks(sv, photos: np.ndarray, R: np.ndarray, tracks: np.ndarray,
                          iterations: int = 3, seed: int = 0) -> np.ndarray:
    """Camera centres with the rotations known, by LiGT (Cai et al. 2021): on each of ``tracks``
    the two views of widest parallax give the point's depth linearly in their centres, and every
    other view's ray must pass through that point. The centres (first photo at the origin) are
    the smallest eigenvector of the resulting quadratic form; views whose rays then miss by more
    than a few degrees are dropped and it is solved again."""
    where = np.full(len(sv.names), -1)
    where[photos] = np.arange(len(photos))
    offset = np.cumsum([0] + [len(k) for k in sv.kp])
    length = np.bincount(tracks[tracks >= 0])
    dice = np.random.default_rng(seed).random(len(length))
    obs_photo, obs_track, rays = [], [], []
    for p in photos:
        t = tracks[offset[p]:offset[p + 1]]
        pick = np.flatnonzero((t >= 0) & (length[np.maximum(t, 0)] >= 3))
        if len(pick) > TRACKS_PER_PHOTO:
            pick = pick[np.argsort(dice[t[pick]])[:TRACKS_PER_PHOTO]]
        u = sv.bearings(int(p))[pick] @ R[p]  # R^T m, in rows
        obs_photo.append(np.full(len(pick), where[p]))
        obs_track.append(t[pick])
        rays.append(u / np.linalg.norm(u, axis=1, keepdims=True))
    return ligt(np.concatenate(obs_photo), np.concatenate(obs_track), np.concatenate(rays), len(photos), iterations)


def ligt(obs_photo: np.ndarray, obs_track: np.ndarray, rays: np.ndarray, n: int, iterations: int = 3) -> np.ndarray:
    """Centres of n cameras from unit world rays (photo, track) by LiGT; see positions_from_tracks."""
    use = np.ones(len(rays), bool)
    centres = np.zeros((n, 3))
    for _ in range(iterations):
        keep = use & (np.bincount(obs_track[use], minlength=obs_track.max() + 1)[obs_track] >= 3)
        o_photo, o_track, o_rays = obs_photo[keep], obs_track[keep], rays[keep]
        order = np.argsort(o_track, kind="stable")
        o_photo, o_track, o_rays = o_photo[order], o_track[order], o_rays[order]
        starts = np.flatnonzero(np.r_[True, o_track[1:] != o_track[:-1]])
        lengths = np.diff(np.r_[starts, len(o_track)])
        rows, cols, vals = [], [], []
        base_of = np.zeros((0, 2), int)
        for L in np.unique(lengths):
            idx = starts[lengths == L][:, None] + np.arange(L)              # (T, L)
            u = o_rays[idx]
            cross = np.linalg.norm(np.cross(u[:, :, None], u[:, None, :]), axis=-1)
            flat = cross.reshape(len(idx), -1).argmax(1)
            l, r = np.divmod(flat, L)
            T = np.arange(len(idx))
            ul, ur = u[T, l], u[T, r]
            w = np.cross(ur, ul)
            theta2 = (w * w).sum(1)
            a = np.cross(ur, w)                                             # theta2 d_l = a . (c_l - c_r)
            others = np.ones((len(idx), L), bool)
            others[T, l] = others[T, r] = False
            ti, k = np.nonzero(others)
            ui = _skew(u[ti, k])
            Bl = ui @ (theta2[ti, None, None] * np.eye(3) + ul[ti, :, None] * a[ti, None, :])
            Br = -ui @ (ul[ti, :, None] * a[ti, None, :])
            Bi = -theta2[ti, None, None] * ui
            J = np.concatenate([Bl, Bi, Br], 2) / theta2[ti, None, None]    # (K, 3, 9) on c_l, c_i, c_r
            cams = np.stack([o_photo[idx[ti, l[ti]]], o_photo[idx[ti, k]], o_photo[idx[ti, r[ti]]]], 1)
            JtJ = np.einsum("kai,kaj->kij", J, J)                           # (K, 9, 9)
            index = (3 * cams[:, :, None] + np.arange(3)).reshape(-1, 9)
            rows.append(np.broadcast_to(index[:, :, None], JtJ.shape).reshape(-1))
            cols.append(np.broadcast_to(index[:, None, :], JtJ.shape).reshape(-1))
            vals.append(JtJ.reshape(-1))
            base_of = np.vstack([base_of, np.stack([idx[T, l], idx[T, r]], 1)])
        M = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * n, 3 * n))
        sub = M[3:, 3:]
        sub = sub / abs(sub.diagonal()).mean()
        if sub.shape[0] <= 3000:
            vec = np.linalg.eigh(sub.toarray())[1][:, :1]
        else:
            vec = eigsh(sub.tocsc(), k=1, sigma=0, which="LM")[1]
        centres = np.vstack([np.zeros(3), vec[:, 0].reshape(-1, 3)])
        # Each track's point from its base pair, then every ray's angle to it.
        bl, br = base_of[:, 0], base_of[:, 1]
        cl, cr = centres[o_photo[bl]], centres[o_photo[br]]
        ul, ur = o_rays[bl], o_rays[br]
        w = np.cross(ur, ul)
        depth = np.einsum("na,na->n", np.cross(ur, w), cl - cr) / np.maximum((w * w).sum(1), 1e-300)
        if np.median(depth) < 0:
            centres, depth = -centres, -depth
            cl = -cl
        X = cl + depth[:, None] * ul
        point = np.zeros((o_track.max() + 1, 3))
        point[o_track[bl]] = X
        v = point[o_track] - centres[o_photo]
        angle = np.arccos(np.clip(np.einsum("na,na->n", v, o_rays) / np.maximum(np.linalg.norm(v, axis=1), 1e-300), -1, 1))
        bad = np.zeros(len(rays), bool)
        bad[np.flatnonzero(keep)[order]] = angle > max(np.radians(3.0), 3 * np.median(angle))
        use &= ~bad
    spread = np.median(np.linalg.norm(centres - np.median(centres, 0), axis=1))
    return centres / max(spread, 1e-12)


def consistent_positions(sv, photos: np.ndarray, R: np.ndarray, tracks: np.ndarray, seed: int = 0):
    """(photos, centres) of the track solve without the photos whose scale the tracks do not tie
    to the rest: the eigenvector flings such groups far out or collapses them onto one point.
    Those are left out and the rest is solved again; None when no solve settles."""
    offset = np.cumsum([0] + [len(k) for k in sv.kp])
    for _ in range(8):
        photos = _tied(photos, tracks, offset)
        if len(photos) < MIN_CORE:
            return None
        centres = positions_from_tracks(sv, photos, R, tracks, seed=seed)
        d = np.linalg.norm(centres - np.median(centres, 0), axis=1)
        scale = max(float(np.median(d)), 1e-12)
        bad = d > FAR * scale
        if not bad.any():
            gap = cKDTree(centres).query(centres, k=2)[0][:, 1]
            stacked = gap < STACKED * scale
            bad = stacked if stacked.sum() > STACKED_SHARE * len(photos) else bad
        if not bad.any():
            return photos, centres
        photos = photos[~bad]
    return None


def _tied(photos: np.ndarray, tracks: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """The photos that see MIN_PLACED tracks seen by 3 of them, until all do (one left alone,
    as the first photo the solve pins at the origin can be, says nothing of where it is)."""
    while len(photos):
        own = [tracks[offset[p]:offset[p + 1]] for p in photos]
        length = np.bincount(np.concatenate([t[t >= 0] for t in own] + [np.zeros(0, int)]),
                             minlength=int(tracks.max()) + 1)
        seen = np.array([int((length[t[t >= 0]] >= 3).sum()) for t in own])
        if (seen >= MIN_PLACED).all():
            break
        photos = photos[seen >= MIN_PLACED]
    return photos


def seed_positions(sv, photos: np.ndarray, R: np.ndarray, tracks: np.ndarray, edges: list[Edge],
                   kept: np.ndarray, seed: int = 0):
    """A core that the tracks surely tie together: the photo with the most kept pairs and the
    photos it pairs with; None when even that does not settle."""
    member = np.zeros(len(sv.names), bool)
    member[photos] = True
    pairs = np.array([(e.i, e.j) for e, k in zip(edges, kept) if k and member[e.i] and member[e.j]])
    if not len(pairs):
        return None
    hub = np.argmax(np.bincount(pairs.reshape(-1), minlength=len(sv.names)))
    near = np.unique(np.r_[hub, pairs[pairs[:, 0] == hub, 1], pairs[pairs[:, 1] == hub, 0]])
    return consistent_positions(sv, near, R, tracks, seed)


def _rays(sv, photo: int, R: np.ndarray) -> np.ndarray:
    """Unit world rays of a photo's keypoints."""
    u = sv.bearings(photo) @ R[photo]
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def triangulate(track: np.ndarray, centre: np.ndarray, ray: np.ndarray, count: int,
                max_angle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The point of each track nearest its rays (centre + depth * ray), and whether it is
    usable: two rays at least MIN_PARALLAX apart and in front, within ``max_angle`` of it."""
    P = np.eye(3) - ray[:, :, None] * ray[:, None, :]
    A = np.stack([np.bincount(track, P[:, i, j], count) for i in range(3) for j in range(3)], 1).reshape(-1, 3, 3)
    Pc = np.einsum("nij,nj->ni", P, centre)
    b = np.stack([np.bincount(track, Pc[:, i], count) for i in range(3)], 1)
    seen = np.bincount(track, minlength=count)
    # Two rays at angle t: the smallest eigenvalue of A is 1 - cos t.
    ok = (seen >= 2) & (np.linalg.eigvalsh(A)[:, 0] >= 1 - np.cos(MIN_PARALLAX))
    X = np.zeros((count, 3))
    X[ok] = np.linalg.solve(A[ok], b[ok][:, :, None])[:, :, 0]
    v = X[track] - centre
    cos = np.einsum("na,na->n", v, ray) / np.maximum(np.linalg.norm(v, axis=1), 1e-300)
    good = cos >= np.cos(max_angle)
    ok &= np.bincount(track, good, count) >= 2
    return X, ok


def centre_from_points(X: np.ndarray, ray: np.ndarray, max_angle: float, trials: int = 200,
                       seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A photo's centre with its rotation known, from points X it sees along ``ray`` (each:
    ray x (X - c) = 0), by 2-point RANSAC then least squares on the inliers."""
    S = _skew(ray)
    rhs = np.einsum("nij,nj->ni", S, X)

    def solve(k):
        return np.linalg.lstsq(S[k].reshape(-1, 3), rhs[k].reshape(-1), rcond=None)[0]

    def inliers(c):
        v = X - c
        cos = np.einsum("na,na->n", v, ray) / np.maximum(np.linalg.norm(v, axis=1), 1e-300)
        return cos >= np.cos(max_angle)

    rng = np.random.default_rng(seed)
    best = np.zeros(len(X), bool)
    for _ in range(trials):
        fit = inliers(solve(rng.choice(len(X), 2, replace=False)))
        if fit.sum() > best.sum():
            best = fit
    if best.sum() < 2:
        return np.zeros(3), best
    c = solve(np.flatnonzero(best))
    return c, inliers(c)


def _points(sv, pos: dict[int, np.ndarray], R: np.ndarray, tracks: np.ndarray, offset: np.ndarray,
            count: int, angle: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The tracks' points (see :func:`triangulate`) from the photos placed at ``pos``."""
    obs = [(tracks[offset[p]:offset[p + 1]], p) for p in pos]
    track = np.concatenate([t[t >= 0] for t, _ in obs])
    ray = np.concatenate([_rays(sv, p, R)[t >= 0] for t, p in obs])
    centre = np.concatenate([np.broadcast_to(pos[p], ((t >= 0).sum(), 3)) for t, p in obs])
    cap = np.concatenate([np.full((t >= 0).sum(), angle or PLACE_PX / sv.params[sv.cameras[p], 0]) for t, p in obs])
    return triangulate(track, centre, ray, count, cap)


def place_rest(sv, group: np.ndarray, core: np.ndarray, centres: np.ndarray, R: np.ndarray,
               tracks: np.ndarray, angle: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(photos, centres): the core's, then in rounds every other photo of ``group`` that sees
    MIN_PLACED of the points the placed photos give, its rotation kept. ``angle``: how far a
    point may be off its ray, instead of PLACE_PX."""
    offset = np.cumsum([0] + [len(k) for k in sv.kp])
    count = int(tracks.max()) + 1
    pos = {int(p): c for p, c in zip(core, centres)}
    todo = [int(p) for p in group if int(p) not in pos]
    while todo:
        X, ok = _points(sv, pos, R, tracks, offset, count, angle)
        placed = {}
        for p in todo:
            t = tracks[offset[p]:offset[p + 1]]
            sel = np.flatnonzero(t >= 0)
            sel = sel[ok[t[sel]]]
            if len(sel) < MIN_PLACED:
                continue
            c, fit = centre_from_points(X[t[sel]], _rays(sv, p, R)[sel],
                                        angle or PLACE_PX / sv.params[sv.cameras[p], 0], seed=p)
            if fit.sum() >= MIN_PLACED:
                placed[p] = c
        if not placed:
            break
        pos.update(placed)
        todo = [p for p in todo if p not in placed]
    photos = np.array(sorted(pos))
    return photos, np.array([pos[p] for p in photos])


def _project(M: np.ndarray) -> np.ndarray:
    """The rotation nearest M."""
    u, _, vt = np.linalg.svd(M)
    return u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt


def join(main: dict[int, np.ndarray], part: dict[int, np.ndarray], R: np.ndarray, edges: list[Edge],
         trials: int = 500, seed: int = 0) -> tuple[float, np.ndarray, np.ndarray] | None:
    """(scale, turn, shift) taking a separately placed ``part`` into ``main``'s frame (centres
    c -> scale turn c + shift, rotations R -> R turn^T), from the pairs with one photo in each:
    their relative rotations give the turn, their directions between centres the scale and
    shift (two pairs a sample, RANSAC). None when fewer than MIN_JOIN pairs, or JOIN_SHARE of
    them, agree: a part joined wrongly shows everything twice, one left out only misses."""
    turns, rows = [], []
    for e in edges:
        if e.i in main and e.j in part:      # R_j' = rotation R_i = R_j turn^T
            moved = e.rotation @ R[e.i]
            turns.append(moved.T @ R[e.j])
            rows.append((moved.T @ e.direction, main[e.i], part[e.j], 1.0))
        elif e.i in part and e.j in main:    # R_j = rotation R_i turn^T
            turns.append(R[e.j].T @ e.rotation @ R[e.i])
            rows.append((R[e.j].T @ e.direction, main[e.j], part[e.i], -1.0))
    if len(rows) < MIN_JOIN:
        return None
    turns = np.array(turns)
    close = np.array([np.linalg.norm(_log(np.einsum("nab,cb->nac", turns, G)), axis=1) < np.radians(MAX_ROTATION_ERROR)
                      for G in turns])
    agree = close[np.argmax(close.sum(1))]
    if agree.sum() < MIN_JOIN:
        return None
    turn = _project(turns[agree].sum(0))
    # Each pair: the direction d (world) of c_i - c_j, so d x (c_main - (scale turn c_part + shift)) = +-0.
    d = np.array([r[0] for r in rows])[agree]
    cm = np.array([r[1] for r in rows])[agree]
    cp = np.array([r[2] for r in rows])[agree] @ turn.T
    sign = np.array([r[3] for r in rows])[agree]
    D = _skew(d)
    A = np.concatenate([np.einsum("nij,nj->ni", D, cp)[:, :, None], D], 2)  # unknowns (scale, shift)
    b = np.einsum("nij,nj->ni", D, cm)

    def fits(x):
        v = (cm - x[0] * cp - x[1:]) * sign[:, None]
        cos = np.einsum("na,na->n", v, d) / np.maximum(np.linalg.norm(v, axis=1), 1e-300)
        return cos >= np.cos(np.radians(JOIN_DEGREES))

    def solve(k):
        return np.linalg.lstsq(A[k].reshape(-1, 4), b[k].reshape(-1), rcond=None)[0]

    rng = np.random.default_rng(seed)
    best = np.zeros(len(d), bool)
    for _ in range(trials):
        x = solve(rng.choice(len(d), 2, replace=False))
        if x[0] > 0 and (f := fits(x)).sum() > best.sum():
            best = f
    if best.sum() < MIN_JOIN:
        return None
    x = solve(np.flatnonzero(best))
    if x[0] <= 0 or fits(x).sum() < max(MIN_JOIN, JOIN_SHARE * len(rows)):
        return None
    return float(x[0]), turn, x[1:]


def place_all(sv, group: np.ndarray, R: np.ndarray, edges: list[Edge], kept: np.ndarray,
              seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """(photos, rotations, centres, what was done) of the photos of ``group`` the tracks place: a consistent
    core and the photos placed from its points; then the same for the photos left, each such
    part joined to the first through the pairs between them (also those rotation averaging set
    aside: it averages over all, so a weakly linked part's pairs disagree with it), and a last
    round of placing from all of them."""
    tracks = pose_tracks(sv, edges, kept)
    turned = R.copy()
    main: dict[int, np.ndarray] = {}
    rest, parts, apart = group, 0, 0
    while len(rest) >= MIN_CORE:
        found = (consistent_positions(sv, rest, R, tracks, seed)
                 or seed_positions(sv, rest, R, tracks, edges, kept, seed))
        if found is None:
            break
        photos, centres = place_rest(sv, rest, *found, R, tracks)
        rest = np.setdiff1d(rest, photos)
        part = {int(p): c for p, c in zip(photos, centres)}
        if not main:
            main = part
            continue
        fit = join(main, part, R, edges)
        if fit is None:
            apart += len(part)
            continue
        scale, turn, shift = fit
        for p, c in part.items():
            main[p] = scale * turn @ c + shift
            turned[p] = R[p] @ turn.T
        parts += 1
    if not main:
        return np.zeros(0, int), np.zeros((0, 3, 3)), np.zeros((0, 3)), ""
    keys = np.array(sorted(main))
    photos, centres = place_rest(sv, group, keys, np.array([main[p] for p in keys]), turned, tracks)
    joined = f", {parts} more part{'s' if parts != 1 else ''} joined" if parts else ""
    left = len(group) - len(photos)
    done = (f"positions of {len(photos):,} photos from the tracks and the points they see{joined}"
            + (f"; {left:,} left out" + (f" ({apart:,} in parts with too few pairs to the rest)" if apart else "")
               if left else ""))
    return photos, turned[photos], centres, done


def place(sv, group: np.ndarray, R: np.ndarray, edges: list[Edge], kept: np.ndarray,
          say: Callable[[str], None] = print,
          stopped: Callable[[], bool] = lambda: False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(photos, rotations, centres) of ``group``: one solve of a sample of the tracks when that
    places all, else :func:`place_all`. Whether a weakly linked clip holds can hang on which
    tracks were drawn, so other samples are tried and the one that places the most photos wins."""
    tracks, best = pose_tracks(sv, edges, kept), None
    for seed in range(SAMPLES if len(group) <= SAMPLES_UP_TO else 1):
        if stopped():
            raise RuntimeError("stopped")
        core = consistent_positions(sv, group, R, tracks, seed)
        if core is not None and len(core[0]) == len(group):
            return group, R[group], core[1]
        found = place_all(sv, group, R, edges, kept, seed)
        if best is None or len(found[0]) > len(best[0]):
            best = found
        if len(best[0]) == len(group):
            break
    if len(best[0]):
        say(best[3])
    return best[:3]


def place_among(sv, group: np.ndarray, R: np.ndarray, edges: list[Edge], kept: np.ndarray, gps: np.ndarray,
                say: Callable[[str], None] = print,
                stopped: Callable[[], bool] = lambda: False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(photos, rotations, centres) in the GPS frame of a ``group`` in which some photos have no
    GPS (NaN): all placed from the tracks, then moved as one onto the GPS of those that have it.
    What the tracks do not place stands at its GPS, or is placed from the points the others see.
    Where the tracks and the GPS do not agree, the photos with GPS stand at it and the others
    are placed from the points those see."""
    from engine.survey import align
    known = np.isfinite(gps).all(1)
    photos, turned, centres = place(sv, group, R, edges, kept, say, stopped)
    fit = None
    if known[photos].sum() >= 3:
        whole = sv.cubes[sv.cameras[photos]]
        fit = align.fit(centres, np.where(whole[:, None, None], cube.looking_down(turned), turned), gps[photos])
    if fit is not None and fit.trusted:
        R = R @ fit.rotation.T
        R[photos] = turned @ fit.rotation.T
        pos = {int(p): c for p, c in zip(photos, fit.apply(centres))}
    else:
        both = kept & np.array([known[e.i] and known[e.j] for e in edges])
        if both.sum() < 3:
            say(f"too few of these {len(group):,} photos have GPS to say where they are")
            return np.zeros(0, int), np.zeros((0, 3, 3)), np.zeros((0, 3))
        R, pos = align_to_gps(R, edges, both, gps), {}
    for p in group[known[group]]:
        pos.setdefault(int(p), gps[p])
    if len(pos) < len(group):
        core = np.array(sorted(pos))
        photos, centres = place_rest(sv, group, core, np.array([pos[p] for p in core]), R,
                                     pose_tracks(sv, edges, kept), GPS_ANGLE)
        pos = {int(p): c for p, c in zip(photos, centres)}
    photos = np.array(sorted(pos))
    say(f"{int((~known[photos]).sum()):,} of {int((~known[group]).sum()):,} photos without GPS "
        "placed among those with it")
    return photos, R[photos], np.array([pos[p] for p in photos])


def start(sv, gps: np.ndarray | None = None, say: Callable[[str], None] = print,
          stopped: Callable[[], bool] = lambda: False, gpu=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rotations, centres, registered) of every photo of ``sv``; the centres are the GPS ones
    when given, else in an arbitrary frame and scale. Photos whose GPS is NaN are placed among
    the others (:func:`place_among`)."""
    n = len(sv.names)
    rot, pos, registered = np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3)), np.zeros(n, bool)
    for photos in sv.groups:
        edges = relative_poses(sv, photos, stopped, gpu, say)
        if len(edges) < len(photos) - 1:
            say(f"{len(edges)} pairs give a relative pose for {len(photos)} photos")
        if not edges:
            continue
        R, reached, kept = average_rotations(n, edges)
        group = np.asarray(photos)[reached[photos]]
        _, label = connected_components(coo_matrix(
            (np.ones(int(kept.sum())), (np.array([e.i for e in edges])[kept], np.array([e.j for e in edges])[kept])),
            shape=(n, n)), directed=False)
        sizes = np.bincount(label[group])
        group = group[label[group] == np.argmax(sizes)]
        if len(group) < 3:
            continue
        say(f"rotations of {len(group):,} photos from {int(kept.sum()):,} pairs")
        if gps is not None and not np.isfinite(gps[group]).all():
            group, turned, centres = place_among(sv, group, R, edges, kept, gps, say, stopped)
            if not len(group):
                continue
            rot[group], pos[group] = turned, centres
        elif gps is not None:
            rot[group] = align_to_gps(R, edges, kept, gps)[group]
            pos[group] = gps[group]
        else:
            group, turned, centres = place(sv, group, R, edges, kept, say, stopped)
            if not len(group):
                say("the tracks do not place these photos together")
                continue
            rot[group], pos[group] = turned, centres
        registered[group] = True
    return rot, pos, registered

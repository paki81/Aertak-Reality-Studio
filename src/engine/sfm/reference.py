"""Float64 numpy reference of ``shaders/sfm/camera.slang``: COLMAP's camera models as Keystone
projects them, with the Jacobians of the reprojection residual."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.sfm.cube import ROTATIONS


@dataclass(frozen=True)
class Model:
    id: int
    num_focal: int
    num_extra: int

    @property
    def num_params(self) -> int:
        return self.num_focal + 2 + self.num_extra


MODELS = {
    "SIMPLE_PINHOLE": Model(0, 1, 0),
    "PINHOLE": Model(1, 2, 0),
    "SIMPLE_RADIAL": Model(2, 1, 1),
    "RADIAL": Model(3, 1, 2),
    "OPENCV": Model(4, 2, 4),
    "FULL_OPENCV": Model(6, 2, 8),
}


def model_info(name: str) -> Model:
    if name not in MODELS:
        raise ValueError(f"unsupported camera model {name!r}; choose from {', '.join(MODELS)}")
    return MODELS[name]


def full_params(name: str, params: np.ndarray):
    """(f (n, 2), c (n, 2), k (n, 8)) in FULL_OPENCV order of ``params`` (n, P)."""
    info = model_info(name)
    params = np.asarray(params, dtype=np.float64)
    nf = info.num_focal
    f = np.repeat(params[:, :1], 2, 1) if nf == 1 else params[:, :2]
    k = np.zeros((len(params), 8))
    k[:, :info.num_extra] = params[:, nf + 2:]
    return f, params[:, nf:nf + 2], k


def distort(k: np.ndarray, ab: np.ndarray):
    """m (n, 2), dm/d(a, b) (n, 2, 2), dm/dk (n, 2, 8)."""
    a, b = ab[:, 0], ab[:, 1]
    k1, k2, p1, p2, k3, k4, k5, k6 = k.T
    r2 = a * a + b * b
    num = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    den = 1 + k4 * r2 + k5 * r2 ** 2 + k6 * r2 ** 3
    radial = num / den
    g = ((k1 + 2 * k2 * r2 + 3 * k3 * r2 ** 2) - radial * (k4 + 2 * k5 * r2 + 3 * k6 * r2 ** 2)) / den
    m = np.stack([a * radial + 2 * p1 * a * b + p2 * (r2 + 2 * a * a),
                  b * radial + 2 * p2 * a * b + p1 * (r2 + 2 * b * b)], -1)
    cross = 2 * g * a * b + 2 * p1 * a + 2 * p2 * b
    dm = np.stack([radial + 2 * g * a * a + 2 * p1 * b + 6 * p2 * a, cross,
                   cross, radial + 2 * g * b * b + 2 * p2 * a + 6 * p1 * b], -1).reshape(-1, 2, 2)
    v, w = ab / den[:, None], -ab * (radial / den)[:, None]
    dk = np.stack([v * r2[:, None], v * r2[:, None] ** 2, np.stack([2 * a * b, r2 + 2 * b * b], -1),
                   np.stack([r2 + 2 * a * a, 2 * a * b], -1), v * r2[:, None] ** 3,
                   w * r2[:, None], w * r2[:, None] ** 2, w * r2[:, None] ** 3], -1)
    return m, dm, dk


def project(name: str, params: np.ndarray, points: np.ndarray, eps: float = np.finfo(np.float64).eps):
    """Pixels (n, 2), valid (n,), d pixel / d point (n, 2, 3), d pixel / d params (n, 2, P) of
    camera-frame ``points`` (n, 3) with per-point ``params`` (n, P); Jacobians zero where invalid."""
    info = model_info(name)
    f, c, k = full_params(name, params)
    points = np.asarray(points, dtype=np.float64)
    valid = points[:, 2] > eps
    q = np.where(valid[:, None], points, [0.0, 0.0, 1.0])
    iz = 1 / q[:, 2]
    ab = q[:, :2] * iz[:, None]
    m, dm, dk = distort(k, ab)
    pixels = f * m + c
    jm = f[:, :, None] * dm * iz[:, None, None]
    d_point = np.concatenate([jm, -(jm @ ab[:, :, None])], 2)
    n, nf = len(points), info.num_focal
    d_params = np.zeros((n, 2, info.num_params))
    if nf == 1:
        d_params[:, :, 0] = m
    else:
        d_params[:, 0, 0], d_params[:, 1, 1] = m[:, 0], m[:, 1]
    d_params[:, 0, nf], d_params[:, 1, nf + 1] = 1, 1
    d_params[:, :, nf + 2:] = f[:, :, None] * dk[:, :, :info.num_extra]
    mask = valid[:, None, None]
    return pixels, valid, d_point * mask, d_params * mask


def skew(v: np.ndarray) -> np.ndarray:
    z = np.zeros(len(v))
    return np.stack([z, -v[:, 2], v[:, 1], v[:, 2], z, -v[:, 0], -v[:, 1], v[:, 0], z], -1).reshape(-1, 3, 3)


def residuals(name, params, rotations, translations, points, image_camera, obs_image, obs_point, obs_xy,
              jacobians=False, obs_face=None):
    """Keystone's reprojection residuals (projected - observed, zero where invalid) of
    cam_from_world poses (R, t), and with ``jacobians`` d residual / (w, t, params) (O, 2, 6 + P)
    for the left update exp(w) R, and d residual / point (O, 2, 3). ``obs_face``: the face of each
    observation of a panorama (:mod:`engine.sfm.cube`)."""
    r = rotations[obs_image]
    rotated = np.einsum("nij,nj->ni", r, points[obs_point])
    camera = rotated + translations[obs_image]
    turn = None if obs_face is None else ROTATIONS[np.asarray(obs_face)]
    if turn is not None:
        camera = np.einsum("nij,nj->ni", turn, camera)
    pixels, valid, d_point, d_params = project(name, params[image_camera[obs_image]], camera)
    if turn is not None:
        d_point = d_point @ turn
    res = np.where(valid[:, None], pixels - obs_xy, 0.0)
    if not jacobians:
        return res, valid
    j_camera = np.concatenate([d_point @ -skew(rotated), d_point, d_params], 2)
    return res, valid, j_camera, d_point @ r


def so3_exp(w: np.ndarray) -> np.ndarray:
    theta = np.linalg.norm(w, axis=-1)[:, None, None]
    k = skew(w)
    small = theta < 1e-8
    safe = np.where(small, 1.0, theta)
    a = np.where(small, 1 - theta ** 2 / 6, np.sin(safe) / safe)
    b = np.where(small, 0.5 - theta ** 2 / 24, (1 - np.cos(safe)) / safe ** 2)
    return np.eye(3) + a * k + b * k @ k


def undistort(name: str, params: np.ndarray, pixels: np.ndarray):
    """Normalized coordinates (n, 2) of ``pixels`` and whether the Newton iteration converged."""
    f, c, k = full_params(name, params)
    m0 = (np.asarray(pixels, dtype=np.float64) - c) / f
    x = m0.copy()
    done = np.zeros(len(x), dtype=bool)
    for _ in range(100):
        m, dm, _ = distort(k, x)
        step = np.linalg.solve(dm, (m - m0)[:, :, None])[:, :, 0]
        radius2 = np.maximum((x * x).sum(-1) * 0.01, 0.01)
        norm2 = (step * step).sum(-1)
        step *= np.where(norm2 > radius2, np.sqrt(radius2 / np.maximum(norm2, 1e-300)), 1.0)[:, None]
        step[done | ~np.isfinite(step).all(-1)] = 0
        x -= step
        done |= (step * step).sum(-1) < 1e-10
        if done.all():
            break
    return x, done


def inverse3(m: np.ndarray) -> np.ndarray:
    """Inverses of (n, 3, 3) matrices by the adjugate, as Keystone's."""
    a, b, c = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    d, e, f = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    g, h, i = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    co = np.stack((e * i - f * h, c * h - b * i, b * f - c * e, f * g - d * i, a * i - c * g, c * d - a * f,
                   d * h - e * g, b * g - a * h, a * e - b * d), -1).reshape(-1, 3, 3)
    det = a * co[:, 0, 0] + b * co[:, 1, 0] + c * co[:, 2, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        return co / det[:, None, None]


def lm_diagonal(diag: np.ndarray) -> np.ndarray:
    """Ceres' LM diagonal with Jacobi scaling, in unscaled parameters."""
    scale = 1 + np.sqrt(diag)
    return np.clip(diag / scale ** 2, 1e-6, 1e32) * scale ** 2


class Problem:
    """Keystone's bundle adjustment problem (keystone_sfm.gpu.bundle) in float64 numpy, with
    observations sorted by point."""

    def __init__(self, model, params, image_camera, obs_image, obs_point, obs_xy, free_params,
                 constant_pose, fixed_translation=(), constant_camera=None, obs_face=None):
        self.model, self.obs_face = model, obs_face
        self.image_camera = np.asarray(image_camera)
        self.obs_image, self.obs_point = np.asarray(obs_image), np.asarray(obs_point)
        self.obs_xy = np.asarray(obs_xy, dtype=np.float64)
        self.free = np.asarray(free_params, dtype=np.int64)
        num_images, num_cameras = len(self.image_camera), len(params)
        self.num_points = int(self.obs_point.max()) + 1 if len(self.obs_point) else 0
        used = np.zeros(num_images, bool)
        used[self.obs_image] = True
        pose_free = np.repeat((used & ~np.asarray(constant_pose, bool))[:, None], 6, 1)
        for image, dimension in fixed_translation:
            pose_free[image, 3 + dimension] = False
        cams = np.zeros(num_cameras, bool)
        cams[self.image_camera[self.obs_image]] = True
        if constant_camera is not None:
            cams &= ~np.asarray(constant_camera, bool)
        camera_free = np.repeat(cams[:, None], len(self.free), 1)
        flags = np.concatenate([pose_free.ravel(), camera_free.ravel()])
        index = np.cumsum(flags) - 1
        self.size = int(flags.sum())
        index[~flags] = self.size
        self.pose_index = index[:pose_free.size].reshape(-1, 6)
        self.camera_index = index[pose_free.size:].reshape(camera_free.shape)
        self.obs_index = np.concatenate([self.pose_index[self.obs_image],
                                         self.camera_index[self.image_camera[self.obs_image]]], 1)

    def plus(self, values, delta_y, delta_x):
        rotations, translations, params, points = values
        padded = np.append(delta_y, 0.0)
        pose = padded[self.pose_index]
        params = params.copy()
        params[:, self.free] += padded[self.camera_index]
        return so3_exp(pose[:, :3]) @ rotations, translations + pose[:, 3:], params, points + delta_x

    def evaluate(self, values, jacobians=False):
        rotations, translations, params, points = values
        out = residuals(self.model, params, rotations, translations, points, self.image_camera, self.obs_image,
                        self.obs_point, self.obs_xy, jacobians, self.obs_face)
        squared = (out[0] ** 2).sum(-1)
        cost = float((np.sqrt(1 + squared) - 1).sum())
        if not jacobians:
            return cost
        weight = (1 + squared) ** -0.25
        j_camera = np.concatenate([out[2][:, :, :6], out[2][:, :, 6 + self.free]], 2) * weight[:, None, None]
        return cost, out[0] * weight[:, None], j_camera, out[3] * weight[:, None, None]

    def normal_equations(self, res, j_camera, j_point):
        n = self.size + 1
        jt = j_camera.transpose(0, 2, 1)
        g_y = np.zeros(n)
        np.add.at(g_y, self.obs_index.ravel(), (jt @ res[:, :, None])[:, :, 0].ravel())
        g_x = np.zeros((self.num_points, 3))
        np.add.at(g_x, self.obs_point, (j_point.transpose(0, 2, 1) @ res[:, :, None])[:, :, 0])
        v = np.zeros((self.num_points, 3, 3))
        np.add.at(v, self.obs_point, j_point.transpose(0, 2, 1) @ j_point)
        u_blocks = jt @ j_camera
        diag_y = np.zeros(n)
        np.add.at(diag_y, self.obs_index.ravel(), np.diagonal(u_blocks, axis1=1, axis2=2).ravel())
        return dict(g_y=g_y[:-1], g_x=g_x, v=v, w=jt @ j_point, u_blocks=u_blocks, diag_y=diag_y[:-1],
                    diag_x=np.diagonal(v, axis1=1, axis2=2).copy())

    def schur(self, system, radius):
        """The damped reduced camera system (S, rhs, V^-1)."""
        n = self.size + 1
        damp_y = lm_diagonal(system["diag_y"]) / radius
        v = system["v"] + np.einsum("pi,ij->pij", lm_diagonal(system["diag_x"]) / radius, np.eye(3))
        observed = np.bincount(self.obs_point, minlength=self.num_points) > 0
        v[~observed] = np.eye(3)
        v_inv = inverse3(v)
        v_inv[~observed] = 0
        w = system["w"]
        wv = w @ v_inv[self.obs_point]
        s = np.zeros((n, n))
        rows = self.obs_index
        np.add.at(s, (rows[:, :, None], rows[:, None, :]), system["u_blocks"])
        ptr = np.searchsorted(self.obs_point, np.arange(self.num_points + 1))
        lengths = np.diff(ptr)
        for length in np.unique(lengths):
            starts = ptr[:-1][lengths == length]
            obs = starts[:, None] + np.arange(length)
            blocks = np.einsum("pakx,pbjx->pabkj", wv[obs], w[obs])
            ra, rb = rows[obs][:, :, None, :, None], rows[obs][:, None, :, None, :]
            np.add.at(s, (np.broadcast_to(ra, blocks.shape), np.broadcast_to(rb, blocks.shape)), -blocks)
        s = s[:-1, :-1] + np.diag(damp_y)
        g_x = system["g_x"]
        scatter = np.zeros(n)
        np.add.at(scatter, rows.ravel(), (wv @ g_x[self.obs_point][:, :, None])[:, :, 0].ravel())
        return s, -system["g_y"] + scatter[:-1], v_inv

    def pcg(self, system, radius, max_iterations=200, eta=0.1):
        """Keystone's _solve_iterative: conjugate gradients on the implicit Schur complement with
        the block-Jacobi preconditioner and Ceres' Q-ratio test. Returns (delta_y, iterations)."""
        n = self.size
        damp_y = lm_diagonal(system["diag_y"]) / radius
        v = system["v"] + np.einsum("pi,ij->pij", lm_diagonal(system["diag_x"]) / radius, np.eye(3))
        observed = np.bincount(self.obs_point, minlength=self.num_points) > 0
        v[~observed] = np.eye(3)
        v_inv = inverse3(v)
        v_inv[~observed] = 0
        w, u, rows = system["w"], system["u_blocks"], self.obs_index
        wv = w @ v_inv[self.obs_point]
        scatter = np.zeros(n + 1)
        np.add.at(scatter, rows.ravel(), (wv @ system["g_x"][self.obs_point][:, :, None])[:, :, 0].ravel())
        rhs = -system["g_y"] + scatter[:-1]

        def apply(x):
            local = np.append(x, 0.0)[rows]
            out = np.zeros(n + 1)
            np.add.at(out, rows.ravel(), (u @ local[:, :, None])[:, :, 0].ravel())
            wt = np.zeros((self.num_points, 3))
            np.add.at(wt, self.obs_point, (w.transpose(0, 2, 1) @ local[:, :, None])[:, :, 0])
            y = (v_inv @ wt[:, :, None])[:, :, 0]
            np.add.at(out, rows.ravel(), -(w @ y[self.obs_point][:, :, None])[:, :, 0].ravel())
            return out[:-1] + damp_y * x

        blocks = []
        image_rows = self.pose_index
        camera_rows = self.camera_index
        for owner, index, cols in ((self.obs_image, image_rows, slice(0, 6)),
                                   (self.image_camera[self.obs_image], camera_rows, slice(6, u.shape[1]))):
            for block in range(len(index)):
                block_rows = index[block]
                if not len(block_rows) or not (block_rows < n).any():
                    continue
                obs = np.flatnonzero(owner == block)
                full = u[obs][:, cols, cols].sum(0)
                for point in np.unique(self.obs_point[obs]):
                    agg = w[obs[self.obs_point[obs] == point]][:, cols].sum(0)
                    full -= agg @ v_inv[point] @ agg.T
                valid = block_rows < n
                full[np.diag_indices(len(block_rows))] += np.where(valid, damp_y[np.minimum(block_rows, n - 1)], 0)
                full = np.where(valid[:, None] & valid[None, :], full, np.eye(len(block_rows)))
                blocks.append((block_rows[valid], np.linalg.inv(full)[np.ix_(valid, valid)]))

        def precondition(r):
            out = np.zeros(n)
            for block_rows, inverse in blocks:
                out[block_rows] = inverse @ r[block_rows]
            return out

        x, r = np.zeros(n), rhs.copy()
        z = precondition(r)
        p, rz, q_previous = z.copy(), r @ z, 0.0
        iterations = 0
        for iterations in range(1, max_iterations + 1):
            ap = apply(p)
            alpha = rz / (p @ ap)
            x, r = x + alpha * p, r - alpha * ap
            q = float(-(x @ (rhs + r)))
            if q != 0 and iterations * (q - q_previous) / q < eta:
                break
            q_previous = q
            z = precondition(r)
            rz_new = r @ z
            p, rz = z + (rz_new / rz) * p, rz_new
        return x, iterations

    def back_substitute(self, system, v_inv, delta_y):
        padded = np.append(delta_y, 0.0)
        wt_dy = (system["w"].transpose(0, 2, 1) @ padded[self.obs_index][:, :, None])[:, :, 0]
        total = np.zeros_like(system["g_x"])
        np.add.at(total, self.obs_point, wt_dy)
        return (v_inv @ (-system["g_x"] - total)[:, :, None])[:, :, 0]


def bundle_adjust(model, params, image_camera, rotations, translations, points, obs_image, obs_point, obs_xy,
                  free_params, constant_pose, fixed_translation=(), constant_camera=None, max_iterations=100,
                  function_tolerance=1e-6, gradient_tolerance=1e-4, obs_face=None):
    """keystone_sfm.gpu.bundle.bundle_adjust with its dense direct solve. Returns the adjusted
    (rotations, translations, params, points) and a summary."""
    problem = Problem(model, params, image_camera, obs_image, obs_point, obs_xy, free_params, constant_pose,
                      fixed_translation, constant_camera, obs_face)
    values = (np.asarray(rotations, float), np.asarray(translations, float), np.asarray(params, float),
              np.asarray(points, float))
    cost, res, j_camera, j_point = problem.evaluate(values, True)
    initial = cost
    system = problem.normal_equations(res, j_camera, j_point)
    radius, decrease = 1e4, 2.0
    invalid = iteration = 0
    history = []

    def converged(system):
        return max(np.abs(system["g_y"]).max() if problem.size else 0.0, np.abs(system["g_x"]).max()) \
            <= gradient_tolerance

    if converged(system):
        return values, dict(iterations=0, initial_cost=initial, final_cost=initial)
    while iteration < max_iterations:
        iteration += 1
        with np.errstate(invalid="ignore", over="ignore"):
            s, rhs, v_inv = problem.schur(system, radius)
        delta_y = None
        if np.isfinite(v_inv).all():
            try:
                factor = np.linalg.cholesky(s)
                delta_y = np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))
            except np.linalg.LinAlgError:
                pass
        if delta_y is None or not np.isfinite(delta_y).all():
            invalid += 1
            radius /= decrease
            decrease *= 2
            if invalid >= 10 or radius < 1e-32:
                break
            continue
        invalid = 0
        delta_x = problem.back_substitute(system, v_inv, delta_y)
        padded = np.append(delta_y, 0.0)
        j_delta = (j_camera @ padded[problem.obs_index][:, :, None])[:, :, 0] \
            + (j_point @ delta_x[problem.obs_point][:, :, None])[:, :, 0]
        model_change = -float((res * j_delta).sum() + 0.5 * (j_delta * j_delta).sum())
        candidate = problem.plus(values, delta_y, delta_x)
        evaluated = problem.evaluate(candidate, True)
        new_cost = evaluated[0]
        if not np.isfinite(new_cost):
            radius /= decrease
            decrease *= 2
            continue
        if abs(cost - new_cost) <= function_tolerance * cost:
            break
        quality = (cost - new_cost) / model_change if model_change > 0 else -1.0
        history.append((cost, new_cost, model_change, radius))
        if quality > 1e-3:
            values = candidate
            radius = min(radius / max(1 / 3, 1 - (2 * quality - 1) ** 3), 1e16)
            decrease = 2.0
            cost, res, j_camera, j_point = evaluated
            system = problem.normal_equations(res, j_camera, j_point)
            if converged(system):
                break
        else:
            radius /= decrease
            decrease *= 2
            if radius < 1e-32:
                break
    return values, dict(iterations=iteration, initial_cost=initial, final_cost=cost, history=history)


def bogus_cameras(name: str, params: np.ndarray, widths: np.ndarray, heights: np.ndarray,
                  min_focal_ratio: float = 0.1, max_focal_ratio: float = 10.0, max_extra: float = 1.0) -> np.ndarray:
    """COLMAP's Camera::HasBogusParams per camera with the triangulator's limits, as Keystone."""
    info = model_info(name)
    params = np.asarray(params, dtype=np.float64).reshape(-1, info.num_params)
    widths, heights = np.asarray(widths), np.asarray(heights)
    size = np.maximum(widths, heights).astype(np.float64)
    bogus = np.zeros(len(params), bool)
    for index in range(info.num_focal):
        ratio = params[:, index] / size
        bogus |= (ratio < min_focal_ratio) | (ratio > max_focal_ratio)
    cx, cy = params[:, info.num_focal], params[:, info.num_focal + 1]
    bogus |= (cx < 0) | (cx > widths) | (cy < 0) | (cy > heights)
    bogus |= (np.abs(params[:, info.num_focal + 2:]) > max_extra).any(1)
    return bogus


# --- triangulation and tracks (keystone_sfm.gpu.triangulation, tracks) --------------------------

EPS64 = float(np.finfo(np.float64).eps)
MAX_EXHAUSTIVE, SAMPLED_PAIRS, LOCAL_ITERATIONS = 15, 256, 10


def _pcg(v: int) -> int:
    state = (v * 747796405 + 2891336453) & 0xFFFFFFFF
    word = (((state >> ((state >> 28) + 4)) ^ state) * 277803737) & 0xFFFFFFFF
    return (word >> 22) ^ word


def uniform(seed: int, stream: int, set_index: int, counter: int) -> float:
    """The GPU's random numbers in [0, 1) (``uniform01`` of ``shaders/sfm/triangulate.slang``)."""
    return _pcg(_pcg(_pcg((seed + stream) & 0xFFFFFFFF) ^ set_index) ^ counter) / 4294967296.0


def hypothesis_pairs(n: int, seed: int, stream: int, set_index: int) -> np.ndarray:
    """Member pairs of a set of n: all (by j, then i) up to 15 members, else 256 random pairs."""
    if n <= MAX_EXHAUSTIVE:
        return np.array([(i, j) for j in range(n) for i in range(j)], np.int64).reshape(-1, 2)
    out = []
    for h in range(SAMPLED_PAIRS):
        first = int(uniform(seed, stream, set_index, 2 * h) * n)
        second = int(uniform(seed, stream, set_index, 2 * h + 1) * (n - 1))
        out.append((first, second + (second >= first)))
    return np.array(out, np.int64)


def smallest_eigenvector(matrix: np.ndarray):
    if not np.isfinite(matrix).all():
        return np.zeros(3), False
    v = np.linalg.eigh(matrix)[1][:, 0]
    return (v[:3] / v[3], True) if v[3] != 0 else (np.zeros(3), False)


def triangulate_two(p1, p2, ray1, ray2):
    """COLMAP's TriangulatePoint (DLT on normalized points); projections (3, 4), unit rays."""
    x1, x2 = ray1[:2] / ray1[2], ray2[:2] / ray2[2]
    rows = np.stack([x1[0] * p1[2] - p1[0], x1[1] * p1[2] - p1[1], x2[0] * p2[2] - p2[0], x2[1] * p2[2] - p2[1]])
    return smallest_eigenvector(rows.T @ rows)


def positive_depth(projections, point):
    return projections[..., 2, :3] @ point + projections[..., 2, 3] >= EPS64


def triangulation_angle(c1, c2, point):
    a, b = point - c1, point - c2
    angle = np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(-1))
    return np.minimum(angle, np.pi - angle)


def angular_errors(projections, rays, point):
    """COLMAP's CalculateAngularReprojectionError of one point in several views."""
    x = projections[:, :, :3] @ point + projections[:, :, 3]
    cosine = (rays * x).sum(-1) / np.linalg.norm(x, axis=-1)
    return np.arccos(np.clip(cosine, -1.0, 1.0))


def _support(projections, rays, point, max_sq):
    errors = angular_errors(projections, rays, point) ** 2
    inliers = errors <= max_sq
    return inliers, int(inliers.sum()), float(np.cumsum(np.where(inliers, errors, 0.0))[-1])


def estimate_set(projections, rays, centres, max_error, min_angle, seed=0, stream=0, set_index=0):
    """Keystone's LO-RANSAC of one set (members (n, 3, 4), (n, 3), (n, 3)): point, success,
    inliers. Support compared as (inliers, then smaller error sum, then first hypothesis)."""
    n = len(rays)
    none = (np.zeros(3), False, np.zeros(n, bool))
    if n < 2:
        return none
    max_sq = max_error * max_error
    best = None
    for i, j in hypothesis_pairs(n, seed, stream, set_index):
        point, ok = triangulate_two(projections[i], projections[j], rays[i], rays[j])
        if not ok or not positive_depth(projections[i], point) or not positive_depth(projections[j], point) \
                or not triangulation_angle(centres[i], centres[j], point) >= min_angle:
            continue
        _, count, error = _support(projections, rays, point, max_sq)
        if best is None or count > best[1] or (count == best[1] and error < best[2]):
            best = (point, count, error)
    if best is None:
        return none
    point, count, error = best
    inliers = _support(projections, rays, point, max_sq)[0]
    active = count > 2
    for _ in range(LOCAL_ITERATIONS):
        if not active:
            break
        p, r = projections[inliers], rays[inliers]
        terms = p - r[:, :, None] * (r[:, :, None] * p).sum(1, keepdims=True)
        local, ok = smallest_eigenvector(np.einsum("nki,nkj->ij", terms, terms))
        ok = ok and bool(positive_depth(p, local).all())
        use = np.flatnonzero(inliers)
        a, b = np.triu_indices(len(use), 1)
        ok = ok and bool((triangulation_angle(centres[use[a]], centres[use[b]], local) >= min_angle).any())
        local_inliers, local_count, local_error = _support(projections, rays, local, max_sq)
        better = ok and (local_count > count or (local_count == count and local_error < error))
        if better:
            point, inliers, count, error = local, local_inliers, local_count, local_error
        active = better and count >= 2
    success = count >= 2
    return point, success, inliers & success


def _first_per_key(keys, values):
    """Index of the smallest value per distinct key (ties by position)."""
    order = np.argsort(values, kind="stable")
    order2 = np.argsort(keys[order], kind="stable")
    sorted_keys = keys[order][order2]
    first = np.ones(len(sorted_keys), bool)
    first[1:] = sorted_keys[1:] != sorted_keys[:-1]
    return order[order2[first]]


class TrackState:
    """Keystone's SceneState and track functions (keystone_sfm.gpu.state, tracks) in float64
    numpy: keypoints of all images, the correspondence graph, point_of and the points."""

    RE_MAX_ANGLE_ERROR = np.radians(5.0)
    RE_MIN_RATIO = np.float32(0.2)

    def __init__(self, name, params, image_camera, rotations, translations, keypoints, matches, match_pair,
                 pair_images, sizes, max_angle_error=np.radians(2.0), min_triangulation_angle=np.radians(1.5),
                 max_reprojection_error=4.0, seed=0):
        self.name, self.seed, self.stream = name, seed, 0
        self.params = np.asarray(params, np.float64)
        self.image_camera = np.asarray(image_camera, np.int64)
        self.rotations = np.asarray(rotations, np.float64)
        self.translations = np.asarray(translations, np.float64)
        self.max_angle_error, self.min_triangulation_angle = max_angle_error, min_triangulation_angle
        self.max_reprojection_error = max_reprojection_error
        counts = [len(k) for k in keypoints]
        self.num_images = len(counts)
        self.image_of = np.repeat(np.arange(self.num_images), counts)
        self.xy = np.concatenate([np.asarray(k, np.float64).reshape(-1, 2) for k in keypoints])
        self.num_keypoints = len(self.xy)
        sizes = np.asarray(sizes).reshape(-1, 2)
        self.widths = np.zeros(len(self.params), np.int64)
        self.heights = np.zeros(len(self.params), np.int64)
        self.widths[self.image_camera], self.heights[self.image_camera] = sizes[:, 1], sizes[:, 0]
        self.matches = np.asarray(matches, np.int64).reshape(-1, 2)
        self.match_pair = np.asarray(match_pair, np.int64)
        self.pair_images = np.asarray(pair_images, np.int64).reshape(-1, 2)
        source = np.concatenate([self.matches[:, 0], self.matches[:, 1]])
        target = np.concatenate([self.matches[:, 1], self.matches[:, 0]])
        order = np.argsort(source, kind="stable")
        self.corr_source, self.corr_target = source[order], target[order]
        self.corr_ptr = np.searchsorted(self.corr_source, np.arange(self.num_keypoints + 1))
        self.point_of = np.full(self.num_keypoints, -1, np.int64)
        self.xyz = np.zeros((0, 3))
        self.alive = np.zeros(0, bool)

    # Cameras ---------------------------------------------------------------------------------

    def usable_images(self):
        registered = np.isfinite(self.rotations).all((1, 2)) & np.isfinite(self.translations).all(1)
        return registered & ~bogus_cameras(self.name, self.params, self.widths, self.heights)[self.image_camera]

    def projections(self, images):
        return np.concatenate([self.rotations[images], self.translations[images][:, :, None]], 2)

    def centres(self, images):
        return -np.einsum("nji,nj->ni", self.rotations[images], self.translations[images])

    def rays(self):
        normalized, done = undistort(self.name, self.params[self.image_camera[self.image_of]], self.xy)
        valid = done & np.isfinite(normalized).all(1)
        rays = np.concatenate([normalized, np.ones((len(normalized), 1))], 1)
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        rays[~valid] = [0.0, 0.0, 1.0]
        return rays, valid

    def squared_errors(self, keypoints, points_xyz):
        images = self.image_of[keypoints]
        camera = np.einsum("nij,nj->ni", self.rotations[images], points_xyz) + self.translations[images]
        pixels, valid = project(self.name, self.params[self.image_camera[images]], camera)[:2]
        errors = ((pixels - self.xy[keypoints]) ** 2).sum(-1)
        return np.where(valid, errors, np.inf)

    def angular_errors(self, keypoints, points_xyz, rays):
        r, valid = rays
        images = self.image_of[keypoints]
        camera = np.einsum("nij,nj->ni", self.rotations[images], points_xyz) + self.translations[images]
        cosine = (r[keypoints] * camera).sum(-1) / np.linalg.norm(camera, axis=-1)
        return np.where(valid[keypoints], np.arccos(np.clip(cosine, -1.0, 1.0)), np.pi)

    # Points ----------------------------------------------------------------------------------

    @property
    def num_points(self):
        return int(self.alive.sum())

    def add_points(self, xyz):
        ids = np.arange(len(self.xyz), len(self.xyz) + len(xyz))
        self.xyz = np.concatenate([self.xyz, np.asarray(xyz).reshape(-1, 3)])
        self.alive = np.concatenate([self.alive, np.ones(len(xyz), bool)])
        return ids

    def observations(self):
        keypoints = np.flatnonzero(self.point_of >= 0)
        points = self.point_of[keypoints]
        order = np.argsort(points, kind="stable")
        keypoints, points = keypoints[order], points[order]
        return keypoints, points, np.searchsorted(points, np.arange(len(self.xyz) + 1))

    def kill_points(self, mask):
        self.alive &= ~mask
        observed = self.point_of >= 0
        drop = np.zeros(len(self.point_of), bool)
        drop[observed] = mask[self.point_of[observed]]
        self.point_of[drop] = -1

    def remove_dead(self):
        lengths = np.bincount(self.point_of[self.point_of >= 0], minlength=len(self.xyz))
        self.kill_points(self.alive & (lengths < 2))

    def compact(self):
        new_id = np.cumsum(self.alive) - 1
        observed = self.point_of >= 0
        self.point_of[observed] = new_id[self.point_of[observed]]
        self.xyz, self.alive = self.xyz[self.alive], self.alive[self.alive]

    # Triangulation ---------------------------------------------------------------------------

    def _triangulate_sets(self, keypoints, set_of, rays):
        """keypoints sorted by set (set_of 0..S-1); outliers of successful sets with at least
        three left go again under the same set index."""
        total = 0
        images = self.image_of[keypoints]
        projections, centres = self.projections(images), self.centres(images)
        ray = rays[0][keypoints]
        set_index = set_of.copy()
        while len(keypoints):
            bounds = np.flatnonzero(np.diff(set_index, prepend=-1, append=-2) != 0)
            new, inliers = [], np.zeros(len(keypoints), bool)
            again = np.zeros(len(keypoints), bool)
            for start, end in zip(bounds[:-1], bounds[1:]):
                part = slice(start, end)
                point, success, inl = estimate_set(projections[part], ray[part], centres[part], self.max_angle_error,
                                                   self.min_triangulation_angle, self.seed, self.stream,
                                                   int(set_index[start]))
                if success:
                    new.append((point, start, end, inl))
                    inliers[part] = inl
                    again[part] = (~inl).sum() >= 3
            for point, start, end, inl in new:
                pid = self.add_points(point[None])[0]
                self.point_of[keypoints[start:end][inl]] = pid
                total += int(inl.sum())
            self.stream += 1
            keep = again & ~inliers
            keypoints, set_index, projections, centres, ray = (a[keep] for a in (keypoints, set_index, projections,
                                                                                    centres, ray))
        return total

    def create_points(self, set_ids, members):
        order = np.argsort(set_ids, kind="stable")
        set_of = np.unique(np.asarray(set_ids)[order], return_inverse=True)[1].reshape(-1)
        return self._triangulate_sets(np.asarray(members)[order], set_of, self.rays()) if len(order) else 0

    def _assign_best(self, keypoints, points, errors, max_error):
        ok = errors <= max_error
        if not ok.any():
            return 0
        keypoints, points, errors = keypoints[ok], points[ok], errors[ok]
        best = _first_per_key(keypoints, errors)
        self.point_of[keypoints[best]] = points[best]
        return len(best)

    def triangulate_images(self, images):
        usable = self.usable_images()
        rays = self.rays()
        references = (np.asarray(images, bool) & usable)[self.image_of]
        keep = references[self.corr_source] & usable[self.image_of[self.corr_target]]
        source, target = self.corr_source[keep], self.corr_target[keep]
        pending = np.zeros(self.num_keypoints, bool)
        pending[source] = True
        total = 0
        K = self.num_keypoints
        for _ in range(10000):
            on = pending[source]
            source, target = source[on], target[on]
            if not len(source):
                break
            point_of = self.point_of
            edge = point_of[target] < 0
            own = np.flatnonzero(pending & (point_of < 0))
            set_ids = np.concatenate([source[edge], own])
            members = np.concatenate([target[edge], own])
            sizes = np.bincount(set_ids, minlength=K)
            pending &= (point_of < 0) | (sizes >= 2)
            if not pending.any():
                break
            valid = pending[set_ids]
            set_ids, members = set_ids[valid], members[valid]
            owner = np.full(K, K)
            np.minimum.at(owner, members, set_ids)
            lost = np.zeros(K, bool)
            lost[set_ids[owner[members] != set_ids]] = True
            winners = pending & ~lost
            pending &= ~winners
            won = winners[source]
            target_point = point_of[target]
            cont = won & (point_of[source] < 0) & (target_point >= 0)
            if cont.any():
                k, p = source[cont], target_point[cont]
                total += self._assign_best(k, p, self.angular_errors(k, self.xyz[p], rays), self.max_angle_error)
            point_of = self.point_of
            edge = won & (point_of[target] < 0)
            own = np.flatnonzero(winners & (point_of < 0))
            set_ids = np.concatenate([source[edge], own])
            members = np.concatenate([target[edge], own])
            sizes = np.bincount(set_ids, minlength=K)
            ok = sizes[set_ids] >= 2
            set_ids, members = set_ids[ok], members[ok]
            if len(members):
                order = np.argsort(set_ids, kind="stable")
                set_of = np.unique(set_ids[order], return_inverse=True)[1].reshape(-1)
                total += self._triangulate_sets(members[order], set_of, rays)
        return total

    def retriangulate(self):
        usable = self.usable_images()
        rays = self.rays()
        first, second = self.matches[:, 0], self.matches[:, 1]
        same = (self.point_of[first] >= 0) & (self.point_of[first] == self.point_of[second])
        pairs = len(self.pair_images)
        triangulated = np.bincount(self.match_pair[same], minlength=pairs)
        total_matches = np.bincount(self.match_pair, minlength=pairs)
        low = (triangulated.astype(np.float32) < self.RE_MIN_RATIO * total_matches.astype(np.float32)) \
            & usable[self.pair_images[:, 0]] & usable[self.pair_images[:, 1]]
        selected = np.flatnonzero(low[self.match_pair])
        first, second = first[selected], second[selected]
        pending = np.ones(len(selected), bool)
        total = 0
        for _ in range(10000):
            if not pending.any():
                break
            pa, pb = self.point_of[first], self.point_of[second]
            pending &= ~((pa >= 0) & (pb >= 0))
            one = pending & ((pa >= 0) ^ (pb >= 0))
            if one.any():
                k = np.where(pa[one] >= 0, second[one], first[one])
                p = np.where(pa[one] >= 0, pa[one], pb[one])
                total += self._assign_best(k, p, self.angular_errors(k, self.xyz[p], rays), self.RE_MAX_ANGLE_ERROR)
                pending &= ~one
            none = np.flatnonzero(pending & (pa < 0) & (pb < 0))
            if not len(none):
                continue
            owner = np.full(self.num_keypoints, len(selected))
            np.minimum.at(owner, np.concatenate([first[none], second[none]]), np.concatenate([none, none]))
            win = none[(owner[first[none]] == none) & (owner[second[none]] == none)]
            pending[win] = False
            keypoints = np.stack([first[win], second[win]], 1).reshape(-1)
            total += self._triangulate_sets(keypoints, np.repeat(np.arange(len(win)), 2), rays)
        return total

    # Tracks ----------------------------------------------------------------------------------

    def _neighbors(self, sources, keep):
        lengths = self.corr_ptr[sources + 1] - self.corr_ptr[sources]
        position = np.repeat(np.arange(len(sources)), lengths)
        offsets = np.arange(len(position)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        target = self.corr_target[self.corr_ptr[sources][position] + offsets]
        mask = keep(position, target)
        return position[mask], target[mask]

    def complete_tracks(self):
        usable = self.usable_images()
        keypoints, points, _ = self.observations()
        max_sq = self.max_reprojection_error ** 2
        total = 0
        for _ in range(5):
            if not len(keypoints):
                break
            point_of = self.point_of
            position, target = self._neighbors(keypoints, lambda pos, t: usable[self.image_of[t]] & (point_of[t] < 0))
            if not len(target):
                break
            key = np.unique(target * (len(self.xyz) + 1) + points[position])
            target, candidate = key // (len(self.xyz) + 1), key % (len(self.xyz) + 1)
            errors = self.squared_errors(target, self.xyz[candidate])
            ok = errors <= max_sq
            if not ok.any():
                break
            target, candidate, errors = target[ok], candidate[ok], errors[ok]
            best = _first_per_key(target, errors)
            keypoints, points = target[best], candidate[best]
            self.point_of[keypoints] = points
            total += len(best)
        return total

    def merge_tracks(self):
        max_sq = self.max_reprojection_error ** 2
        tried = np.zeros(0, np.int64)
        chain = np.zeros(len(self.xyz), np.int64)
        active = None
        for _ in range(10000):
            observed, observed_points, ptr = self.observations()
            keypoints, points = observed, observed_points
            if active is not None:
                mask = np.zeros(len(self.xyz), bool)
                mask[active] = True
                keep = mask[points]
                keypoints, points = keypoints[keep], points[keep]
            point_of = self.point_of
            position, target = self._neighbors(
                keypoints, lambda pos, t: (point_of[t] >= 0) & (point_of[t] != points[pos]))
            if not len(target):
                break
            a, b = points[position], point_of[target]
            key = np.unique(np.minimum(a, b) * 2 ** 32 + np.maximum(a, b))
            key = key[~np.isin(key, tried)]
            if not len(key):
                break
            a, b = key // 2 ** 32, key % 2 ** 32
            lengths = np.diff(ptr)
            la, lb = lengths[a].astype(np.float64), lengths[b].astype(np.float64)
            merged = (la[:, None] * self.xyz[a] + lb[:, None] * self.xyz[b]) / (la + lb)[:, None]
            bad = np.zeros(len(key), bool)
            for ends in (a, b):
                for row, end in enumerate(ends):
                    obs = observed[ptr[end]:ptr[end + 1]]
                    bad[row] |= bool((self.squared_errors(obs, np.repeat(merged[row][None], len(obs), 0))
                                      > max_sq).any())
            accepted = np.flatnonzero(~bad)
            first_of = np.full(len(self.xyz), len(key))
            np.minimum.at(first_of, np.concatenate([a[accepted], b[accepted]]), np.concatenate([accepted, accepted]))
            mine = (first_of[a[accepted]] == accepted) & (first_of[b[accepted]] == accepted)
            chosen, waiting = accepted[mine], accepted[~mine]
            done = np.ones(len(key), bool)
            done[waiting] = False
            tried = np.concatenate([tried, key[done]])
            if not len(chosen):
                break
            ids = self.add_points(merged[chosen])
            new_of = np.full(len(self.xyz), -1)
            new_of[a[chosen]] = ids
            new_of[b[chosen]] = ids
            observed_mask = self.point_of >= 0
            target_id = np.full(len(self.point_of), -1)
            target_id[observed_mask] = new_of[self.point_of[observed_mask]]
            moved = target_id >= 0
            self.point_of[moved] = target_id[moved]
            self.alive[a[chosen]] = False
            self.alive[b[chosen]] = False
            chain = np.concatenate([chain, lengths[a[chosen]] + lengths[b[chosen]]])
            chain[a[chosen]] = 0
            chain[b[chosen]] = 0
            active = np.concatenate([ids, a[waiting], b[waiting]])
        return int(chain[self.alive[:len(chain)]].sum()) if len(chain) else 0

    def max_track_angle(self):
        keypoints, points, ptr = self.observations()
        centres = self.centres(self.image_of[keypoints])
        angle = np.zeros(len(self.xyz))
        for p in range(len(self.xyz)):
            c = centres[ptr[p]:ptr[p + 1]]
            if len(c) < 2:
                continue
            d = self.xyz[p] - c
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)
            pair = np.arccos(np.clip(d @ d.T, -1.0, 1.0))
            angle[p] = np.minimum(pair, np.pi - pair).max()
        return angle

    def filter_points(self, max_error=None, min_angle=None):
        max_error = self.max_reprojection_error if max_error is None else max_error
        min_angle = self.min_triangulation_angle if min_angle is None else min_angle
        keypoints, points, ptr = self.observations()
        lengths = np.diff(ptr)
        bad = self.squared_errors(keypoints, self.xyz[points]) > max_error * max_error
        num_bad = np.bincount(points[bad], minlength=len(self.xyz))
        kill = self.alive & ((lengths < 2) | (num_bad >= lengths - 1))
        total = int(lengths[kill].sum())
        remove = bad & ~kill[points]
        total += int(remove.sum())
        self.point_of[keypoints[remove]] = -1
        self.kill_points(kill)
        lengths = np.diff(self.observations()[2])
        kill = self.alive & (self.max_track_angle() < min_angle)
        total += int(lengths[kill].sum())
        self.kill_points(kill)
        return total

    def filter_negative_depth(self):
        keypoints, points, ptr = self.observations()
        if not len(keypoints):
            return 0
        lengths = np.diff(ptr)
        images = self.image_of[keypoints]
        depth = (self.rotations[images, 2] * self.xyz[points]).sum(-1) + self.translations[images, 2]
        bad = depth < EPS64
        num_bad = np.bincount(points[bad], minlength=len(self.xyz))
        kill = self.alive & (num_bad > 0) & (lengths - num_bad <= 1)
        self.point_of[keypoints[bad & ~kill[points]]] = -1
        self.kill_points(kill)
        return int(bad.sum())

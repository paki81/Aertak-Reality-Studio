"""Bundle adjustment as Keystone runs it (keystone_sfm.gpu.bundle), on the GPU in Slang.

Same problem and Levenberg-Marquardt loop: soft-L1 loss, poses as a left update exp(w) R of
the rotation and the world translation of cam_from_world, refined intrinsics per camera, points
eliminated by the Schur complement, Ceres' trust region and tolerances. Residuals and Jacobians
are float32; the normal equations, the reduced camera system (summed exactly in 64-bit fixed
point, one workgroup per image pair) and its dense Cholesky solve are float64, as Keystone's
direct solve, up to ``Options.direct_max`` camera parameters. Above it, or with
``solver="iterative"``, conjugate gradients on the implicit Schur complement with the
block-Jacobi preconditioner, as Keystone (Ceres' ITERATIVE_SCHUR with SCHUR_JACOBI): no matrix
of the reduced system is formed, so its size is not limited. Per iteration the host reads back a few scalars and the camera step and
updates poses and intrinsics in float64; the points stay on the GPU."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import slangpy as spy

from engine.backend.compute.device import create_slang_session
from engine.sfm.precision import real64_defines
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.sfm.reference import so3_exp
from engine.sfm.state import GROUP, SceneState

_SHADER = "sfm/bundle.slang"
PCG_GROUP = 1024
MAX_DENSE = 16000  # The dense system's buffers stay below 2 GiB (D3D12's largest).
SHARED_SOLVE = 4096
MAX_GROUPS = 65535
CG_CHUNK = 8
MAX_BLOCK = 12
BLOCK = 32
SOLVE_GROUP = 1024
PART_GROUP = 64
PART = 4 * PART_GROUP
SLOT_GROUP = 256
SUM, MAX_ABS = 0, 1
COST, G_Y_MAX, G_X_MAX, CHANGE = range(4)


class BundleKernels(ComputePass):
    KERNELS = {name: (_SHADER, name) for name in (
        "linearize", "pointBlocks", "partReduce", "partFinish", "rowScale", "pointSolve", "clearDense",
        "assembleSlots", "convertDense", "pointBack", "applyPoints", "reduceTo", "reduceReal",
        "cholDiagonal", "cholPanel", "cholUpdate", "cholSolve", "cholSolveGlobal", "schurPoint", "blockPart",
        "blockInvert", "pcgStart", "pcgStep")}


@dataclass
class Options:
    max_iterations: int = 100
    function_tolerance: float = 1e-6
    gradient_tolerance: float = 1e-4
    solver: str = "direct"
    cg_max_iterations: int = 200
    eta: float = 0.1
    direct_max: int = MAX_DENSE


class _Linearization:
    """Weighted residuals, Jacobians and the normal-equation pieces at one set of values."""

    def __init__(self, state: SceneState, tag: str, num_obs: int, width: int, num_points: int, size: int,
                 real: str) -> None:
        for name, dtype, count in (("res", "float2", num_obs), ("jc", "float", num_obs * 2 * width),
                                   ("jp", "float", num_obs * 6), ("cost", "float", num_obs),
                                   ("diag_y", "float", size), ("v", real, num_points * 6),
                                   ("g_x", real, num_points * 3), ("g_y", real, size)):
            buffer = state.scratch_buffer(f"{tag}_{name}", dtype)
            buffer.ensure(count)
            setattr(self, name, buffer)


def _pairs(point_ptr: np.ndarray) -> np.ndarray:
    """All pairs (a, b), a < b, of observations of one point."""
    lengths = np.diff(point_ptr)
    out = []
    for length in np.unique(lengths[lengths > 1]):
        starts = point_ptr[:-1][lengths == length]
        a, b = np.triu_indices(int(length), 1)
        out.append(np.stack([(starts[:, None] + a).ravel(), (starts[:, None] + b).ravel()], 1))
    return np.concatenate(out).astype(np.uint32) if out else np.zeros((0, 2), np.uint32)


class BundleAdjustment:
    """One bundle adjustment of ``state``, whose observations are sorted by point."""

    def __init__(self, state: SceneState, free_params, constant_pose, fixed_translation=(),
                 constant_camera=None, options: Options | None = None) -> None:
        self.state = state
        self.options = options or Options()
        device = self.device = state.device
        self.double = device.has_feature(spy.Feature.double)
        library = state.kernels_library if self.double else KernelLibrary(
            device, create_slang_session(device, real64_defines(device)))
        self.k = BundleKernels(state.commands, library)._k
        self.commands = state.commands
        obs_image, obs_point = state.obs_image, state.obs_point
        if len(obs_point) and (np.diff(obs_point) < 0).any():
            raise ValueError("observations must be sorted by point")
        self.free = np.asarray(free_params, dtype=np.int64)
        self.free_count = len(self.free)
        self.width = 6 + self.free_count
        num_images, num_cameras = len(state.rotations), len(state.params)
        self.num_images, self.num_cameras = num_images, num_cameras
        self.num_obs, self.num_points = len(obs_image), state.num_points

        used = np.zeros(num_images, bool)
        used[obs_image] = True
        pose_free = np.repeat((used & ~np.asarray(constant_pose, bool))[:, None], 6, 1)
        for image, dimension in fixed_translation:
            pose_free[image, 3 + dimension] = False
        cams = np.zeros(num_cameras, bool)
        cams[state.image_camera[obs_image]] = True
        if constant_camera is not None:
            cams &= ~np.asarray(constant_camera, bool)
        camera_free = np.repeat(cams[:, None], self.free_count, 1)
        flags = np.concatenate([pose_free.ravel(), camera_free.ravel()])
        index = np.cumsum(flags) - 1
        self.size = int(flags.sum())
        index[~flags] = -1
        self.pose_index = index[:pose_free.size].reshape(-1, 6)
        self.camera_index = index[pose_free.size:].reshape(camera_free.shape)
        self.cg_iterations = self.last_cg = 0
        self.implicit = self.options.solver == "iterative" or self.size > min(self.options.direct_max, MAX_DENSE)

        self.b = state.scratch
        self.point_ptr = np.searchsorted(obs_point, np.arange(self.num_points + 1)).astype(np.uint32)
        self.num_blocks = num_images + num_cameras
        upload = self._upload_array
        upload("point_ptr", "uint", self.point_ptr)
        upload("pose_rows", "int", self.pose_index.ravel().astype(np.int32))
        upload("camera_rows", "int", (self.camera_index.ravel() if self.free_count else np.full(1, -1)).astype(np.int32))
        upload("free_params", "uint", self.free.astype(np.uint32) if self.free_count else np.zeros(1, np.uint32))
        self._parts(upload)
        n, p = max(self.size, 1), max(self.num_points, 1)
        real = "double"  # 8 bytes per element on both paths: fp64 bits or df64 hi/lo pairs
        if self.implicit:
            self._block_parts(upload)
            dense = (("f", real, 2 * max(self.num_obs, 1)), ("ap", real, n), ("cg", real, 2),
                     ("bpartial", real, max(self.num_bparts, 1) * MAX_BLOCK ** 2), ("dense", "uint", 1), ("s", real, 1))
        else:
            self._slots(upload)
            dense = (("f", real, 1), ("dense", "uint", 2 * n * n), ("s", real, n * n))
        self.sets = [_Linearization(state, f"sfm_lin{i}", self.num_obs, self.width, p, n, real) for i in range(2)]
        for name, dtype, count in (("v_inv", real, 9 * p), ("y", real, 3 * p), ("damp", "float", n),
                                   ("scale", "float", n), *dense, ("rhs", real, n), ("blocks", real, self.num_blocks * MAX_BLOCK ** 2),
                                   ("x", real, n), ("inv_diag", real, n), ("r", real, n), ("z", real, n),
                                   ("p", real, n), ("dy", real, n), ("partial", real, 2 * self.width * max(self.num_parts, 1)),
                                   ("dx", "float", 3 * p), ("change", real, p), ("flags", "uint", 4),
                                   ("scalars", "float", 8), ("candidate", "float", 6 * p)):
            state.scratch_buffer(name, dtype).ensure(count)
        self.pivot = -state.origin.astype(np.float32)

    def _upload_array(self, name: str, dtype: str, data: np.ndarray) -> None:
        self.state.scratch_buffer(name, dtype).write(np.ascontiguousarray(data))

    def _parts(self, upload) -> None:
        """Parts of at most PART observations of one image, and each reduced row's parts."""
        state = self.state
        obs_image = state.obs_image
        by_image = np.argsort(obs_image, kind="stable")
        counts = np.bincount(obs_image, minlength=self.num_images)
        chunks = -(-counts // PART)
        part_image = np.repeat(np.arange(self.num_images), chunks)
        within = np.arange(len(part_image)) - np.repeat(np.cumsum(chunks) - chunks, chunks)
        image_start = np.cumsum(counts) - counts
        part_ptr = np.append(image_start[part_image] + within * PART, len(obs_image))
        self.num_parts = len(part_image)
        rows, columns, lists = [], [], []
        parts_of_image = np.split(np.arange(self.num_parts), np.cumsum(chunks)[:-1])
        camera_of_part = state.image_camera[part_image]
        for image in range(self.num_images):
            for k in range(6):
                if self.pose_index[image, k] >= 0:
                    rows.append(self.pose_index[image, k]), columns.append(k), lists.append(parts_of_image[image])
        for camera in range(self.num_cameras):
            parts = np.flatnonzero(camera_of_part == camera)
            for k in range(self.free_count):
                if self.camera_index[camera, k] >= 0:
                    rows.append(self.camera_index[camera, k]), columns.append(6 + k), lists.append(parts)
        order = np.argsort(rows)
        lists = [lists[i] for i in order]
        row_ptr = np.concatenate([[0], np.cumsum([len(x) for x in lists])]).astype(np.uint32)
        upload("part_ptr", "uint", part_ptr.astype(np.uint32))
        upload("image_obs", "uint", by_image.astype(np.uint32))
        upload("row_ptr", "uint", row_ptr)
        upload("row_parts", "uint", np.concatenate(lists + [np.zeros(1, np.int64)]).astype(np.uint32))
        upload("row_column", "uint", np.append(np.asarray(columns, np.uint32)[order], 0).astype(np.uint32))

    def _slots(self, upload) -> None:
        """Terms (a, a) and (a, b) of the Schur complement grouped by image pair, without those whose
        camera rows are all constant."""
        state = self.state
        active_image = (self.pose_index >= 0).any(1)
        if self.free_count:
            active_image |= (self.camera_index >= 0).any(1)[state.image_camera]
        image = state.obs_image.astype(np.int64 if self.num_images > 46340 else np.int32)
        pairs = _pairs(self.point_ptr)
        a, b = pairs[:, 0], pairs[:, 1]
        observations = np.arange(self.num_obs, dtype=np.uint32)
        own = active_image[image]
        if not own.all():
            pairs = pairs[own[a] & own[b]]
            observations, a, b = observations[own], pairs[:, 0], pairs[:, 1]
        n = self.num_images
        key = np.concatenate([image[observations] * (n + 1), image[a] * n + image[b]])
        order = np.argsort(key)
        key = key[order]
        packed = np.concatenate([observations.astype(np.uint64) * np.uint64(2 ** 32 + 1),
                                 np.ascontiguousarray(pairs).view(np.uint64).ravel()])
        terms = packed[order].view(np.uint32).reshape(-1, 2)
        starts = np.flatnonzero(np.diff(key, prepend=-1))
        self.num_slots = len(starts)
        upload("slot_ptr", "uint", np.append(starts, len(terms)).astype(np.uint32))
        upload("terms", "uint2", terms if len(terms) else np.zeros((1, 2), np.uint32))

    def _block_parts(self, upload) -> None:
        """Observations of each preconditioner block (a pose per image, intrinsics per camera),
        sorted by point and cut into parts of about PART at point boundaries."""
        state = self.state
        obs_point, obs_image = state.obs_point, state.obs_image
        lists, blocks = [], []
        by_image = np.argsort(obs_image, kind="stable")
        pose_active = (self.pose_index >= 0).any(1)
        starts = np.searchsorted(obs_image[by_image], np.arange(self.num_images + 1))
        for image in np.flatnonzero(pose_active):
            lists.append(by_image[starts[image]:starts[image + 1]])
            blocks.append(image)
        if self.free_count:
            obs_camera = state.image_camera[obs_image]
            by_camera = np.argsort(obs_camera, kind="stable")
            starts = np.searchsorted(obs_camera[by_camera], np.arange(self.num_cameras + 1))
            for camera in np.flatnonzero((self.camera_index >= 0).any(1)):
                lists.append(by_camera[starts[camera]:starts[camera + 1]])
                blocks.append(self.num_images + camera)
        part_ptr, part_block, block_part_ptr = [0], [], np.zeros(self.num_blocks + 1, np.int64)
        offset = 0
        for obs, block in zip(lists, blocks):
            if not len(obs):
                continue
            new_point = np.flatnonzero(np.diff(obs_point[obs], prepend=-1) != 0)
            cuts = np.unique(new_point[np.minimum(np.searchsorted(new_point, np.arange(0, len(obs), PART)),
                                                  len(new_point) - 1)])
            bounds = np.append(cuts, len(obs)) + offset
            part_ptr.extend(bounds[1:].tolist())
            part_block.extend([block] * (len(bounds) - 1))
            block_part_ptr[block + 1] = len(bounds) - 1
            offset += len(obs)
        self.num_bparts = len(part_block)
        block_obs = np.concatenate([x for x in lists if len(x)]) if self.num_bparts else np.zeros(1, np.int64)
        upload("bpart_ptr", "uint", np.asarray(part_ptr, np.uint32))
        upload("bpart_block", "uint", np.asarray(part_block if part_block else [0], np.uint32))
        upload("block_obs", "uint", block_obs.astype(np.uint32))
        upload("block_part_ptr", "uint", np.cumsum(block_part_ptr).astype(np.uint32))

    # GPU phases -----------------------------------------------------------------------------

    def _threads(self, count: int) -> list[int]:
        return [max(1, -(-count // GROUP)) * GROUP, 1, 1]

    @staticmethod
    def _strided(count: int) -> tuple[list[int], int]:
        """Threads of a grid-stride loop over ``count`` within D3D12's 65,535 groups."""
        threads = min(max(1, -(-count // GROUP)), MAX_GROUPS) * GROUP
        return [threads, 1, 1], threads

    def _dispatch(self, kernel, marker, threads, **kwargs):
        self.commands.dispatch(kernel, marker, thread_count=threads, **kwargs)

    def _reduce(self, values, count, slot, mode, real=False):
        self._dispatch(self.k.reduceReal if real else self.k.reduceTo, "sfm_reduce", [PCG_GROUP, 1, 1],
                       values=values.storage, scalars=self.b["scalars"].storage, count=count, slot=slot, mode=mode)

    def _evaluate(self, lin: _Linearization, points) -> tuple[float, float]:
        """Cost and the largest gradient entry at the uploaded poses and ``points``."""
        s, b = self.state, self.b
        with self.commands.recording("sfm_evaluate"):
            self._dispatch(self.k.linearize, "sfm_linearize", self._threads(self.num_obs),
                           params=s._params.storage, poses=s._poses.storage, points=points.storage,
                           obs_index=s._obs_index.storage, obs_xy=s._obs_xy.storage,
                           obs_face=s._obs_face.storage, faces=s.faces,
                           image_camera=s._image_camera.storage, free_params=b["free_params"].storage,
                           res=lin.res.storage, jc=lin.jc.storage, jp=lin.jp.storage, cost=lin.cost.storage,
                           pivot=self.pivot, model=s.info.id, free_count=self.free_count, count=self.num_obs)
            self._reduce(lin.cost, self.num_obs, COST, SUM)
            self._dispatch(self.k.pointBlocks, "sfm_point_blocks", self._threads(self.num_points),
                           point_ptr=b["point_ptr"].storage, res=lin.res.storage, jp=lin.jp.storage,
                           v=lin.v.storage, g_x=lin.g_x.storage, count=self.num_points)
            self._block_reduce(lin, 0)
            self._reduce(lin.g_y, self.size, G_Y_MAX, MAX_ABS, real=True)
            self._reduce(lin.g_x, 3 * self.num_points, G_X_MAX, MAX_ABS, real=True)
        self._wait()
        scalars = self.b["scalars"].read(np.float32, 8).astype(np.float64)
        return scalars[COST], max(scalars[G_Y_MAX] if self.size else 0.0, scalars[G_X_MAX])

    def _part_reduce(self, lin: _Linearization, mode: int) -> None:
        b = self.b
        self._dispatch(self.k.partReduce, "sfm_part_reduce", [self.num_parts * PART_GROUP, 1, 1],
                       part_ptr=b["part_ptr"].storage, image_obs=b["image_obs"].storage,
                       obs_index=self.state._obs_index.storage, res=lin.res.storage, jc=lin.jc.storage,
                       jp=lin.jp.storage, y=b["y"].storage, f=b["f"].storage, partial=b["partial"].storage,
                       free_count=self.free_count, mode=mode)

    def _block_reduce(self, lin: _Linearization, mode: int) -> None:
        if not self.size:
            return
        b = self.b
        self._part_reduce(lin, mode)
        if mode == 2:
            return
        self._dispatch(self.k.partFinish, "sfm_part_finish", self._threads(self.size), row_ptr=b["row_ptr"].storage,
                       row_parts=b["row_parts"].storage, row_column=b["row_column"].storage,
                       partial=b["partial"].storage, g_y=lin.g_y.storage, diag_y=lin.diag_y.storage,
                       rhs=b["rhs"].storage, free_count=self.free_count, mode=mode, size=self.size)

    def _solve(self, lin: _Linearization, radius: float):
        """(delta_y, model change), or None when the step is not finite."""
        s, b, n = self.state, self.b, self.size
        b["flags"].write(np.zeros(4, np.uint32))
        rows = dict(pose_rows=b["pose_rows"].storage, camera_rows=b["camera_rows"].storage,
                    obs_index=s._obs_index.storage, image_camera=s._image_camera.storage)
        inv_radius = float(1.0 / radius)
        with self.commands.recording("sfm_solve"):
            self._dispatch(self.k.pointSolve, "sfm_point_solve", self._threads(self.num_points),
                           v=lin.v.storage, g_x=lin.g_x.storage, v_inv=b["v_inv"].storage, y=b["y"].storage,
                           flags=b["flags"].storage, inv_radius=inv_radius, count=self.num_points)
            if n:
                self._dispatch(self.k.rowScale, "sfm_row_scale", self._threads(n), diag_y=lin.diag_y.storage,
                               damp_y=b["damp"].storage, scale=b["scale"].storage, inv_radius=inv_radius, size=n)
                if self.implicit:
                    self._block_reduce(lin, 1)
                    self._preconditioner(lin)
                else:
                    self._assemble(lin, rows)
                    self._block_reduce(lin, 1)
                    self._cholesky(n)
        if n and self.implicit:
            self._conjugate_gradients(lin, rows)
        with self.commands.recording("sfm_solve"):
            self._dispatch(self.k.pointBack, "sfm_point_back", self._threads(self.num_points),
                           point_ptr=b["point_ptr"].storage, res=lin.res.storage, jc=lin.jc.storage,
                           jp=lin.jp.storage, v_inv=b["v_inv"].storage, g_x=lin.g_x.storage,
                           delta_y=b["dy"].storage, delta_x=b["dx"].storage, change=b["change"].storage,
                           free_count=self.free_count, count=self.num_points, **rows)
            self._reduce(b["change"], self.num_points, CHANGE, SUM, real=True)
        self._wait()
        flags = b["flags"].read(np.uint32, 4)
        self.last_cg = int(flags[1]) if self.implicit else 0
        self.cg_iterations += self.last_cg
        change = -float(b["scalars"].read(np.float32, 8)[CHANGE])
        delta_y = b["dy"].read(np.float64, n).astype(np.float64)
        if flags[0] or not np.isfinite(delta_y).all() or not np.isfinite(change):
            return None
        return delta_y, change

    def _assemble(self, lin: _Linearization, rows: dict) -> None:
        """The dense Jacobi-scaled S~ (fixed-point sums of the image-pair slots, then converted)."""
        b, n = self.b, self.size
        threads, stride = self._strided(2 * n * n)
        self._dispatch(self.k.clearDense, "sfm_clear", threads, dense=b["dense"].storage, count=2 * n * n,
                       stride=stride)
        if self.num_slots:
            groups_x = min(self.num_slots, MAX_GROUPS)
            grid = [groups_x * SLOT_GROUP, -(-self.num_slots // groups_x), 1]
            self._dispatch(self.k.assembleSlots, "sfm_assemble", grid, slot_ptr=b["slot_ptr"].storage,
                           terms=b["terms"].storage, jc=lin.jc.storage, jp=lin.jp.storage,
                           v_inv=b["v_inv"].storage, scale=b["scale"].storage, dense=b["dense"].storage,
                           free_count=self.free_count, size=n, num_slots=self.num_slots, groups_x=groups_x, **rows)
        threads, stride = self._strided(n * n)
        self._dispatch(self.k.convertDense, "sfm_convert", threads, dense=b["dense"].storage,
                       damp_y=b["damp"].storage, scale=b["scale"].storage, s=b["s"].storage, size=n, stride=stride)

    def _preconditioner(self, lin: _Linearization) -> None:
        b = self.b
        blocks = dict(pose_rows=b["pose_rows"].storage, camera_rows=b["camera_rows"].storage,
                      num_images=self.num_images, free_count=self.free_count)
        if self.num_bparts:
            self._dispatch(self.k.blockPart, "sfm_block_part", [self.num_bparts * MAX_BLOCK ** 2, 1, 1],
                           bpart_ptr=b["bpart_ptr"].storage, bpart_block=b["bpart_block"].storage,
                           block_obs=b["block_obs"].storage, obs_index=self.state._obs_index.storage,
                           jc=lin.jc.storage, jp=lin.jp.storage, v_inv=b["v_inv"].storage,
                           bpartial=b["bpartial"].storage, num_images=self.num_images, free_count=self.free_count)
        self._dispatch(self.k.blockInvert, "sfm_block_invert", self._threads(self.num_blocks),
                       block_part_ptr=b["block_part_ptr"].storage, bpartial=b["bpartial"].storage,
                       damp_y=b["damp"].storage, blocks=b["blocks"].storage, num_blocks=self.num_blocks,
                       pose_rows=blocks["pose_rows"], camera_rows=blocks["camera_rows"],
                       num_images=self.num_images, free_count=self.free_count)

    def _conjugate_gradients(self, lin: _Linearization, rows: dict) -> None:
        """Keystone's _solve_iterative: up to cg_max_iterations, in chunks between reads of the
        done flag."""
        o, b, n = self.options, self.b, self.size
        vectors = dict(x=b["dy"].storage, r=b["r"].storage, z=b["z"].storage, p=b["p"].storage, cg=b["cg"].storage,
                       flags=b["flags"].storage, blocks=b["blocks"].storage, pose_rows=b["pose_rows"].storage,
                       camera_rows=b["camera_rows"].storage, size=n, num_images=self.num_images,
                       num_blocks=self.num_blocks, free_count=self.free_count)
        with self.commands.recording("sfm_pcg"):
            self._dispatch(self.k.pcgStart, "sfm_pcg_start", [PCG_GROUP, 1, 1], rhs=b["rhs"].storage, **vectors)
        iteration = 0
        while iteration < o.cg_max_iterations:
            with self.commands.recording("sfm_pcg"):
                for _ in range(min(CG_CHUNK, o.cg_max_iterations - iteration)):
                    iteration += 1
                    self._dispatch(self.k.schurPoint, "sfm_schur_point", self._threads(self.num_points),
                                   point_ptr=b["point_ptr"].storage, jc=lin.jc.storage, jp=lin.jp.storage,
                                   v_inv=b["v_inv"].storage, vec=b["p"].storage, f=b["f"].storage,
                                   flags=b["flags"].storage, free_count=self.free_count, count=self.num_points,
                                   **rows)
                    self._part_reduce(lin, 2)
                    self._dispatch(self.k.pcgStep, "sfm_pcg_step", [PCG_GROUP, 1, 1], row_ptr=b["row_ptr"].storage,
                                   row_parts=b["row_parts"].storage, row_column=b["row_column"].storage,
                                   partial=b["partial"].storage, damp_y=b["damp"].storage, rhs=b["rhs"].storage,
                                   ap=b["ap"].storage, iteration=iteration, eta=float(o.eta), **vectors)
            self._wait()
            if b["flags"].read(np.uint32, 4)[2]:
                break

    def _cholesky(self, n: int) -> None:
        b = self.b
        dense = dict(s=b["s"].storage, size=n)
        for start in range(0, n, BLOCK):
            self._dispatch(self.k.cholDiagonal, "sfm_chol_diagonal", [BLOCK, BLOCK, 1], inv_diag=b["inv_diag"].storage,
                           flags=b["flags"].storage, start=start, **dense)
            rest = n - start - BLOCK
            if rest > 0:
                self._dispatch(self.k.cholPanel, "sfm_chol_panel", [rest, 1, 1], inv_diag=b["inv_diag"].storage,
                               start=start, **dense)
                self._dispatch(self.k.cholUpdate, "sfm_chol_update", [rest, rest, 1], start=start, **dense)
        solve = self.k.cholSolve if n <= SHARED_SOLVE else self.k.cholSolveGlobal
        self._dispatch(solve, "sfm_chol_solve", [SOLVE_GROUP, 1, 1], inv_diag=b["inv_diag"].storage,
                       rhs=b["rhs"].storage, scale=b["scale"].storage, x=b["x"].storage, delta_y=b["dy"].storage,
                       flags=b["flags"].storage, **dense)

    def _wait(self) -> None:
        self.commands.runtime.wait_for_submit(self.commands.last_submit_id)

    # Host side ------------------------------------------------------------------------------

    def _plus(self, values, delta_y):
        rotations, translations, params = values
        padded = np.append(delta_y, 0.0)
        pose = padded[self.pose_index]
        params = params.copy()
        if self.free_count:
            params[:, self.free] += padded[self.camera_index]
        return so3_exp(pose[:, :3]) @ rotations, translations + pose[:, 3:], params

    def _upload(self, values) -> None:
        self.state.set_poses(values[0], values[1])
        self.state.set_params(values[2])

    def run(self) -> dict:
        o, s, b = self.options, self.state, self.b
        self.cg_iterations = 0
        self.history = []
        values = (s.rotations.copy(), s.translations.copy(), s.params.copy())
        points, candidate = s._points, b["candidate"]
        lin, spare = self.sets
        cost, gradient = self._evaluate(lin, points)
        initial = cost
        radius, decrease = 1e4, 2.0
        invalid = iteration = 0
        if self.num_points == 0 or gradient <= o.gradient_tolerance:
            return dict(iterations=0, initial_cost=initial, final_cost=cost, cg_iterations=0)
        while iteration < o.max_iterations:
            iteration += 1
            step = self._solve(lin, radius)
            if step is None:
                invalid += 1
                radius /= decrease
                decrease *= 2
                if invalid >= 10 or radius < 1e-32:
                    break
                continue
            invalid = 0
            delta_y, model_change = step
            trial = self._plus(values, delta_y)
            self._upload(trial)
            with self.commands.recording("sfm_apply"):
                self._dispatch(self.k.applyPoints, "sfm_apply_points", self._threads(self.num_points),
                               points=points.storage, delta_x=b["dx"].storage, candidate=candidate.storage,
                               count=self.num_points)
            new_cost, new_gradient = self._evaluate(spare, candidate)
            if not np.isfinite(new_cost):
                self._upload(values)
                radius /= decrease
                decrease *= 2
                continue
            if abs(cost - new_cost) <= o.function_tolerance * cost:
                self._upload(values)
                break
            quality = (cost - new_cost) / model_change if model_change > 0 else -1.0
            self.history.append((cost, new_cost, model_change, radius, self.last_cg))
            if quality > 1e-3:
                values = trial
                points, candidate = candidate, points
                lin, spare = spare, lin
                radius = min(radius / max(1 / 3, 1 - (2 * quality - 1) ** 3), 1e16)
                decrease = 2.0
                cost = new_cost
                if new_gradient <= o.gradient_tolerance:
                    break
            else:
                self._upload(values)
                radius /= decrease
                decrease *= 2
                if radius < 1e-32:
                    break
        s._points, b["candidate"] = points, candidate
        self._upload(values)
        return dict(iterations=iteration, initial_cost=initial, final_cost=cost, cg_iterations=self.cg_iterations)


def bundle_adjust(state: SceneState, free_params, constant_pose, fixed_translation=(), constant_camera=None,
                  max_iterations=100, function_tolerance=1e-6, gradient_tolerance=1e-4, **solver) -> dict:
    """keystone_sfm.gpu.bundle.bundle_adjust on ``state``, in place. Returns a short summary."""
    options = Options(max_iterations=max_iterations, function_tolerance=function_tolerance,
                      gradient_tolerance=gradient_tolerance, **solver)
    return BundleAdjustment(state, free_params, constant_pose, fixed_translation, constant_camera, options).run()

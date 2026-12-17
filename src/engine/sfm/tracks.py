"""Triangulation and track maintenance as Keystone runs them (keystone_sfm.gpu.tracks and
triangulation), on the GPU in Slang (``shaders/sfm/tracks.slang``, ``triangulate.slang``).

``Tracks`` holds the keypoints of all images, the correspondence graph (Keystone's order), the
point of every keypoint and the points (double, world coordinates) on the GPU, with the cameras
of a ``SceneState``. Its operations are Keystone's, batched in the same waves; each returns the
number of changed observations, and the host reads back only a few counters per wave.

Exactly as Keystone except for the random pairs of sets above 15 members (a hash of the seed,
not torch's generator) and the order of floating-point sums; ties between candidates go the
same way (smallest error, then Keystone's order)."""
from __future__ import annotations

import math

import numpy as np
import slangpy as spy

from engine.backend.compute.algorithms import PrefixScan
from engine.backend.compute.execution import SCAN_BLOCK_SIZE
from engine.backend.memory.buffers import ScanResources
from engine.backend.compute.device import create_slang_session
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.sfm.cube import ROTATIONS
from engine.sfm.precision import real64_defines, scalar64
from engine.sfm.reference import bogus_cameras
from engine.sfm.state import PARAM_STRIDE, SceneState, _Buffer

_TRACKS = "sfm/tracks.slang"
GROUP = 128
SET_GROUP = 32
MAX_GROUPS = 32768
NONE = 0xFFFFFFFF
CHANGED, PENDING, ACCEPTED, STEP, TOTAL_A, TOTAL_B = range(6)
RE_MAX_ANGLE_ERROR = math.radians(5.0)
COMPLETE_MAX_TRANSITIVITY = 5
MIN_RECURSIVE_TRACK_LENGTH = 3
MAX_WAVES = 10000
MAX_ANGLE = 0.24  # The angular error is exact up to here (series of atan).
_USAGE = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access


class TrackKernels(ComputePass):
    KERNELS = {name: (_TRACKS, name) for name in (
        "fillUint", "copyDouble", "copyUint", "exportPoints", "importPoints", "storeTotal", "observedFlag", "computeRays", "referenceInit",
        "waveClaim", "waveWinners", "waveContinue", "waveFill", "estimateSets", "addPoints", "keepOutliers",
        "pairTriangulated", "retriangulateInit", "retriangulateWave", "retriangulateResolve",
        "retriangulateSets", "completeOffer", "completeAssign", "pointCount", "pointFill", "markBad",
        "killPoints", "removeObservations", "angleKill", "trackAngle", "mergeCandidates", "mergeFirst",
        "mergeChoose", "mergeFlag", "mergeApply", "relabel", "chainSum", "compactPoints")}


def _nd(device, dtype: str, count: int) -> spy.Tensor:
    return spy.Tensor.empty(device=device, dtype=dtype, shape=(max(count, 1),), usage=_USAGE)


class Tracks:
    """Keypoints ``keypoints`` (per image (n_i, 2) pixels), verified ``matches`` (E, 2) of global
    keypoint ids with their image pair ``match_pair`` (E,) into ``pair_images`` (M, 2), and image
    ``sizes`` (N, 2) (height, width), over the cameras and poses of ``state``.

    ``faces``: the face of every keypoint of each image that is a panorama (:mod:`engine.sfm.cube`),
    None for the others. The kernels then see each face as a view of its own (``view_image``,
    ``view_face``; ``kp_image`` holds views), posed from its panorama: they need not know."""

    def __init__(self, state: SceneState, keypoints, matches, match_pair, pair_images, sizes,
                 max_angle_error: float = math.radians(2.0), min_triangulation_angle: float = math.radians(1.5),
                 max_reprojection_error: float = 4.0, seed: int = 0, faces=None) -> None:
        self.state = state
        self.device = state.device
        self.commands = state.commands
        # tracks.slang does its real arithmetic in fp64 where the device has it, in df64
        # emulation otherwise; the emulated path needs its own compile session.
        defines = real64_defines(state.device)
        library = state.kernels_library if not defines else KernelLibrary(
            state.device, create_slang_session(state.device, defines))
        self.k = TrackKernels(state.commands, library)._k
        self.scanner = None
        self.max_angle_error = max_angle_error
        self.min_triangulation_angle = min_triangulation_angle
        self.max_reprojection_error = max_reprojection_error
        self.seed, self.stream = int(seed) & 0xFFFFFFFF, 0

        counts = [len(np.asarray(k).reshape(-1, 2)) for k in keypoints]
        self.num_images = len(counts)
        self.image_offset = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.image_of = np.repeat(np.arange(self.num_images), counts)
        self.xy = np.concatenate([np.asarray(k, np.float64).reshape(-1, 2) for k in keypoints]) if counts \
            else np.zeros((0, 2))
        self.num_keypoints = K = len(self.xy)
        self.matches = np.asarray(matches, np.int64).reshape(-1, 2)
        self.match_pair = np.asarray(match_pair, np.int64).reshape(-1)
        self.pair_images = np.asarray(pair_images, np.int64).reshape(-1, 2)
        sizes = np.asarray(sizes, np.int64).reshape(-1, 2)
        self.heights, self.widths = sizes[:, 0], sizes[:, 1]
        source = np.concatenate([self.matches[:, 0], self.matches[:, 1]])
        target = np.concatenate([self.matches[:, 1], self.matches[:, 0]])
        order = np.argsort(source, kind="stable")
        self.corr_ptr = np.searchsorted(source[order], np.arange(K + 1)).astype(np.uint32)
        self.num_edges = len(order)

        self.b: dict[str, _Buffer] = {}
        self._views_of(faces)
        self._static("kp_image", "uint", self.view_of.astype(np.uint32))
        self._static("kp_xy", "double", self.xy.reshape(-1))
        self._static("corr_ptr", "uint", self.corr_ptr)
        self._static("corr_target", "uint", target[order].astype(np.uint32))
        self._static("matches", "uint2", self.matches.astype(np.uint32))
        self._static("match_pair", "uint", self.match_pair.astype(np.uint32))
        pair_total = np.bincount(self.match_pair, minlength=len(self.pair_images))
        self._static("pair_total", "uint", pair_total.astype(np.uint32))
        self.point_of = self._new("point_of", "int", K)
        self.point_of.write(np.full(K, -1, np.int32))
        self.num_points, self.capacity = 0, 0
        self._reserve(max(1024, K // 2))
        self.counters = self._new("counters", "uint", 8)
        self._poses = self._params = None
        self._rays_params = None

    def _views_of(self, faces) -> None:
        """The views of the images: one each, six of a panorama."""
        self.face_of = self.view_camera = None
        self.view_image, self.view_of = np.arange(self.num_images), self.image_of
        if faces is None or all(f is None for f in faces):
            return
        count = np.array([1 if f is None else len(ROTATIONS) for f in faces])
        first = np.concatenate([[0], np.cumsum(count)])
        self.view_image = np.repeat(np.arange(self.num_images), count)
        self.view_face = np.arange(first[-1]) - first[self.view_image]
        self.face_of = np.concatenate([np.zeros(n, np.int64) if f is None else np.asarray(f, np.int64)
                                       for f, n in zip(faces, np.diff(self.image_offset))])
        self.view_of = first[self.image_of] + self.face_of
        self.view_camera = self._static("view_camera", "uint",
                                        self.state.image_camera[self.view_image].astype(np.uint32))

    def view_poses(self) -> tuple[np.ndarray, np.ndarray]:
        """cam_from_world rotations and translations of every view."""
        s = self.state
        if self.face_of is None:
            return s.rotations, s.translations
        turn = ROTATIONS[self.view_face]
        return turn @ s.rotations[self.view_image], np.einsum("nij,nj->ni", turn, s.translations[self.view_image])

    # Buffers ------------------------------------------------------------------------------------

    def _new(self, name: str, dtype: str, count: int) -> _Buffer:
        buffer = self.b[name] = _Buffer(self.device, dtype, self.commands.runtime)
        buffer.ensure(count)
        return buffer

    def _static(self, name: str, dtype: str, data: np.ndarray) -> _Buffer:
        buffer = self.b.get(name)
        if buffer is None or buffer.dtype != dtype:
            buffer = self.b[name] = _Buffer(self.device, dtype, self.commands.runtime)
        buffer.write(data if len(data) else np.zeros(1, data.dtype))
        return buffer

    def _scratch(self, name: str, dtype: str, count: int) -> spy.Buffer:
        buffer = self.state.scratch_buffer(f"trk_{name}", dtype)
        return buffer.ensure(count)

    def _reserve(self, count: int) -> None:
        """Room for ``count`` points; xyz, alive, chain and active keep their first num_points."""
        if count <= self.capacity:
            return
        capacity = max(count, 2 * self.capacity)
        n = self.num_points
        for name, dtype, width in (("xyz", "double", 3), ("alive", "uint", 1), ("chain", "uint", 1),
                                   ("active", "uint", 1)):
            old = self.b.get(name)
            new = _Buffer(self.device, dtype, self.commands.runtime)
            new.ensure(capacity * width)
            if old is not None and n:
                copy = self.k.copyDouble if dtype == "double" else self.k.copyUint
                self._run(copy, n * width, source=old, target=new, count=n * width)
            self.b[name] = new
        self.capacity = capacity

    def _args(self, kwargs: dict) -> dict:
        return {key: value.storage if isinstance(value, _Buffer) else value for key, value in kwargs.items()}

    def _run(self, kernel, threads: int, /, **kwargs) -> None:
        if threads <= 0:
            return
        groups = -(-threads // GROUP)
        gx = min(groups, MAX_GROUPS)
        self.commands.dispatch(kernel, "sfm_tracks", thread_count=[gx * GROUP, -(-groups // gx), 1], _groups_x=gx,
                               **self._args(kwargs))

    def _fill(self, buffer, value: int, count: int, offset: int = 0) -> None:
        self._run(self.k.fillUint, count, values=buffer, value=value, offset=offset, count=count)

    def _scan(self, count: int, source: str, target: str, slot: int) -> None:
        """Exclusive scan of the uint scratch ``source`` into ``target``; the total to counters[slot]."""
        blocks = max(1, -(-count // SCAN_BLOCK_SIZE))
        resources = self.scanner.resources if self.scanner is not None else None
        if resources is None or resources.block_sums.shape[0] < blocks:
            size = max(blocks, 1024)
            resources = ScanResources(work=None, block_sums=_nd(self.device, "uint", size),
                                      block_sums_l2=_nd(self.device, "uint", -(-size // SCAN_BLOCK_SIZE) + 1),
                                      total=_nd(self.device, "uint", 1))
            self.scanner = PrefixScan(self.commands, self.state.kernels_library, resources)
        src = self.state.scratch_buffer(f"trk_{source}", "uint")
        dst = self.state.scratch_buffer(f"trk_{target}", "uint")
        dst.ensure(count)
        self.scanner.scan(count, src.buffer, dst.buffer, resources.total)
        self.commands.dispatch(self.k.storeTotal, "sfm_tracks", thread_count=[1, 1, 1],
                               total=resources.total.storage, counters=self.counters.storage, slot=slot)

    def _wait(self) -> None:
        self.commands.runtime.wait_for_submit(self.commands.last_submit_id)

    def _read_counters(self) -> np.ndarray:
        self._wait()
        return self.counters.read(np.uint32, 8).astype(np.int64)

    def _reset_counters(self) -> None:
        self.counters.write(np.zeros(8, np.uint32))

    # Cameras ------------------------------------------------------------------------------------

    def usable_images(self) -> np.ndarray:
        """Registered images whose camera is not bogus (Keystone's usable_images)."""
        s = self.state
        registered = np.isfinite(s.rotations).all((1, 2)) & np.isfinite(s.translations).all(1)
        bogus = bogus_cameras(s.model, s.params, self._camera_sizes()[0], self._camera_sizes()[1])
        return registered & ~bogus[s.image_camera]

    def _camera_sizes(self):
        cams = len(self.state.params)
        widths, heights = np.zeros(cams, np.int64), np.zeros(cams, np.int64)
        widths[self.state.image_camera], heights[self.state.image_camera] = self.widths, self.heights
        return widths, heights

    def _sync(self, rays: bool = False) -> None:
        """Upload poses, intrinsics and usable images; with ``rays``, recompute the rays if the
        intrinsics changed (lazily, as Keystone)."""
        s = self.state
        rotations, translations = self.view_poses()
        poses = np.concatenate([rotations.reshape(-1, 9), translations], 1)
        if self._poses is None or not np.array_equal(poses, self._poses, equal_nan=True):
            self._static("poses64", "double", poses.reshape(-1))
            self._poses = poses
        if self._params is None or not np.array_equal(s.params, self._params):
            packed = np.zeros((len(s.params), PARAM_STRIDE))
            packed[:, :s.num_params] = s.params
            self._static("params64", "double", packed.reshape(-1))
            self._params = s.params.copy()
        self._static("usable", "uint", self.usable_images()[self.view_image].astype(np.uint32))
        if rays and (self._rays_params is None or not np.array_equal(self._rays_params, s.params)):
            self.b.setdefault("rays", _Buffer(self.device, "double", self.commands.runtime)).ensure(3 * self.num_keypoints)
            self.b.setdefault("ray_valid", _Buffer(self.device, "uint", self.commands.runtime)).ensure(self.num_keypoints)
            self._run(self.k.computeRays, self.num_keypoints, params=s._params, params64=self.b["params64"],
                      kp_image=self.b["kp_image"], image_camera=self._view_camera(), kp_xy=self.b["kp_xy"],
                      rays=self.b["rays"], ray_valid=self.b["ray_valid"], model=s.info.id,
                      count=self.num_keypoints)
            self._rays_params = s.params.copy()
        if not (self.max_angle_error <= MAX_ANGLE and RE_MAX_ANGLE_ERROR <= MAX_ANGLE):
            raise ValueError(f"max_angle_error above {MAX_ANGLE} rad")

    def _view_camera(self) -> _Buffer:
        return self.state._image_camera if self.view_camera is None else self.view_camera

    def _cameras(self) -> dict:
        return dict(params64=self.b["params64"], poses=self.b["poses64"], image_camera=self._view_camera(),
                    model=self.state.info.id)

    def _views(self) -> dict:
        return dict(poses=self.b["poses64"], rays=self.b["rays"], ray_valid=self.b["ray_valid"],
                    kp_image=self.b["kp_image"])

    def _graph(self) -> dict:
        return dict(usable=self.b["usable"], kp_image=self.b["kp_image"], corr_ptr=self.b["corr_ptr"],
                    corr_target=self.b["corr_target"])

    # Sets ---------------------------------------------------------------------------------------

    def _triangulate_sets(self, num_sets: int, slot: int = 0) -> None:
        """LO-RANSAC of the sets in trk_set_ptr{slot} / trk_members{slot}; successful sets become
        points, and outliers of sets with at least three left go again."""
        K = self.num_keypoints
        cos2 = math.cos(self.min_triangulation_angle) ** 2
        max_sq = self.max_angle_error ** 2
        while True:
            self._reserve(self.num_points + num_sets)
            ptr, members = self._scratch(f"set_ptr{slot}", "uint", K + 1), self._scratch(f"members{slot}", "uint", K)
            next_ptr = self._scratch(f"set_ptr{1 - slot}", "uint", K + 1)
            next_members = self._scratch(f"members{1 - slot}", "uint", K)
            inlier, local = self._scratch("inlier", "uint", K), self._scratch("local_inlier", "uint", K)
            success = self._scratch("set_success", "uint", num_sets)
            point = self.state.scratch_buffer("trk_set_point", "double").ensure(3 * num_sets)
            remaining = self._scratch("remaining", "uint", num_sets)
            gx = min(num_sets, MAX_GROUPS)
            gy = -(-num_sets // gx)
            with self.commands.recording("sfm_sets"):
                self.commands.dispatch(self.k.estimateSets, "sfm_estimate", thread_count=[gx * SET_GROUP, gy, 1],
                                       set_ptr=ptr, members=members, poses=self.b["poses64"].storage,
                                       rays=self.b["rays"].storage, kp_image=self.b["kp_image"].storage,
                                       set_point=point, set_success=success, inlier=inlier, local_inlier=local,
                                       max_sq=scalar64(self.device, max_sq), cos2_min=scalar64(self.device, cos2), seed=self.seed, stream=self.stream,
                                       groups_x=gx, num_sets=num_sets)
                self._scan(num_sets, "set_success", "set_rank", TOTAL_A)
                self._run(self.k.addPoints, num_sets, set_ptr=ptr, members=members, inlier=inlier,
                          set_success=success, set_rank=self._scratch("set_rank", "uint", num_sets),
                          set_point=point, xyz=self.b["xyz"], alive=self.b["alive"], point_of=self.point_of,
                          remaining=remaining, counters=self.counters, base=self.num_points,
                          min_remaining=MIN_RECURSIVE_TRACK_LENGTH, num_sets=num_sets)
                self._scan(num_sets, "remaining", "remaining_offset", TOTAL_B)
                self._run(self.k.keepOutliers, num_sets, set_ptr=ptr, members=members, inlier=inlier,
                          remaining=remaining, offset=self._scratch("remaining_offset", "uint", num_sets),
                          next_ptr=next_ptr, next_members=next_members, num_sets=num_sets)
            c = self._read_counters()
            self.stream += 1
            self.num_points += int(c[TOTAL_A])
            if c[TOTAL_B] == 0:
                return
            slot = 1 - slot

    # Keystone's operations ------------------------------------------------------------------------

    def create_points(self, set_ids, members) -> int:
        """Triangulate disjoint candidate sets (Keystone's create_points): ``set_ids`` (n,) groups
        the keypoints ``members`` (n,). Returns the number of new observations."""
        set_ids, members = np.asarray(set_ids, np.int64), np.asarray(members, np.int64)
        if not len(members):
            return 0
        self._sync(rays=True)
        order = np.argsort(set_ids, kind="stable")
        bounds = np.flatnonzero(np.diff(set_ids[order], prepend=-1, append=-2) != 0)
        self._scratch("set_ptr0", "uint", self.num_keypoints + 1)
        self._scratch("members0", "uint", self.num_keypoints)
        self.state.scratch_buffer("trk_set_ptr0", "uint").write(bounds.astype(np.uint32))
        self.state.scratch_buffer("trk_members0", "uint").write(members[order].astype(np.uint32))
        self._reset_counters()
        self._triangulate_sets(len(bounds) - 1)
        return int(self._read_counters()[CHANGED])

    def triangulate_images(self, images) -> int:
        """COLMAP's TriangulateImage for the selected images (bool (N,)): every keypoint is the
        reference once, continues a point of its correspondences or creates one with them."""
        self._sync(rays=True)
        K = self.num_keypoints
        self._static("selected", "uint", np.asarray(images, bool)[self.view_image].astype(np.uint32))
        self._reset_counters()
        pending, owner, winner = (self._scratch(n, "uint", K) for n in ("pending", "owner", "winner"))
        size, flag = self._scratch("set_size", "uint", K), self._scratch("set_flag", "uint", K)
        graph = self._graph()
        self._run(self.k.referenceInit, K, selected=self.b["selected"], pending=pending, count=K, **graph)
        max_sq = self.max_angle_error ** 2
        for _ in range(MAX_WAVES):
            with self.commands.recording("sfm_wave"):
                self._fill(owner, NONE, K)
                self._fill(self.counters, 0, 1, PENDING)
                self._run(self.k.waveClaim, K, point_of=self.point_of, pending=pending, owner=owner, count=K,
                          **graph)
                self._run(self.k.waveWinners, K, point_of=self.point_of, owner=owner, pending=pending,
                          winner=winner, counters=self.counters, count=K, **graph)
                self._run(self.k.waveContinue, K, poses=self.b["poses64"], rays=self.b["rays"],
                          ray_valid=self.b["ray_valid"], xyz=self.b["xyz"], winner=winner, point_of=self.point_of,
                          set_size=size, set_flag=flag, counters=self.counters, max_sq=scalar64(self.device, max_sq), count=K, **graph)
                self._scan(K, "set_size", "member_offset", TOTAL_A)
                self._scan(K, "set_flag", "set_rank_k", TOTAL_B)
                self._run(self.k.waveFill, K, point_of=self.point_of, set_size=size,
                          member_offset=self._scratch("member_offset", "uint", K),
                          set_rank=self._scratch("set_rank_k", "uint", K), set_ptr=self._scratch("set_ptr0", "uint", K + 1),
                          members=self._scratch("members0", "uint", K), count=K, **graph)
            c = self._read_counters()
            if c[TOTAL_B]:
                self._triangulate_sets(int(c[TOTAL_B]))
            if c[PENDING] == 0:
                break
        return int(self._read_counters()[CHANGED])

    def retriangulate(self) -> int:
        """COLMAP's Retriangulate: matches of under-reconstructed pairs continue with 5 degrees
        or are triangulated as two-view points."""
        self._sync(rays=True)
        K, M = self.num_keypoints, len(self.matches)
        if not M:
            return 0
        usable = self.usable_images()
        pairs = len(self.pair_images)
        self._static("pair_usable", "uint", (usable[self.pair_images[:, 0]] & usable[self.pair_images[:, 1]])
                     .astype(np.uint32))
        self._reset_counters()
        triangulated = self._scratch("pair_triangulated", "uint", pairs)
        pending, state, win = (self._scratch(n, "uint", M) for n in ("match_pending", "match_state", "match_win"))
        owner, best = self._scratch("owner", "uint", K), self._scratch("best", "uint", 3 * K)
        with self.commands.recording("sfm_retriangulate"):
            self._fill(triangulated, 0, pairs)
            self._run(self.k.pairTriangulated, M, matches=self.b["matches"], match_pair=self.b["match_pair"],
                      point_of=self.point_of, triangulated=triangulated, count=M)
            self._run(self.k.retriangulateInit, M, match_pair=self.b["match_pair"], triangulated=triangulated,
                      pair_total=self.b["pair_total"], pair_usable=self.b["pair_usable"], pending=pending, count=M)
        views = self._views()
        for _ in range(MAX_WAVES):
            with self.commands.recording("sfm_wave"):
                self._fill(owner, NONE, K)
                self._fill(best, NONE, 3 * K)
                self._fill(self.counters, 0, 1, PENDING)
                for p in range(3):
                    self._run(self.k.retriangulateWave, M, matches=self.b["matches"], point_of=self.point_of,
                              xyz=self.b["xyz"], pending=pending, state=state, owner=owner, best=best,
                              max_sq=scalar64(self.device, RE_MAX_ANGLE_ERROR ** 2), phase=p, count=M, **views)
                self._run(self.k.retriangulateResolve, M, matches=self.b["matches"], state=state, owner=owner,
                          best=best, point_of=self.point_of, pending=pending, win=win, counters=self.counters, count=M)
                self._scan(M, "match_win", "match_rank", TOTAL_B)
                self._run(self.k.retriangulateSets, M, matches=self.b["matches"], win=win,
                          rank=self._scratch("match_rank", "uint", M), set_ptr=self._scratch("set_ptr0", "uint", K + 1),
                          members=self._scratch("members0", "uint", K), count=M)
            c = self._read_counters()
            if c[TOTAL_B]:
                self._triangulate_sets(int(c[TOTAL_B]))
            if c[PENDING] == 0:
                break
        return int(self._read_counters()[CHANGED])

    def complete_tracks(self) -> int:
        """COLMAP's CompleteAllTracks: up to five steps along the correspondences, adding the
        untriangulated keypoints of usable images that a point reprojects to within the error."""
        self._sync()
        K = self.num_keypoints
        self._reset_counters()
        frontier, best = self._scratch("frontier", "uint", K), self._scratch("best", "uint", 3 * K)
        self._run(self.k.observedFlag, K, point_of=self.point_of, flag=frontier, count=K)
        total = 0
        for _ in range(COMPLETE_MAX_TRANSITIVITY):
            with self.commands.recording("sfm_complete"):
                self._fill(best, NONE, 3 * K)
                self._fill(self.counters, 0, 1, STEP)
                for p in range(3):
                    self._run(self.k.completeOffer, K, frontier=frontier, kp_xy=self.b["kp_xy"],
                              point_of=self.point_of, xyz=self.b["xyz"], best=best,
                              max_sq=scalar64(self.device, self.max_reprojection_error ** 2), phase=p, count=K,
                              **self._graph(), **self._cameras())
                self._run(self.k.completeAssign, K, best=best, point_of=self.point_of, frontier=frontier,
                          counters=self.counters, count=K)
            step = int(self._read_counters()[STEP])
            total += step
            if not step:
                break
        return total

    def _point_lists(self, n: int) -> tuple[spy.Buffer, spy.Buffer, spy.Buffer]:
        """Records the observations by point of points [0, n): (lengths, point_ptr, observed)."""
        K = self.num_keypoints
        length, cursor = self._scratch("length", "uint", n + 1), self._scratch("cursor", "uint", n)
        self._fill(length, 0, n + 1)
        self._fill(cursor, 0, n)
        self._run(self.k.pointCount, K, point_of=self.point_of, length=length, count=K)
        self._scan(n + 1, "length", "point_ptr", TOTAL_A)
        ptr, observed = self._scratch("point_ptr", "uint", n + 1), self._scratch("observed", "uint", K)
        self._run(self.k.pointFill, K, point_of=self.point_of, point_ptr=ptr, cursor=cursor, observed=observed, count=K)
        return length, ptr, observed

    def merge_tracks(self) -> int:
        """COLMAP's MergeAllTracks: points joined by a correspondence merge (track-length weighted)
        when all observations of both reproject within the error; each point merges once a wave."""
        self._sync()
        K = self.num_keypoints
        self._reset_counters()
        capacity = max(self.num_edges, 1)
        accepted = self.state.scratch_buffer("trk_accepted", "uint2").ensure(capacity)
        n = self.num_points
        with self.commands.recording("sfm_merge"):
            self._fill(self.b["chain"], 0, n)
            self._fill(self.b["active"], 1, n)
        for _ in range(MAX_WAVES):
            n = self.num_points
            room = n + n // 2 + 1
            self._reserve(room)
            first, partner = self._scratch("first", "uint", 2 * n), self._scratch("partner", "uint", n)
            new_id, next_active = self._scratch("new_id", "uint", n), self._scratch("next_active", "uint", room)
            flag = self._scratch("merge_flag", "uint", n)
            with self.commands.recording("sfm_merge"):
                for buffer, value, count in ((first, NONE, 2 * n), (partner, NONE, n), (new_id, NONE, n),
                                             (next_active, 0, room)):
                    self._fill(buffer, value, count)
                self._fill(self.counters, 0, 1, ACCEPTED)
                length, ptr, observed = self._point_lists(n)
                self._run(self.k.mergeCandidates, K, active=self.b["active"], corr_ptr=self.b["corr_ptr"],
                          corr_target=self.b["corr_target"], point_of=self.point_of, point_ptr=ptr,
                          observed=observed, length=length, kp_image=self.b["kp_image"], kp_xy=self.b["kp_xy"],
                          xyz=self.b["xyz"], accepted=accepted, first=first, counters=self.counters,
                          max_sq=scalar64(self.device, self.max_reprojection_error ** 2), capacity=capacity, count=K, **self._cameras())
                self._run(self.k.mergeFirst, capacity, accepted=accepted, first=first, counters=self.counters,
                          capacity=capacity)
                self._run(self.k.mergeChoose, capacity, accepted=accepted, first=first, partner=partner,
                          next_active=next_active, counters=self.counters, capacity=capacity)
                self._run(self.k.mergeFlag, n, partner=partner, flag=flag, count=n)
                self._scan(n, "merge_flag", "merge_rank", TOTAL_B)
                self._run(self.k.mergeApply, n, partner=partner, flag=flag,
                          rank=self._scratch("merge_rank", "uint", n), length=length, xyz=self.b["xyz"],
                          alive=self.b["alive"], chain=self.b["chain"], new_id=new_id, next_active=next_active,
                          base=n, count=n)
                self._run(self.k.relabel, K, new_id=new_id, point_of=self.point_of, count=K)
                self._run(self.k.copyUint, room, source=next_active, target=self.b["active"], count=room)
            chosen = int(self._read_counters()[TOTAL_B])
            self.num_points += chosen
            if not chosen:
                break
        with self.commands.recording("sfm_merge"):
            self._fill(self.counters, 0, 1, CHANGED)
            self._run(self.k.chainSum, self.num_points, chain=self.b["chain"], alive=self.b["alive"],
                      counters=self.counters, count=self.num_points)
        return int(self._read_counters()[CHANGED])

    def _mark(self, mode: int, max_sq: float = 0.0) -> None:
        n, K = self.num_points, self.num_keypoints
        length, num_bad = self._scratch("length", "uint", n + 1), self._scratch("num_bad", "uint", n)
        self._fill(length, 0, n)
        self._fill(num_bad, 0, n)
        self._run(self.k.markBad, K, point_of=self.point_of, kp_image=self.b["kp_image"], kp_xy=self.b["kp_xy"],
                  xyz=self.b["xyz"], bad=self._scratch("bad", "uint", K), length=length, num_bad=num_bad,
                  counters=self.counters, max_sq=scalar64(self.device, max_sq), mode=mode, count=K, **self._cameras())
        self._run(self.k.killPoints, n, length=length, num_bad=num_bad, alive=self.b["alive"],
                  counters=self.counters, mode=0 if mode == 0 else 1, count=n)
        self._run(self.k.removeObservations, K, alive=self.b["alive"], bad=self._scratch("bad", "uint", K),
                  point_of=self.point_of, counters=self.counters, use_bad=1, count_bad=1 if mode == 0 else 0, count=K)

    def filter_points(self, max_error: float | None = None, min_angle: float | None = None) -> int:
        """COLMAP's FilterAllPoints3D: observations beyond the reprojection error go (the whole
        point if at most one would be left), then points whose largest triangulation angle is
        below min_angle. Returns the number of removed observations."""
        self._sync()
        max_error = self.max_reprojection_error if max_error is None else max_error
        min_angle = self.min_triangulation_angle if min_angle is None else min_angle
        n, K = self.num_points, self.num_keypoints
        self._reset_counters()
        with self.commands.recording("sfm_filter"):
            self._mark(0, max_error ** 2)
            _, ptr, observed = self._point_lists(n)
            self._run(self.k.angleKill, n, point_ptr=ptr, observed=observed, kp_image=self.b["kp_image"],
                      poses=self.b["poses64"], xyz=self.b["xyz"], alive=self.b["alive"], counters=self.counters,
                      cos2_min=scalar64(self.device, math.cos(min_angle) ** 2), count=n)
            self._run(self.k.removeObservations, K, alive=self.b["alive"], bad=self._scratch("bad", "uint", K),
                      point_of=self.point_of, counters=self.counters, use_bad=0, count_bad=0, count=K)
        return int(self._read_counters()[CHANGED])

    def filter_negative_depth(self) -> int:
        """COLMAP's FilterObservationsWithNegativeDepth; returns the number of observations behind
        their camera."""
        self._sync()
        self._reset_counters()
        with self.commands.recording("sfm_negative_depth"):
            self._mark(1)
        return int(self._read_counters()[CHANGED])

    def remove_dead(self) -> None:
        """Delete points with fewer than two observations."""
        n, K = self.num_points, self.num_keypoints
        with self.commands.recording("sfm_remove_dead"):
            length = self._scratch("length", "uint", n + 1)
            self._fill(length, 0, n)
            self._run(self.k.pointCount, K, point_of=self.point_of, length=length, count=K)
            self._run(self.k.killPoints, n, length=length, num_bad=length, alive=self.b["alive"],
                      counters=self.counters, mode=2, count=n)
            self._run(self.k.removeObservations, K, alive=self.b["alive"], bad=length, point_of=self.point_of,
                      counters=self.counters, use_bad=0, count_bad=0, count=K)

    def compact(self) -> None:
        """Drop dead points and renumber the live ones in order."""
        n, K = self.num_points, self.num_keypoints
        if not n:
            return
        new_id = self._scratch("new_id", "uint", n)
        target = self.state.scratch_buffer("trk_xyz_next", "double")
        target.ensure(3 * self.capacity)
        with self.commands.recording("sfm_compact"):
            self._run(self.k.copyUint, n, source=self.b["alive"], target=self._scratch("alive_copy", "uint", n), count=n)
            self._scan(n, "alive_copy", "alive_rank", TOTAL_A)
            self._run(self.k.compactPoints, n, alive=self.b["alive"], rank=self._scratch("alive_rank", "uint", n),
                      xyz=self.b["xyz"], next_xyz=target, new_id=new_id, count=n)
            self._run(self.k.relabel, K, new_id=new_id, point_of=self.point_of, count=K)
        live = int(self._read_counters()[TOTAL_A])
        self.b["xyz"], self.state.scratch["trk_xyz_next"] = target, self.b["xyz"]
        with self.commands.recording("sfm_compact"):
            self._fill(self.b["alive"], 1, live)
            self._fill(self.b["alive"], 0, n - live, live)
        self.num_points = live

    # Host access ---------------------------------------------------------------------------------

    def load(self, point_of: np.ndarray, xyz: np.ndarray, alive: np.ndarray | None = None) -> None:
        """Set the points (P, 3) and the point of every keypoint (-1: none)."""
        xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
        alive = np.ones(len(xyz), bool) if alive is None else np.asarray(alive, bool)
        self.num_points = 0
        self._reserve(len(xyz))
        self.num_points = len(xyz)
        self.point_of.write(np.asarray(point_of, np.int32))
        if len(xyz):
            pad = np.zeros(3 * self.capacity)
            pad[:xyz.size] = xyz.reshape(-1)
            self.b["xyz"].write(pad)
            flags = np.zeros(self.capacity, np.uint32)
            flags[:len(alive)] = alive
            self.b["alive"].write(flags)

    def read(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """point_of (K,), xyz (P, 3) and alive (P,) from the GPU."""
        self._wait()
        n = self.num_points
        point_of = self.point_of.read(np.int32, self.num_keypoints).astype(np.int64)
        xyz = self.b["xyz"].read(np.float64, 3 * n).reshape(n, 3)
        alive = self.b["alive"].read(np.uint32, n).astype(bool)
        return point_of, xyz, alive

    def observations(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Observed keypoints sorted by point, their points, and the CSR pointer over points."""
        point_of = self.read()[0]
        keypoints = np.flatnonzero(point_of >= 0)
        points = point_of[keypoints]
        order = np.argsort(points, kind="stable")
        keypoints, points = keypoints[order], points[order]
        return keypoints, points, np.searchsorted(points, np.arange(self.num_points + 1))

    def export_points(self, ids: np.ndarray) -> None:
        """Points ``ids`` become the state's points (float pairs about its origin), on the GPU."""
        s, n = self.state, len(ids)
        s.num_points = n
        self._static("point_ids", "uint", np.asarray(ids, np.uint32))
        self._static("origin", "double", s.origin)
        s._points.ensure(6 * n)
        self._run(self.k.exportPoints, n, xyz=self.b["xyz"], ids=self.b["point_ids"], origin=self.b["origin"],
                  points=s._points, count=n)

    def import_points(self) -> None:
        """The state's points back into the points of the last ``export_points``."""
        n = self.state.num_points
        self._run(self.k.importPoints, n, points=self.state._points, ids=self.b["point_ids"],
                  origin=self.b["origin"], xyz=self.b["xyz"], count=n)

    def read_point_of(self) -> np.ndarray:
        self._wait()
        return self.point_of.read(np.int32, self.num_keypoints).astype(np.int64)

    def num_observations(self) -> int:
        return int((self.read_point_of() >= 0).sum())

    def live_points(self) -> int:
        self._wait()
        return int(self.b["alive"].read(np.uint32, self.num_points).sum()) if self.num_points else 0

    def kill_short(self, min_length: int) -> None:
        """Delete the points with fewer than ``min_length`` observations."""
        point_of, xyz, alive = self.read()
        observed = point_of >= 0
        short = np.bincount(point_of[observed], minlength=len(xyz)) < min_length
        point_of[observed & short[np.maximum(point_of, 0)]] = -1
        self.load(point_of, xyz, alive & ~short)

    def max_track_angle(self) -> np.ndarray:
        """Largest triangulation angle per point (float precision), as Keystone's max_track_angle."""
        self._sync()
        n = self.num_points
        angle = self.state.scratch_buffer("trk_angle", "float")
        angle.ensure(n)
        with self.commands.recording("sfm_angle"):
            _, ptr, observed = self._point_lists(n)
            self._run(self.k.trackAngle, n, point_ptr=ptr, observed=observed, kp_image=self.b["kp_image"],
                      poses=self.b["poses64"], xyz=self.b["xyz"], angle=angle, count=n)
        self._wait()
        return angle.read(np.float32, n).astype(np.float64)

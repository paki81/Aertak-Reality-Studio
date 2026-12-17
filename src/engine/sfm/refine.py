"""Keystone's refinement rounds (keystone_sfm.gpu.refinement, MIT) on ``engine.sfm``.

Per round: triangulate all registered images, then COLMAP's IterativeGlobalRefinement (track
completion and merging, re-triangulation, then up to num_inner_iterations times: bundle
adjustment, completion and merging, filtering, until fewer than min_observation_change of the
observations change). Points are kept between rounds. Connected components are refined
together, each with its own gauge; cameras shared by several components are refined once per
round over all of them.

The points live in ``Tracks`` (double, world); each bundle adjustment takes the observed ones into
the ``SceneState`` and gives them back on the GPU. Not ported: the registration of images
without a pose (Aertak's surveys start every photo from its GPS and gimbal)."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from engine.sfm import bundle
from engine.sfm.reference import bogus_cameras, model_info
from engine.sfm.survey import similarity
from engine.sfm.tracks import Tracks

LOGGER = logging.getLogger(__name__)
SETTLED = 1e-3  # of the cameras' typical distance from their middle


@dataclass
class Options:
    """keystone_sfm's RefinementOptions as the rounds use them (angles in degrees)."""
    num_rounds: int = 2
    num_inner_iterations: int = 3
    min_observation_change: float = 1e-3
    ba_max_iterations: int = 50
    ba_function_tolerance: float = 1e-4
    max_angle_error: float = 2.0
    min_triangulation_angle: float = 1.5
    max_reprojection_error: float = 4.0
    extra_rounds: int = 0  # Up to so many more while the last one still moved a camera by SETTLED.
    direct_max: int = bundle.MAX_DENSE  # Larger reduced systems take the implicit conjugate gradients.
    cg_max_iterations: int = 200  # Their stopping rule: Keystone's (Ceres') defaults.
    eta: float = 0.1


def free_indices(model: str, focal: bool, principal: bool, extra: bool, limit: int | None = None) -> list[int]:
    """Parameter indices refined with these options (Keystone's CameraModel.free_indices), below
    ``limit`` if given."""
    info = model_info(model)
    nf = info.num_focal
    free = (list(range(nf)) if focal else []) + ([nf, nf + 1] if principal else []) \
        + (list(range(nf + 2, info.num_params)) if extra else [])
    return sorted(i for i in free if limit is None or i < limit)


def components(num_images: int, pair_images: np.ndarray) -> np.ndarray:
    """Connected component per image over the verified pairs; -1 without a verified pair."""
    pairs = np.asarray(pair_images, np.int64).reshape(-1, 2)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(num_images, num_images))
    labels = connected_components(graph, directed=False)[1]
    in_pair = np.zeros(num_images, bool)
    in_pair[pairs.ravel()] = True
    return np.where(in_pair, labels, -1)


def moved(before: np.ndarray, after: np.ndarray) -> float:
    """How far the camera that moved most went, beyond a common similarity (which no photo sees),
    as a share of the cameras' typical distance from their middle."""
    if len(after) < 4:
        return 0.0
    scale, turn, shift, _ = similarity(before, after)
    spread = np.median(np.linalg.norm(after - np.median(after, 0), axis=1))
    return float(np.linalg.norm(scale * before @ turn.T + shift - after, axis=1).max() / max(spread, 1e-12))


class Refinement:
    """The rounds over one ``Tracks``: ``free`` the refined intrinsics (Keystone's free_indices)."""

    def __init__(self, tracks: Tracks, options: Options) -> None:
        self.tracks, self.state, self.options = tracks, tracks.state, options
        self.component = components(tracks.num_images, tracks.pair_images)
        self.known = np.zeros(len(self.state.params), bool)  # Cameras with nothing to refine: panoramas.
        if tracks.face_of is not None:
            cubes = np.zeros(tracks.num_images, bool)
            cubes[tracks.view_image[tracks.view_face > 0]] = True
            self.known[self.state.image_camera[cubes]] = True
        self.bundles: list[dict] = []
        self.moves: list[float] = []  # Per round, see moved().

    # Helpers -----------------------------------------------------------------------------------

    def observed_images(self, point_of: np.ndarray | None = None) -> np.ndarray:
        if point_of is None:
            point_of = self.tracks.read_point_of()
        observed = np.zeros(self.tracks.num_images, bool)
        observed[self.tracks.image_of[point_of >= 0]] = True
        return observed

    def global_gauge(self, observed: np.ndarray):
        """COLMAP's TWO_CAMS_FROM_WORLD gauge per component: the first parameterized image is
        constant, and the largest baseline coordinate of the next image with a baseline is fixed."""
        s = self.state
        constant = np.zeros(self.tracks.num_images, bool)
        fixed = []
        for label in np.unique(self.component[observed]):
            images = np.flatnonzero(observed & (self.component == label))
            if len(images) < 2:
                continue
            first = images[0]
            constant[first] = True
            for image in images[1:]:
                baseline = s.translations[first] - s.rotations[first] @ s.rotations[image].T @ s.translations[image]
                if np.abs(baseline).max() > 1e-9:
                    fixed.append((int(image), int(np.abs(baseline).argmax())))
                    break
        return constant, fixed

    def bundle_adjust(self, free, constant_pose, fixed=(), constant_camera=None, point_of=None) -> dict:
        """engine.sfm.bundle_adjust over the observed points of the tracks."""
        t, s, o = self.tracks, self.state, self.options
        if point_of is None:
            point_of = t.read_point_of()
        keypoints = np.flatnonzero(point_of >= 0)
        points = point_of[keypoints]
        order = np.argsort(points, kind="stable")
        keypoints, points = keypoints[order], points[order]
        ids, index = np.unique(points, return_inverse=True)
        if not len(ids):
            return dict(iterations=0, initial_cost=0.0, final_cost=0.0)
        s.set_observations(t.image_of[keypoints], index, t.xy[keypoints],
                           None if t.face_of is None else t.face_of[keypoints])
        t.export_points(ids)
        summary = bundle.bundle_adjust(s, free, constant_pose, fixed, constant_camera,
                                       max_iterations=o.ba_max_iterations, function_tolerance=o.ba_function_tolerance,
                                       direct_max=o.direct_max, cg_max_iterations=o.cg_max_iterations, eta=o.eta)
        t.import_points()
        self.bundles.append(summary)
        return summary

    # Keystone's steps ----------------------------------------------------------------------------

    def adjust_global_bundle(self, free, constant_camera) -> None:
        """COLMAP's AdjustGlobalBundle: remove observations behind their camera, then bundle adjustment."""
        t = self.tracks
        t.filter_negative_depth()
        t.remove_dead()
        point_of = t.read_point_of()
        observed = self.observed_images(point_of)
        if observed.sum() < 2:
            return
        constant, fixed = self.global_gauge(observed)
        self.bundle_adjust(free, constant, fixed, constant_camera, point_of)

    def iterative_global_refinement(self, free, constant_camera) -> None:
        t, o = self.tracks, self.options
        t.complete_tracks()
        t.merge_tracks()
        t.retriangulate()
        for _ in range(o.num_inner_iterations):
            num_observations = t.num_observations()
            self.adjust_global_bundle(free, constant_camera)
            changed = t.complete_tracks()
            changed += t.merge_tracks()
            changed += t.filter_points()
            t.compact()
            if num_observations == 0 or changed / num_observations < o.min_observation_change:
                break

    def refine_shared_intrinsics(self, free) -> None:
        """One bundle adjustment over all components for cameras that several components share;
        the first two images with points of each component stay fixed."""
        point_of = self.tracks.read_point_of()
        observed = self.observed_images(point_of)
        constant = np.zeros(self.tracks.num_images, bool)
        for label in np.unique(self.component[observed]):
            constant[np.flatnonzero(observed & (self.component == label))[:2]] = True
        self.bundle_adjust(free, constant, constant_camera=self.known, point_of=point_of)
        self.tracks.filter_points()
        self.tracks.compact()

    def centres(self) -> np.ndarray:
        return -np.einsum("nji,nj->ni", self.state.rotations, self.state.translations)

    def run(self, free) -> bool:
        """Refine the cameras in place over num_rounds rounds, and up to extra_rounds more while
        cameras still move; ``free``: the refined intrinsics. Returns whether any 3D points remain."""
        t, s, o = self.tracks, self.state, self.options
        labels = self.component
        shared = False
        if len(free):
            cameras_of = {}
            for camera, label in zip(s.image_camera.tolist(), labels.tolist()):
                if label >= 0 and not self.known[camera]:
                    cameras_of.setdefault(camera, set()).add(label)
            shared = any(len(c) > 1 for c in cameras_of.values())
        inner_free = [] if shared else list(free)
        constant_camera = self.known
        registered = np.isfinite(s.rotations).all((1, 2)) & np.isfinite(s.translations).all(1)
        if not registered.all():
            raise NotImplementedError("registering images without a pose")
        for round_index in range(o.num_rounds + o.extra_rounds):
            before = self.centres()
            with_camera = np.zeros(int(labels.max(initial=-1)) + 2, bool)
            with_camera[labels[registered] + 1] = True
            active = with_camera[labels + 1] & (labels >= 0)
            t.triangulate_images(active & registered)
            if t.num_points:
                self.iterative_global_refinement(inner_free, constant_camera)
            if shared:
                self.refine_shared_intrinsics(list(free))
            self.moves.append(max((moved(before[labels == k], self.centres()[labels == k])
                                   for k in np.unique(labels[active])), default=0.0))
            LOGGER.info("Round %d/%d: %d points, cameras moved up to %.1e", round_index + 1, o.num_rounds,
                        t.num_points, self.moves[-1])
            if round_index + 1 >= o.num_rounds and self.moves[-1] < SETTLED:
                break
        return t.live_points() > 0


def configure(tracks: Tracks, options: Options) -> None:
    """The triangulation thresholds of ``options`` on ``tracks``."""
    tracks.max_angle_error = math.radians(options.max_angle_error)
    tracks.min_triangulation_angle = math.radians(options.min_triangulation_angle)
    tracks.max_reprojection_error = options.max_reprojection_error


def refine(tracks: Tracks, focal: bool, principal: bool, extra: bool, options: Options,
           limit: int | None = None) -> bool:
    """keystone_sfm.gpu.refinement.refine on ``tracks``: focal, principal, extra say which
    intrinsics are refined (indices below ``limit``). Returns whether any 3D points remain."""
    configure(tracks, options)
    free = free_indices(tracks.state.model, focal, principal, extra, limit)
    return Refinement(tracks, options).run(free)


def squared_errors(tracks: Tracks, keypoints: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """COLMAP's squared reprojection errors in pixels (inf where the point is behind)."""
    from engine.sfm.reference import project
    s = tracks.state
    images, views = tracks.image_of[keypoints], tracks.view_of[keypoints]
    rotations, translations = tracks.view_poses()
    camera = np.einsum("nij,nj->ni", rotations[views], xyz) + translations[views]
    pixels, valid = project(s.model, s.params[s.image_camera[images]], camera)[:2]
    errors = ((pixels - tracks.xy[keypoints]) ** 2).sum(1)
    return np.where(valid, errors, np.inf)


def bogus_images(tracks: Tracks) -> np.ndarray:
    s = tracks.state
    widths, heights = tracks._camera_sizes()
    return bogus_cameras(s.model, s.params, widths, heights)[s.image_camera]

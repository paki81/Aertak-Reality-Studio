"""Scene state of the GPU refinement: cameras, poses, points and observations in GPU buffers,
and the reprojection residuals and Jacobians of ``shaders/sfm/camera.slang``.

The GPU works in float32 relative to ``origin`` (the mean camera centre by default): rotations
as matrices, camera centres and points as float pairs (hi + lo), so that a point minus a centre
keeps float32 precision however far the scene lies from the origin. Translations are those of
cam_from_world about the origin: t_local = t + R origin. ``world_rotation_jacobian`` turns the
rotation columns back into Keystone's, about the world origin."""
from __future__ import annotations

import numpy as np
import slangpy as spy

from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.sfm.precision import device_fp64, pack64, unpack64
from engine.sfm.reference import model_info, skew

PARAM_STRIDE = 12
POSE_STRIDE = 16
POINT_STRIDE = 6
GROUP = 128
_USAGE = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
_SHADER = "sfm/camera.slang"


def split(values: np.ndarray) -> np.ndarray:
    """(n, 3) float64 as (n, 6) float32 hi, lo with hi + lo ~ values."""
    hi = values.astype(np.float32)
    lo = (values - hi).astype(np.float32)
    return np.concatenate([hi, lo], 1)


def world_rotation_jacobian(j_camera: np.ndarray, rotations: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """``j_camera`` (O, 2, 6 + P) with its rotation columns about the world origin instead of
    ``origin``; ``rotations`` (O, 3, 3) of each observation's image."""
    out = j_camera.copy()
    lever = skew(rotations @ np.asarray(origin, dtype=np.float64))
    out[:, :, :3] -= j_camera[:, :, 3:6] @ lever
    return out


class _Buffer:
    """A growable structured buffer of ``dtype`` elements ("float", "uint" or "float2")."""

    def __init__(self, device: spy.Device, dtype: str, runtime: GpuRuntime | None = None) -> None:
        """``runtime``: the device's, to read small parts through a staging buffer."""
        self.device, self.dtype, self.runtime = device, dtype, runtime
        self.buffer: spy.Tensor | None = None
        # "double" data crosses the host boundary as fp64 bits where the device has fp64,
        # hi/lo float pairs where it does not (SFM_DF64); 8 bytes per element either way.
        self.emulated64 = dtype == "double" and not device_fp64(device)

    def ensure(self, count: int) -> spy.Buffer:
        if self.buffer is None or self.buffer.shape[0] < max(count, 1):
            self.buffer = spy.Tensor.empty(device=self.device, dtype=self.dtype, shape=(max(count, 1),),
                                       usage=_USAGE)
        return self.buffer.storage

    def write(self, data: np.ndarray) -> spy.Buffer:
        data = pack64(data) if self.emulated64 else np.ascontiguousarray(data)
        storage = self.ensure(len(data))
        if len(data):
            storage.copy_from_numpy(data)
        return storage

    def read(self, numpy_dtype, size: int) -> np.ndarray:
        """The first ``size`` elements; a small part goes through a staging buffer, as the
        runtime reads whole buffers."""
        nbytes = int(size) * np.dtype(numpy_dtype).itemsize
        storage = self.buffer.storage
        if nbytes == 0:
            return np.zeros(0, numpy_dtype)
        if self.runtime is None or 4 * nbytes >= storage.size:
            out = storage.to_numpy().view(numpy_dtype)[:size].copy()
            return unpack64(out) if self.emulated64 and np.dtype(numpy_dtype) == np.float64 else out
        capacity = 1 << (nbytes - 1).bit_length()
        stage = getattr(self, "_stage", None)
        if stage is None or stage.size < capacity:
            stage = self._stage = self.device.create_buffer(size=capacity, usage=_USAGE)
        batch = self.runtime.command_batch("sfm_read")
        batch.encoder.copy_buffer(stage, 0, storage, 0, nbytes)
        self.runtime.wait_for_submit(self.runtime.submit(batch))
        out = stage.to_numpy().view(np.uint8)[:nbytes].view(numpy_dtype).copy()
        return unpack64(out) if self.emulated64 and np.dtype(numpy_dtype) == np.float64 else out

    @property
    def storage(self) -> spy.Buffer:
        return self.buffer.storage


class CameraKernels(ComputePass):
    KERNELS = {
        "residuals": (_SHADER, "residuals"),
        "jacobians": (_SHADER, "jacobians"),
        "project": (_SHADER, "projectPoints"),
        "unproject": (_SHADER, "unprojectPixels"),
    }


class SceneState:
    """Cameras of one model (``params`` (C, P) in COLMAP's order), images with their camera and
    cam_from_world pose, 3D points, and observations (image, point, pixel)."""

    def __init__(self, device: spy.Device, model: str, params: np.ndarray, image_camera: np.ndarray,
                 rotations: np.ndarray, translations: np.ndarray, points: np.ndarray,
                 obs_image: np.ndarray, obs_point: np.ndarray, obs_xy: np.ndarray,
                 origin: np.ndarray | None = None, *, commands: CommandRecorder | None = None,
                 kernels: KernelLibrary | None = None) -> None:
        self.device = device
        self.commands = commands if commands is not None else CommandRecorder(GpuRuntime(device))
        self.kernels_library = kernels if kernels is not None else KernelLibrary(device)
        self.kernels = CameraKernels(self.commands, self.kernels_library)
        self._params = _Buffer(device, "float", self.commands.runtime)
        self._poses = _Buffer(device, "float", self.commands.runtime)
        self._points = _Buffer(device, "float", self.commands.runtime)
        self._image_camera = _Buffer(device, "uint", self.commands.runtime)
        self._obs_index = _Buffer(device, "uint", self.commands.runtime)
        self._obs_xy = _Buffer(device, "float2", self.commands.runtime)
        self._obs_face = _Buffer(device, "uint", self.commands.runtime)
        self._residual = _Buffer(device, "float2", self.commands.runtime)
        self._valid = _Buffer(device, "uint", self.commands.runtime)
        self._j_camera = _Buffer(device, "float", self.commands.runtime)
        self._j_point = _Buffer(device, "float", self.commands.runtime)
        self.scratch: dict[str, _Buffer] = {}
        self.reset(model, params, image_camera, rotations, translations, origin)
        self.set_points(points)
        self.set_observations(obs_image, obs_point, obs_xy)

    def reset(self, model: str, params: np.ndarray, image_camera: np.ndarray, rotations: np.ndarray,
              translations: np.ndarray, origin: np.ndarray | None = None) -> None:
        """Another scene in the same buffers (no points or observations yet): repeated scenes
        then skip the allocations of a new state."""
        self.model, self.info = model, model_info(model)
        rotations = np.asarray(rotations, dtype=np.float64)
        translations = np.asarray(translations, dtype=np.float64)
        if origin is None:
            centres = -np.einsum("nji,nj->ni", rotations, translations)
            finite = np.isfinite(centres).all(1)
            origin = centres[finite].mean(0) if finite.any() else np.zeros(3)
        self.origin = np.asarray(origin, dtype=np.float64)
        self.set_params(params)
        self.set_poses(rotations, translations)
        self.image_camera = np.asarray(image_camera, dtype=np.int64)
        self._image_camera.write(self.image_camera.astype(np.uint32))
        self.num_points = self.num_observations = 0

    def scratch_buffer(self, name: str, dtype: str) -> _Buffer:
        """A working buffer kept with the state, so repeated solvers reuse their allocations."""
        buffer = self.scratch.get(name)
        if buffer is None or buffer.dtype != dtype:
            buffer = self.scratch[name] = _Buffer(self.device, dtype, self.commands.runtime)
        return buffer

    @property
    def num_params(self) -> int:
        return self.info.num_params

    def set_params(self, params: np.ndarray) -> None:
        params = np.asarray(params, dtype=np.float64).reshape(-1, self.num_params)
        self.params = params.copy()
        packed = np.zeros((len(params), PARAM_STRIDE), dtype=np.float32)
        packed[:, :self.num_params] = params
        self._params.write(packed.reshape(-1))

    def set_poses(self, rotations: np.ndarray, translations: np.ndarray) -> None:
        """cam_from_world (R (N, 3, 3), t (N, 3)) in world coordinates."""
        rotations = np.asarray(rotations, dtype=np.float64)
        translations = np.asarray(translations, dtype=np.float64)
        self.rotations, self.translations = rotations.copy(), translations.copy()
        centres = -np.einsum("nji,nj->ni", rotations, translations)
        packed = np.zeros((len(rotations), POSE_STRIDE), dtype=np.float32)
        packed[:, :9] = rotations.reshape(-1, 9)
        packed[:, 9:15] = split(centres - self.origin)
        self.num_images = len(rotations)
        self._poses.write(packed.reshape(-1))

    def set_points(self, points: np.ndarray) -> None:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        self.num_points = len(points)
        self._points.write(split(points - self.origin).reshape(-1))

    def read_points(self) -> np.ndarray:
        """The points (n, 3) in world coordinates, from the GPU."""
        pairs = self._points.read(np.float32, 6 * self.num_points).reshape(-1, 6).astype(np.float64)
        return pairs[:, :3] + pairs[:, 3:] + self.origin

    def set_observations(self, obs_image: np.ndarray, obs_point: np.ndarray, obs_xy: np.ndarray,
                         obs_face: np.ndarray | None = None) -> None:
        """``obs_face``: the face of each observation (:mod:`engine.sfm.cube`), in scenes with panoramas."""
        self.obs_image = np.asarray(obs_image, dtype=np.int64)
        self.obs_point = np.asarray(obs_point, dtype=np.int64)
        self.obs_xy = np.asarray(obs_xy, dtype=np.float64)
        index = np.stack([self.obs_image, self.obs_point], 1).astype(np.uint32)
        self.num_observations = len(index)
        self._obs_index.write(index.reshape(-1))
        self._obs_xy.write(np.asarray(obs_xy, dtype=np.float32).reshape(-1, 2))
        self.faces = 0 if obs_face is None else 1
        self._obs_face.write(np.zeros(1, np.uint32) if obs_face is None else np.asarray(obs_face, np.uint32))

    def _scene(self) -> dict:
        return dict(params=self._params.storage, poses=self._poses.storage, points=self._points.storage,
                    obs_index=self._obs_index.storage, obs_xy=self._obs_xy.storage,
                    obs_face=self._obs_face.storage, faces=self.faces,
                    image_camera=self._image_camera.storage, model=self.info.id,
                    count=self.num_observations)

    def _threads(self, count: int) -> list[int]:
        return [max(1, -(-count // GROUP)) * GROUP, 1, 1]

    def _finish(self) -> None:
        self.commands.runtime.wait_for_submit(self.commands.last_submit_id)

    def record_residuals(self) -> None:
        n = self.num_observations
        self._residual.ensure(n)
        self._valid.ensure(n)
        self.kernels._dispatch(self.kernels._k.residuals, "sfm_residuals", thread_count=self._threads(n),
                               residual=self._residual.storage, valid=self._valid.storage, **self._scene())

    def record_jacobians(self) -> None:
        n = self.num_observations
        self._residual.ensure(n)
        self._valid.ensure(n)
        self._j_camera.ensure(n * 2 * (6 + self.num_params))
        self._j_point.ensure(n * 6)
        self.kernels._dispatch(self.kernels._k.jacobians, "sfm_jacobians", thread_count=self._threads(n),
                               residual=self._residual.storage, valid=self._valid.storage,
                               j_camera=self._j_camera.storage, j_point=self._j_point.storage, **self._scene())

    def residuals(self) -> tuple[np.ndarray, np.ndarray]:
        """Projected minus observed pixels (O, 2), zero where the point is behind the camera, and
        valid (O,)."""
        self.record_residuals()
        self._finish()
        n = self.num_observations
        return (self._residual.read(np.float32, 2 * n).reshape(n, 2),
                self._valid.read(np.uint32, n).astype(bool))

    def jacobians(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Residuals, valid, d residual / (w, t_local, params) (O, 2, 6 + P) and d residual / point
        (O, 2, 3)."""
        self.record_jacobians()
        self._finish()
        n, width = self.num_observations, 6 + self.num_params
        return (self._residual.read(np.float32, 2 * n).reshape(n, 2),
                self._valid.read(np.uint32, n).astype(bool),
                self._j_camera.read(np.float32, n * 2 * width).reshape(n, 2, width),
                self._j_point.read(np.float32, n * 6).reshape(n, 2, 3))

    def project(self, camera_points: np.ndarray, cameras: np.ndarray):
        """Pixels (n, 2), valid (n,), d pixel / d point (n, 2, 3), d pixel / d params (n, 2, P) of
        camera-frame points of ``cameras``."""
        n, p = len(camera_points), self.num_params
        points = _Buffer(self.device, "float", self.commands.runtime)
        points.write(np.asarray(camera_points, dtype=np.float32).reshape(-1))
        camera = _Buffer(self.device, "uint", self.commands.runtime)
        camera.write(np.asarray(cameras, dtype=np.uint32))
        pixels, valid = _Buffer(self.device, "float2", self.commands.runtime), _Buffer(self.device, "uint", self.commands.runtime)
        d_point, d_params = _Buffer(self.device, "float", self.commands.runtime), _Buffer(self.device, "float", self.commands.runtime)
        pixels.ensure(n), valid.ensure(n), d_point.ensure(n * 6), d_params.ensure(n * 2 * p)
        self.kernels._dispatch(self.kernels._k.project, "sfm_project", thread_count=self._threads(n),
                               params=self._params.storage, camera_points=points.storage, camera=camera.storage,
                               pixels=pixels.storage, valid=valid.storage, d_point=d_point.storage,
                               d_params=d_params.storage, model=self.info.id, count=n)
        self._finish()
        return (pixels.read(np.float32, 2 * n).reshape(n, 2), valid.read(np.uint32, n).astype(bool),
                d_point.read(np.float32, 6 * n).reshape(n, 2, 3), d_params.read(np.float32, 2 * n * p).reshape(n, 2, p))

    def unproject(self, pixels: np.ndarray, cameras: np.ndarray):
        """Normalized camera coordinates (n, 2) of ``pixels`` and valid (n,)."""
        n = len(pixels)
        source = _Buffer(self.device, "float2", self.commands.runtime)
        source.write(np.asarray(pixels, dtype=np.float32).reshape(-1, 2))
        camera = _Buffer(self.device, "uint", self.commands.runtime)
        camera.write(np.asarray(cameras, dtype=np.uint32))
        normalized, valid = _Buffer(self.device, "float2", self.commands.runtime), _Buffer(self.device, "uint", self.commands.runtime)
        normalized.ensure(n), valid.ensure(n)
        self.kernels._dispatch(self.kernels._k.unproject, "sfm_unproject", thread_count=self._threads(n),
                               params=self._params.storage, pixels=source.storage, camera=camera.storage,
                               normalized=normalized.storage, valid=valid.storage, model=self.info.id, count=n)
        self._finish()
        return normalized.read(np.float32, 2 * n).reshape(n, 2), valid.read(np.uint32, n).astype(bool)

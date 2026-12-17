# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""COLMAP's image_undistorter (COLMAP output, no blank pixels): every camera becomes the PINHOLE
camera COLMAP computes, each photo is warped to it with bilinear sampling, and the model is
written with the new cameras. A panorama becomes the six faces of its cube, each a photo of its own
at the same place, cut from the original so that none of its sharpness is lost.

The warp is one remap table per camera, applied by OpenCV in threads: the photos' JPEG decoding
and encoding is CPU work either way, and a GPU warp would add a full readback per photo."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from engine.sfm import cube
from engine.sfm import reference as ref
from engine.sfm.cutting import Cut, cut_all
from engine.survey import colmap_io as io

MODEL_NAMES = {0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL", 3: "RADIAL", 4: "OPENCV",
               6: "FULL_OPENCV"}
PINHOLE = 1
JPEG_QUALITY = 98  # COLMAP's quantisation tables (4:2:0).
THREADS = 8


@dataclass
class Pinhole:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def rescale(self, width: int, height: int) -> "Pinhole":
        """COLMAP's Camera::Rescale to this size."""
        sx, sy = width / self.width, height / self.height
        return Pinhole(width, height, self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy)


def _focal_centre(model: str, params: np.ndarray) -> tuple[float, float, float, float]:
    f, c, _ = ref.full_params(model, np.asarray(params, float)[None])
    return float(f[0, 0]), float(f[0, 1]), float(c[0, 0]), float(c[0, 1])


def undistorted_camera(model: str, params, width: int, height: int, max_size: int = 0,
                       min_scale: float = 0.2, max_scale: float = 2.0) -> Pinhole:
    """COLMAP's UndistortCamera with blank_pixels 0: the largest view with no blank pixels."""
    fx, fy, cx, cy = _focal_centre(model, params)
    cam = Pinhole(width, height, fx, fy, cx, cy)
    if model not in ("SIMPLE_PINHOLE", "PINHOLE"):
        ys, xs = np.arange(height) + 0.5, np.arange(width) + 0.5

        def undistorted(pixels):
            normalised, _ = ref.undistort(model, np.repeat(np.asarray(params, float)[None], len(pixels), 0), pixels)
            return normalised * [fx, fy] + [cx, cy]

        left = undistorted(np.column_stack([np.full(height, 0.5), ys]))[:, 0]
        right = undistorted(np.column_stack([np.full(height, width - 0.5), ys]))[:, 0]
        top = undistorted(np.column_stack([xs, np.full(width, 0.5)]))[:, 1]
        bottom = undistorted(np.column_stack([xs, np.full(width, height - 0.5)]))[:, 1]
        max_scale_x = max(cx / (cx - left.max()), (width - 0.5 - cx) / (right.min() - cx))
        max_scale_y = max(cy / (cy - top.max()), (height - 0.5 - cy) / (bottom.min() - cy))
        scale_x = float(np.clip(1.0 / max_scale_x, min_scale, max_scale))
        scale_y = float(np.clip(1.0 / max_scale_y, min_scale, max_scale))
        w, h = int(max(1.0, scale_x * width)), int(max(1.0, scale_y * height))
        cam = Pinhole(w, h, fx, fy, cx * w / width, cy * h / height)
    if max_size > 0:
        scale = min(max_size / cam.width, max_size / cam.height)
        if scale < 1.0:
            cam = cam.rescale(round(scale * cam.width), round(scale * cam.height))
    return cam


def remap_table(model: str, params, target: Pinhole) -> tuple[np.ndarray, np.ndarray]:
    """Where each pixel of ``target`` samples the photo (OpenCV's pixel-centre convention)."""
    f, c, k = (a[0] for a in ref.full_params(model, np.asarray(params, float)[None]))
    u = ((np.arange(target.width) + 0.5 - target.cx) / target.fx)[None, :]
    v = ((np.arange(target.height) + 0.5 - target.cy) / target.fy)[:, None]
    k1, k2, p1, p2, k3, k4, k5, k6 = k
    r2 = u * u + v * v
    radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
    x = u * radial + 2 * p1 * u * v + p2 * (r2 + 2 * u * u)
    y = v * radial + 2 * p2 * u * v + p1 * (r2 + 2 * v * v)
    return (f[0] * x + c[0] - 0.5).astype(np.float32), (f[1] * y + c[1] - 0.5).astype(np.float32)


def _into_faces(model: io.Model, cameras: set[int]) -> io.Model:
    """``model`` with every photo of these cameras replaced by its six faces."""
    rows = [(i, k) for i, c in enumerate(model.camera_ids)
            for k in (range(len(cube.FACES)) if c in cameras else (None,))]
    photo = np.array([i for i, _ in rows])
    turn = np.array([np.eye(3) if k is None else cube.ROTATIONS[k] for _, k in rows])
    return io.Model(names=[model.names[i] if k is None else cube.face_name(model.names[i], k) for i, k in rows],
                    image_ids=list(range(1, len(rows) + 1)), camera_ids=[model.camera_ids[i] for i in photo],
                    rotations=turn @ model.rotations[photo], centres=model.centres[photo],
                    points=model.points, colours=model.colours, cameras_bin=model.cameras_bin)


def undistort_model(model_dir: Path, images: Path, out: Path, max_size: int,
                    progress: Callable[[int, int], None] = lambda done, total: None,
                    stopped: Callable[[], bool] = lambda: False,
                    originals: dict[str, Path] | None = None, gpu=None,
                    say: Callable[[str], None] = print) -> io.Model:
    """``out/images`` and ``out/sparse`` from the model in ``model_dir`` and its photos.
    ``originals``: the panoramas' own files, by name, cut on ``gpu`` when there is one
    (:func:`engine.sfm.cutting.cut_all`)."""
    model = io.read_model(model_dir)
    cameras, tables, faces = [], {}, {}
    for cid, mid, w, h, params in io.read_cameras(model.cameras_bin):
        if mid == cube.CUBE:
            width = cube.width_of(originals[model.names[model.camera_ids.index(cid)]])
            faces[cid] = size = cube.face_size(width, max_size if max_size > 0 else width)
            cameras.append((cid, PINHOLE, size, size, (size / 2, size / 2, size / 2, size / 2)))
            continue
        name = MODEL_NAMES.get(mid)
        if name is None:
            raise ValueError(f"camera model {mid} cannot be undistorted")
        target = undistorted_camera(name, params, w, h, max_size)
        tables[cid] = remap_table(name, params, target)
        cameras.append((cid, PINHOLE, target.width, target.height, (target.fx, target.fy, target.cx, target.cy)))
    (out / "images").mkdir(parents=True, exist_ok=True)

    def write(name: str, picture: np.ndarray) -> None:
        path = out / "images" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), picture, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
            raise OSError(f"cannot write {path}")

    def warp(item: tuple[str, int]) -> None:
        name, cid = item
        if stopped():
            raise RuntimeError("stopped")
        map_x, map_y = tables[cid]
        photo = cv2.imread(str(images / name), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if photo is None:
            raise OSError(f"cannot read {images / name}")
        warped = cv2.remap(photo, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        write(name, warped)

    total = len(model.names)
    ordinary = [item for item in zip(model.names, model.camera_ids) if item[1] not in faces]
    with ThreadPoolExecutor(THREADS) as pool:
        for k, _ in enumerate(pool.map(warp, ordinary)):
            progress(k + 1, total)
    jobs = [Cut(originals[name], faces[cid], faces[cid] / 2,
                tuple(out / "images" / cube.face_name(name, k) for k in range(len(cube.FACES))))
            for name, cid in zip(model.names, model.camera_ids) if cid in faces]
    cut_all(jobs, gpu, lambda done: progress(len(ordinary) + done, total), stopped, say)
    if stopped():
        raise RuntimeError("stopped")
    model.cameras_bin = io.write_cameras(cameras)
    if faces:
        model = _into_faces(model, set(faces))
    io.write_model(model, out / "sparse")
    return model

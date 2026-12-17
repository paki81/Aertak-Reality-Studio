# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""A survey's features and matches on the GPU, into COLMAP's database: what COLMAP's
feature_extractor (OPENCV camera per group, focal length from EXIF, SIFT at most 2,000 px) and
matches_importer (the planned pairs, verified) write. The database grows: photos with features
and pairs already verified are kept. A panorama's working copy is the sheet of its faces
(:mod:`engine.sfm.cube`); it stays one image, with the features of all six."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from engine.sfm import cube
from engine.sfm.database import OPENCV, Database, pair_id
from engine.sfm.features import Features, Sift, SiftOptions
from engine.sfm.gpu import Gpu
from engine.sfm.matching import Matcher, MatchOptions
from engine.sfm.state import _USAGE

FEATURE_SIZE = 2000
MAX_FEATURES = 6000
HARD_MAX_FEATURES = 9000
FACE_FEATURES, FACE_HARD_MAX = 2000, 3000  # Of one face of a panorama: twice a photo's in all.
FULL_FRAME_DIAGONAL = 43.27  # mm; COLMAP's 35 mm equivalent focal length is diagonal-based.
DEFAULT_FOCAL = 1.2
DECODERS = 8
RESIDENT = 2 << 30  # Bytes of descriptors kept on the GPU (about 1,800 photos at 9,000 features).
BLOCK = 4096  # Pairs matched at once.


def camera_prior(path: Path, width: int, height: int) -> tuple[np.ndarray, bool]:
    """COLMAP's OPENCV parameters of a photo and whether its focal length came from EXIF."""
    focal = 0.0
    try:
        with Image.open(path) as im:
            f35 = im.getexif().get_ifd(0x8769).get(41989)
        if f35:
            focal = float(f35) * float(np.hypot(width, height)) / FULL_FRAME_DIAGONAL
    except (OSError, ValueError, TypeError):
        pass
    prior = focal > 0
    if not prior:
        focal = DEFAULT_FOCAL * max(width, height)
    return np.array([focal, focal, width / 2, height / 2, 0, 0, 0, 0], np.float64), prior


def _gray(path: Path) -> np.ndarray:
    """The photo in grey, as stored (no EXIF rotation, as COLMAP reads it)."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise OSError(f"cannot read {path}")
    return image


class Correspondences:
    def __init__(self, gpu: Gpu, database: Path, images: Path, *,
                 progress: Callable[[int, int], None] = lambda done, total: None,
                 stopped: Callable[[], bool] = lambda: False,
                 sky: Callable[[str], np.ndarray | None] = lambda name: None,
                 panoramas: set[str] | frozenset[str] = frozenset(), hide_below: float = 0.0) -> None:
        """``panoramas``: the photos whose working copy is a sheet; ``sky`` gives six masks for them.
        ``hide_below``: no features within so many degrees of straight down in them."""
        self.gpu, self.database, self.images = gpu, Path(database), Path(images)
        self.progress, self.stopped, self.sky = progress, stopped, sky
        self.panoramas, self.hide_below = panoramas, float(hide_below)
        self.sift = Sift(gpu.commands, gpu.kernels, SiftOptions(MAX_FEATURES, HARD_MAX_FEATURES))
        self.matcher = Matcher(gpu.commands, gpu.kernels, MatchOptions())
        self.features: dict[str, Features] = {}  # Those with descriptors on the GPU.
        self.resident = RESIDENT
        self.sizes: dict[str, tuple[int, int]] = {}

    def close(self) -> None:
        """Frees the descriptors kept on the GPU."""
        self.features.clear()
        self.matcher.close()

    def missing(self, names: list[str]) -> list[str]:
        with Database(self.database) as db:
            done = db.with_features()
        return [n for n in names if n not in done]

    def extract(self, cameras: dict[str, str], positions: dict[str, tuple[float, float, float]] | None = None) -> float:
        """Features of the photos (name -> camera key) without them; one camera per key."""
        started = time.perf_counter()
        positions = positions or {}
        with Database(self.database, threads=True) as db:
            done = db.with_features()
            ids = db.image_ids()
            todo = [n for n in cameras if n not in done]
            stored = db.camera_of()
            camera_of = {cameras[n]: stored[n] for n in cameras if n in stored}
            for name in todo:
                key = cameras[name]
                if name in ids:
                    continue
                if key not in camera_of:
                    w, h = Image.open(self.images / name).size
                    whole = name in self.panoramas
                    params, prior = ((cube.camera_params(h // cube.ROWS), True) if whole
                                     else camera_prior(self.images / name, w, h))
                    camera_of[key] = db.add_camera(w, h, params, prior, cube.CUBE if whole else OPENCV)
                ids[name] = db.add_image(name, camera_of[key], positions.get(name))
            db.commit()
            # Decoding runs ahead in threads; reading descriptors back and storing them, behind.
            with ThreadPoolExecutor(DECODERS) as pool, ThreadPoolExecutor(1) as writer:
                pending, resident = [], sum(128 * len(f.keypoints) for f in self.features.values())
                for k, (name, (image, size, sky)) in enumerate(zip(todo, pool.map(self._load_image, todo))):
                    if self.stopped():
                        raise RuntimeError("stopped")
                    features = (self._cube_features(image, sky) if name in self.panoramas
                                else self.sift.extract(image, sky))
                    if image.shape[::-1] != size:
                        features.keypoints[:, [0, 2, 3]] *= size[0] / image.shape[1]
                        features.keypoints[:, [1, 4, 5]] *= size[1] / image.shape[0]
                    self.sizes[name] = size
                    if resident + 128 * len(features.keypoints) <= self.resident:
                        self.features[name] = features
                        resident += 128 * len(features.keypoints)
                    pending.append(writer.submit(self._store, db, ids[name], features, k + 1, len(todo)))
                for done in pending:
                    done.result()
            db.commit()
        return time.perf_counter() - started

    def _cube_features(self, sheet: np.ndarray, sky: list | None) -> Features:
        """The features of a panorama's six faces, in pixels of its sheet, each on the one face its
        direction falls on."""
        tile = sheet.shape[0] // cube.ROWS
        focal, usual = cube.focal_of(tile), self.sift.options
        keypoints, descriptors = [], []
        self.sift.options = SiftOptions(FACE_FEATURES, FACE_HARD_MAX)
        try:
            for face, image in enumerate(cube.tiles(sheet)):
                found = self.sift.extract(image, sky[face] if sky else None)
                if not len(found.keypoints):
                    continue
                ways = cube.rays(found.keypoints[:, :2], np.full(len(found.keypoints), face), tile, focal)
                keep = cube.face_of(ways) == face
                if self.hide_below > 0:
                    keep &= ways[:, 1] < np.cos(np.radians(self.hide_below))
                own = found.keypoints[keep]
                own[:, :2] += cube.tile_corner(face, tile)
                keypoints.append(own)
                descriptors.append(found.read_descriptors()[keep])
        finally:
            self.sift.options = usual
        if not sum(map(len, keypoints)):
            return Features(np.zeros((0, 6), np.float32), None)
        return Features(np.concatenate(keypoints), self._upload(np.concatenate(descriptors)))

    def _upload(self, descriptors: np.ndarray):
        buffer = self.gpu.device.create_buffer(size=descriptors.nbytes, usage=_USAGE)
        buffer.copy_from_numpy(np.array(descriptors))  # Writable: slangpy refuses read-only arrays.
        return buffer

    def _store(self, db: Database, image: int, features: Features, k: int, n: int) -> None:
        db.write_features(image, features.keypoints, features.read_descriptors())
        self.progress(k, n)

    def _load_image(self, name: str) -> tuple[np.ndarray, tuple[int, int], np.ndarray | None]:
        """The photo in grey in [0, 1], at most FEATURE_SIZE pixels, its own size, and its sky."""
        image = _gray(self.images / name)
        height, width = image.shape
        scale = 1.0 if name in self.panoramas else max(width, height) / FEATURE_SIZE
        if scale > 1:
            image = cv2.resize(image, (round(width / scale), round(height / scale)), interpolation=cv2.INTER_AREA)
        return image.astype(np.float32) / 255, (width, height), self.sky(name)

    def match(self, pairs: list[tuple[str, str]]) -> float:
        """Matches and two-view geometry of the pairs not verified yet, in blocks whose photos'
        descriptors fit in ``resident`` bytes of GPU memory (pairs of nearby photos come together)."""
        started = time.perf_counter()
        with Database(self.database) as db:
            ids = db.image_ids()
            done = db.verified_pairs()
            todo = sorted({tuple(sorted((a, b), key=ids.get)) for a, b in pairs
                           if a in ids and b in ids and a != b and pair_id(ids[a], ids[b]) not in done},
                          key=lambda pair: (ids[pair[0]], ids[pair[1]]))
            matched = 0
            for part in self._blocks(todo, db, ids):
                if self.stopped():
                    raise RuntimeError("stopped")
                names = sorted({n for pair in part for n in pair}, key=ids.get)
                self._evict(set(names))
                for name in names:
                    if name not in self.features:
                        self._load(db, ids[name], name)
                index = {n: k for k, n in enumerate(names)}
                sizes = np.array([self.sizes[n] for n in names], float).reshape(-1, 2)
                results = self.matcher.match([self.features[n] for n in names], sizes,
                                             np.array([(index[a], index[b]) for a, b in part]),
                                             np.array([pair_id(ids[a], ids[b]) for a, b in part]),
                                             np.array([n in self.panoramas for n in names]))
                for (a, b), r in zip(part, results):
                    db.write_pair(ids[a], ids[b], r.matches, r.inliers, r.config, r.F, r.H)
                db.commit()
                matched += len(part)
                self.progress(matched, len(todo))
        return time.perf_counter() - started

    def _blocks(self, todo: list[tuple[str, str]], db: Database, ids: dict[str, int]):
        """Runs of at most BLOCK pairs whose photos' descriptors fit in ``resident`` bytes."""
        rows = dict(db.db.execute("select image_id, rows from descriptors"))
        part: list[tuple[str, str]] = []
        names: set[str] = set()
        size = 0
        for pair in todo:
            new = [n for n in pair if n not in names]
            extra = sum(128 * rows.get(ids[n], 0) for n in new)
            if part and (len(part) == BLOCK or size + extra > self.resident):
                yield part
                part, names, size = [], set(), 0
                new = list(pair)
                extra = sum(128 * rows.get(ids[n], 0) for n in new)
            part.append(pair)
            names.update(new)
            size += extra
        if part:
            yield part

    def _evict(self, keep: set[str]) -> None:
        """Frees the descriptors of photos outside ``keep`` while over ``resident`` bytes."""
        used = sum(128 * len(f.keypoints) for f in self.features.values())
        for name in [n for n in self.features if n not in keep]:
            if used <= self.resident:
                break
            used -= 128 * len(self.features.pop(name).keypoints)

    def _load(self, db: Database, image: int, name: str) -> None:
        """A stored photo's features; its size is its camera's (camera keys include the size)."""
        keypoints, descriptors = db.read_features(image)
        buffer = self._upload(descriptors) if len(descriptors) else None
        self.features[name] = Features(np.array(keypoints), buffer)
        (cam,) = db.db.execute("select camera_id from images where image_id = ?", (image,)).fetchone()
        self.sizes[name] = db.db.execute("select width, height from cameras where camera_id = ?", (cam,)).fetchone()


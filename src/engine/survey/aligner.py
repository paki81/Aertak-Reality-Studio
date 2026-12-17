# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The survey's aligner: the photos' GPS and gimbal angles (or poses found from the matches)
give a rough start, and the GPU adjustment of :mod:`engine.sfm.align` over the matches does the
rest, on Vulkan or D3D12, for any number of photos."""
from __future__ import annotations

import math
import re
import shutil
import threading
from pathlib import Path
from typing import Callable

import numpy as np

from engine import computer
from engine.sfm.cube import CUBE
from engine.sfm.gpu import Gpu
from engine.survey import colmap_io as io
from engine.survey.photos import Photo

CHUNK_PHOTOS = 1000
MAX_ERROR = 2.0
OPENCV, FULL_OPENCV = 4, 6
LOGGED = r"(adjust|chunk|not enough|[\d,]+ (photos|points))"


class AlignError(RuntimeError):
    pass


def can_start(photos: list[Photo]) -> bool:
    """Whether every photo says where it was and which way it looked."""
    return all(p.yaw is not None and p.pitch is not None for p in photos)


def start_poses(photos: list[Photo], zone: int) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera rotations and centres from each photo's GPS and gimbal. Yaw counts from
    true north and the site frame from grid north: the difference is the convergence."""
    rots, centres = [], []
    for p in photos:
        grid = math.degrees(math.atan(math.tan(math.radians(p.lon - (zone * 6 - 183)))
                                      * math.sin(math.radians(p.lat))))
        a, e = math.radians(p.yaw - grid), math.radians(p.pitch)
        z = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
        x = np.array([math.cos(a), -math.sin(a), 0.0])
        if p.roll is not None and abs(p.roll) > 90.0:
            x = -x
        rots.append(np.stack([x, np.cross(z, x), z]))
        centres.append(p.xyz)
    return np.array(rots), np.array(centres, dtype=float)


class Aligner:
    def __init__(self, work: Path, images: Path, database: Path, log: Callable[[str], None],
                 chunk_photos: int = CHUNK_PHOTOS, memory_gb: float = 0.0, backend: str = "vulkan",
                 cg_precision: int = 1) -> None:
        self.work, self.images, self.database, self.log = Path(work), Path(images), Path(database), log
        self.chunk_photos, self.memory_gb, self.backend = chunk_photos, memory_gb, backend
        self.cg_precision = cg_precision
        self.gpu: Gpu | None = None  # The survey's, else one of its own per alignment.
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def start_from_matches(self, names: list[str], gps: dict[str, np.ndarray] | None = None):
        """(names, rotations, centres) of the photos a global start reaches from the matches
        alone (:mod:`engine.sfm.mapper`); centres from ``gps`` when given (NaN for a photo without)."""
        from engine.sfm import mapper
        from engine.sfm import survey as S
        out = self.work / "start"
        out.mkdir(parents=True, exist_ok=True)
        n = len(names)
        np.savez(out / "start.npz", names=np.array(names), rotations=np.tile(np.eye(3), (n, 1, 1)),
                 centres=np.zeros((n, 3)), looks=np.zeros((n, 2)))
        try:
            sv = S.Survey({"start": str(out / "start.npz"), "database": str(self.database)})
        except SystemExit as error:
            raise AlignError(str(error)) from None
        for guess, found in sv.focals:
            self.log(f"focal length not recorded: {found:,.0f} px from the matches (the usual guess is {guess:,.0f})")
        where = None if gps is None else np.array([gps[name] for name in sv.names], float)
        rot, pos, ok = mapper.start(sv, where, self.log, self._stop.is_set, self.gpu)
        shutil.rmtree(out, ignore_errors=True)
        if ok.sum() < 3:
            raise AlignError("the matches do not join enough photos")
        return [name for name, k in zip(sv.names, ok) if k], rot[ok], pos[ok]

    def refine(self, names: list[str], rotations, centres, looks, sparse: Path) -> None:
        """Adjust the photos from these poses; one COLMAP model per separate site in ``sparse``,
        the biggest first."""
        self._stop.clear()
        out = self.work / "adjust"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        np.savez(out / "start.npz", names=np.array(names), rotations=rotations, centres=centres,
                 looks=looks)
        job = {"start": str(out / "start.npz"), "database": str(self.database),
               "images": str(self.images), "out": str(out / "models"),
               "chunk_photos": self.chunk_photos, "memory_gb": self.memory_gb, "cg_precision": self.cg_precision}
        try:
            models = self._slang(job)
        except NotImplementedError as error:
            raise AlignError(str(error)) from None
        ids = {n: i + 1 for i, n in enumerate(names)}
        shutil.rmtree(sparse, ignore_errors=True)
        for k, z in enumerate(models):
            error = float(z["error"])
            if not error <= MAX_ERROR:
                raise AlignError(f"the photos do not fit together ({error:.1f} px)")
            cams = [(c + 1, CUBE, w, h, tuple(p[:8])) if cube else
                    (c + 1, FULL_OPENCV if len(p) == 12 else OPENCV, w, h, tuple(p)) for c, (p, (w, h), cube)
                    in enumerate(zip(np.asarray(z["params"]).tolist(), np.asarray(z["sizes"]).tolist(), z["cubes"]))]
            got = [str(n) for n in z["names"]]
            io.write_model(io.Model(names=got, image_ids=[ids[n] for n in got],
                                    camera_ids=[int(c) + 1 for c in z["camera"]],
                                    rotations=z["rotations"], centres=z["centres"],
                                    points=z["points"], colours=z["colours"],
                                    cameras_bin=io.write_cameras(cams)), sparse / str(k))
        shutil.rmtree(out, ignore_errors=True)

    def _slang(self, job: dict) -> list[dict]:
        from engine.sfm import align
        gpu = self.gpu or Gpu.create(self.backend)
        try:
            return self._run(align, job, gpu)
        finally:
            if gpu is not self.gpu:
                gpu.close()

    def _run(self, align, job: dict, gpu: Gpu) -> list[dict]:
        with (self.work / "adjust.log").open("a", encoding="utf-8") as f:
            f.write(f"computer {computer.code()}\n")

            def say(line: str) -> None:
                f.write(line + "\n")
                f.flush()
                if re.match(LOGGED, line):
                    self.log(line)

            return align.run(job, gpu, say, self._stop.is_set)

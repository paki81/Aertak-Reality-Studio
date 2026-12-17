# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Panoramas cut into the faces of a cube: on the GPU (``shaders/sfm/panorama.slang``) while threads
read and write the files, else in processes on all cores (:func:`engine.sfm.cube.cut`)."""
from __future__ import annotations

import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice, repeat
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Callable

import cv2
import numpy as np
import slangpy as spy

from engine.backend.compute.passes import ComputePass
from engine.backend.memory.budget import host_memory_bytes
from engine.sfm import cube
from engine.sfm.state import _Buffer
from engine.sfm.workers import count, processes

_SHADER = "sfm/panorama.slang"
THREADS = 8  # Reading, and as many writing: each holds one panorama or its faces.
WORKER_BYTES = 1 << 30  # What a process of the CPU's way needs for an 8K panorama.
SHEET_QUALITY, FACE_QUALITY = 94, 98


@dataclass(frozen=True)
class Cut:
    """One panorama's file, the size and focal length of its faces, and where they go: one file for
    the sheet of them all, or six."""
    source: Path
    size: int
    focal: float
    targets: tuple[Path, ...]


_mine = threading.local()


def _kept(name: str, shape: tuple) -> np.ndarray:
    """This thread's own bytes of this shape, used again for each picture: fresh memory for each costs
    more than the picture's decoding, as Windows hands it to a process one page at a time."""
    have = getattr(_mine, name, None)
    if have is None or have.shape != shape:
        have = np.empty(shape, np.uint8)
        setattr(_mine, name, have)
    return have


def _packed(source: Path, spare: SimpleQueue) -> tuple[np.ndarray, tuple[int, int]]:
    """(a word a pixel, (width, height)) of a panorama's file, in an array of ``spare`` if one fits."""
    picture = cube.read(source)
    high, wide = picture.shape[:2]
    try:
        words = spare.get_nowait()
    except Empty:
        words = None
    if words is None or words.shape != (high, wide, 4):
        words = np.empty((high, wide, 4), np.uint8)
    return cv2.cvtColor(picture, cv2.COLOR_BGR2BGRA, dst=words), (wide, high)


class GpuCutter(ComputePass):
    """:func:`engine.sfm.cube.cut` on the GPU."""

    KERNELS = {"reduce": (_SHADER, "reduce"), "cut": (_SHADER, "cutFaces")}

    def __init__(self, gpu) -> None:
        super().__init__(gpu.commands, gpu.kernels)
        self.runtime = gpu.commands.runtime
        self.b = {name: _Buffer(self.runtime.device, "uint") for name in ("source", "reduced", "faces")}
        self._stage = None

    def cut(self, panorama: np.ndarray, size: int, focal: float) -> list[np.ndarray]:
        words = self.words(cv2.cvtColor(panorama, cv2.COLOR_BGR2BGRA), panorama.shape[1::-1], size, focal)
        return [cv2.cvtColor(face, cv2.COLOR_BGRA2BGR) for face in words]

    def words(self, source: np.ndarray, at: tuple[int, int], size: int, focal: float) -> np.ndarray:
        """The faces (6, size, size, 4) of a panorama of ``at`` pixels, 4 bytes each."""
        b, to = self.b, cube.reduced(*at, focal)
        b["source"].write(source.view(np.uint32).reshape(-1))
        b["faces"].ensure(6 * size * size)
        flat = b["source"]
        with self.commands.recording("sfm_panorama"):
            if to != at:
                flat = b["reduced"]
                flat.ensure(to[0] * to[1])
                self.commands.dispatch(self._k.reduce, "sfm_panorama", thread_count=[*to, 1],
                                       source=b["source"].storage, target=flat.storage, **{"from": at, "to": to})
            self.commands.dispatch(self._k.cut, "sfm_panorama", thread_count=[size, size, 6], source=flat.storage,
                                   faces=b["faces"].storage, size=size, focal=float(focal), **{"from": to})
        bytes_ = 24 * size * size
        if self._stage is None or self._stage.size != bytes_:
            self._stage = self.runtime.device.create_buffer(
                size=bytes_, memory_type=spy.MemoryType.read_back, usage=spy.BufferUsage.copy_destination)
        batch = self.runtime.command_batch("sfm_panorama")
        batch.encoder.copy_buffer(self._stage, 0, b["faces"].storage, 0, bytes_)
        self.runtime.wait_for_submit(self.runtime.submit(batch))
        return self._stage.to_numpy().view(np.uint8).reshape(6, size, size, 4)


def _write(path: Path, picture: np.ndarray, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError(f"cannot write {path}")
    part = path.with_name(path.name + ".part")
    data.tofile(part)
    part.replace(path)


def _plain(face: np.ndarray, into: np.ndarray) -> np.ndarray:
    """``face`` without its fourth byte, if it has one."""
    if face.shape[2] == 4:
        return cv2.cvtColor(face, cv2.COLOR_BGRA2BGR, dst=into)
    into[:] = face
    return into


def _store(job: Cut, faces) -> None:
    if len(job.targets) == 1:
        n = job.size
        sheet = _kept("sheet", (cube.ROWS * n, cube.COLUMNS * n, 3))
        for tile, face in zip(cube.tiles(sheet), faces):
            _plain(face, tile)
        _write(job.targets[0], sheet, SHEET_QUALITY)
        return
    faces = [_plain(face, into) for face, into in zip(faces, _kept("faces", (6, job.size, job.size, 3)))]
    for path, face in zip(job.targets, faces):
        _write(path, face, FACE_QUALITY)


def _device(gpu):
    """(where to cut, whether to close it after). On Windows always Direct3D 12: Vulkan's memory for
    reading back is not cached there, and reading the faces from it takes longer than the CPU's whole way."""
    if sys.platform != "win32" or str(gpu.device.info.type).endswith("d3d12"):
        return gpu, False
    return type(gpu).create("d3d12"), True


def _on_gpu(jobs: list[Cut], gpu, progress, stopped) -> None:
    cutter = GpuCutter(gpu)
    with ThreadPoolExecutor(THREADS) as readers, ThreadPoolExecutor(THREADS) as writers:
        read, writing, done = [], [], 0
        ahead, spare = iter(jobs), SimpleQueue()
        for job in jobs:
            if stopped():
                return
            read += [readers.submit(_packed, following.source, spare) for following in islice(ahead, THREADS - len(read))]
            words, at = read.pop(0).result()
            faces = cutter.words(words, at, job.size, job.focal)
            spare.put(words)
            writing.append(writers.submit(_store, job, faces))
            while writing and (len(writing) > THREADS or writing[0].done()):
                writing.pop(0).result()
                done += 1
                progress(done)
        for result in writing:
            result.result()
            done += 1
            progress(done)


def _shape(source: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(source) as im:
        return im.size


def _with_tables(job: Cut, folder: str, key: tuple) -> None:
    cv2.setNumThreads(1)
    table = np.load(_table(folder, key), mmap_mode="r")
    _store(job, cube.cut(cube.read(job.source), job.size, job.focal, {key: [(np.asarray(u), np.asarray(v))
                                                                             for u, v in table]}))


def _table(folder: str, key: tuple) -> Path:
    return Path(folder) / ("_".join(map(str, key)) + ".npy")


def _in_processes(jobs: list[Cut], progress, stopped) -> None:
    """They share one copy of the tables that say where each pixel comes from."""
    keys = [(job.size, job.focal, *cube.reduced(*_shape(job.source), job.focal)) for job in jobs]
    room = host_memory_bytes() or 16 * WORKER_BYTES
    with tempfile.TemporaryDirectory(prefix="aertak-", ignore_cleanup_errors=True) as folder:
        for key in set(keys):
            np.save(_table(folder, key), np.array(cube.face_maps(*key)))
        with processes(count(len(jobs), max(1, int(0.5 * room / WORKER_BYTES)))) as pool:
            for done, _ in enumerate(pool.map(_with_tables, jobs, repeat(folder), keys), 1):
                if stopped():
                    pool.shutdown(cancel_futures=True)
                    return
                progress(done)


def cut_all(jobs: list[Cut], gpu=None, progress: Callable[[int], None] = lambda done: None,
            stopped: Callable[[], bool] = lambda: False, say: Callable[[str], None] = print) -> None:
    """Every panorama of ``jobs``, on ``gpu`` (an ``engine.sfm.gpu.Gpu``) or, without one or when it
    cannot, in processes. Returns early once ``stopped``."""
    if not jobs:
        return
    if gpu is not None:
        try:
            where, own = _device(gpu)
            try:
                return _on_gpu(jobs, where, progress, stopped)
            finally:
                if own:
                    where.close()
        except RuntimeError as error:
            say(f"the graphics card could not cut the panoramas ({error}): using the processor")
    _in_processes(jobs, progress, stopped)

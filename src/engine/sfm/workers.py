# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Processes for work that the graphics card cannot do."""
from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

_MOST = 60  # Windows waits for at most 61 at once.
_BLAS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def _ready() -> None:
    pass


def count(jobs: int, most: int | None = None) -> int:
    """How many processes to start for this many jobs."""
    return max(1, min(os.cpu_count() or 1, _MOST, jobs, most or _MOST))


def processes(workers: int) -> ProcessPoolExecutor:
    """A started pool whose processes each compute on one core: NumPy would otherwise start a thread
    per core in every one of them."""
    before = {name: os.environ.get(name) for name in _BLAS}
    os.environ.update(dict.fromkeys(_BLAS, "1"))
    try:
        pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
        pool.submit(_ready)  # Starts them all, with this environment.
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return pool

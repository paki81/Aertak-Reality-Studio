"""Stopping a step ends what it started too."""
from __future__ import annotations

import subprocess
import sys
import time

from engine.processes import kill_tree
from engine.survey.engine import EngineProcess, SurveyOptions

# A process that starts one that starts one; the last writes to a file for as long as it runs.
CHAIN = """
import subprocess, sys, time
depth, path = int(sys.argv[2]), sys.argv[3]
if depth:
    subprocess.Popen([sys.executable, "-c", sys.argv[1], sys.argv[1], str(depth - 1), path]).wait()
while True:
    with open(path, "a") as f:
        f.write("x")
    time.sleep(0.05)
"""


def start_chain(path) -> subprocess.Popen:
    proc = subprocess.Popen([sys.executable, "-c", CHAIN, CHAIN, "2", str(path)])
    deadline = time.time() + 30
    while not path.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert path.exists()
    return proc


def assert_ended(proc, path) -> None:
    assert proc.wait(20) != 0
    time.sleep(0.5)
    size = path.stat().st_size
    time.sleep(0.5)
    assert path.stat().st_size == size, "what the process started is still running"


def test_the_whole_tree_ends(tmp_path):
    proc = start_chain(tmp_path / "beat")
    kill_tree(proc)
    assert_ended(proc, tmp_path / "beat")
    kill_tree(proc)     # Already ended: nothing to do.


def test_stopping_an_alignment_ends_what_it_started(tmp_path):
    engine = EngineProcess([tmp_path], tmp_path / "out", SurveyOptions(), print)
    engine.proc = start_chain(tmp_path / "beat")
    engine.stop()
    assert_ended(engine.proc, tmp_path / "beat")

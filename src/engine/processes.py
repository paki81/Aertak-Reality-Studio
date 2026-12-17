"""End a process together with all that it started, on every system."""
from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path


def kill_tree(proc: subprocess.Popen) -> None:
    """End ``proc``, its children and theirs at once. ``proc`` still has to be waited for by its owner."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
        return
    # Each one is paused before its children are looked up, so that it cannot start another meanwhile.
    found, waiting = [], [proc.pid]
    while waiting:
        for pid in waiting:
            _send(pid, signal.SIGSTOP)
        found += waiting
        parents = _parents()
        waiting = [pid for pid, parent in parents.items() if parent in found and pid not in found]
    for pid in found:
        _send(pid, signal.SIGKILL)


def _send(pid: int, number: int) -> None:
    try:
        os.kill(pid, number)
    except (ProcessLookupError, PermissionError):
        pass


def _parents() -> dict[int, int]:
    """The parent of every running process."""
    parents = {}
    if Path("/proc/self/stat").is_file():
        for stat in Path("/proc").glob("[0-9]*/stat"):
            try:
                # "pid (name) state parent ...": the name may hold spaces and brackets.
                parents[int(stat.parent.name)] = int(stat.read_text(errors="replace").rpartition(")")[2].split()[1])
            except (OSError, ValueError, IndexError):
                continue
        return parents
    try:
        listing = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return parents
    for line in listing.splitlines():
        pid, parent = line.split()
        parents[int(pid)] = int(parent)
    return parents

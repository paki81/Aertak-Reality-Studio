"""The scripts and pinned packages that install Aertak on Windows and Linux."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("install.sh", "start-aertak.sh", "start-studio.sh", "aertak.sh")


def pins(name: str) -> dict[str, str]:
    lines = (ROOT / "installer" / name).read_text(encoding="utf-8").splitlines()
    return dict(line.split("==") for line in lines if line and not line.startswith("#"))


def test_both_systems_use_the_same_versions():
    windows, linux = pins("requirements.lock"), pins("requirements-linux.lock")
    del windows["onnxruntime-directml"], linux["onnxruntime"]       # Another package on each system,
    only_windows = {"mpmath", "sympy"}                              # and these are what the first one needs.
    assert {name: v for name, v in windows.items() if name not in only_windows} == linux


@pytest.mark.parametrize("name", SCRIPTS)
def test_the_scripts_run_on_linux(name):
    script = ROOT / name
    assert script.read_bytes().startswith(b"#!/usr/bin/env bash\n") and b"\r" not in script.read_bytes()
    if os.name != "nt":
        assert os.access(script, os.X_OK)


@pytest.mark.parametrize("name", SCRIPTS)
def test_the_users_own_packages_are_left_alone(name):
    # Without it pip uninstalls packages from ~/.local, and Aertak loads those it finds there.
    script = (ROOT / name).read_text(encoding="utf-8")
    start = script.index('"$python" -m')
    assert re.search(r"^export .*\bPYTHONNOUSERSITE=1\b", script[:start], re.M)


@pytest.mark.skipif(sys.platform.startswith("linux") and not os.environ.get("DISPLAY"), reason="no screen")
def test_the_start_window_gets_its_icon():
    import tkinter as tk

    from aertak.tray import put_icon
    root = tk.Tk()
    try:
        put_icon(root)
        root.update()
    finally:
        root.destroy()

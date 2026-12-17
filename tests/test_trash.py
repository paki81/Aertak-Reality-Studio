"""Deleting without a Recycle Bin: files go to the desktop's trash, and are never deleted for good."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import unquote

import pytest

from aertak import projects, trash

pytestmark = pytest.mark.skipif(sys.platform == "darwin", reason="the trash of Linux desktops")


@pytest.fixture
def home_trash(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return tmp_path / "data" / "Trash"


def make_project(tmp_path: Path, name: str = "My vineyard è 100%") -> Path:
    folder = tmp_path / name
    (folder / "photos").mkdir(parents=True)
    (folder / "photos" / "a.jpg").write_bytes(b"photo")
    return folder


@pytest.mark.skipif(os.name == "nt", reason="Windows has its Recycle Bin")
def test_recycle_keeps_the_files(tmp_path, home_trash):
    folder = make_project(tmp_path)
    projects.recycle(folder)
    assert not folder.exists()
    assert (home_trash / "files" / folder.name / "photos" / "a.jpg").read_bytes() == b"photo"


def test_the_desktop_can_put_it_back(tmp_path, home_trash):
    folder = make_project(tmp_path)
    trash.move(folder)
    title, where, when = (home_trash / "info" / f"{folder.name}.trashinfo").read_text("utf-8").splitlines()
    assert title == "[Trash Info]" and when.startswith("DeletionDate=20")
    assert where.isascii() and Path(unquote(where.removeprefix("Path="))) == folder.resolve()


def test_the_same_name_twice(tmp_path, home_trash):
    kept = [trash.move(make_project(tmp_path, "site.1")) for _ in range(3)]
    assert len(set(kept)) == 3 and all((k / "photos" / "a.jpg").is_file() for k in kept)
    assert len(list((home_trash / "info").iterdir())) == 3


def test_a_drive_of_its_own(tmp_path):
    folder = make_project(tmp_path)
    top = tmp_path.resolve()
    kept = trash._into(top / ".Trash-1000", top, folder.resolve())
    assert kept.is_dir() and not folder.exists()
    note = (top / ".Trash-1000" / "info" / f"{folder.name}.trashinfo").read_text("utf-8")
    assert unquote(note.splitlines()[1]) == f"Path={folder.name}"


def test_without_a_trash_nothing_is_deleted(tmp_path, monkeypatch):
    folder = make_project(tmp_path)
    blocked = tmp_path / "a file"
    blocked.write_text("not a folder")
    monkeypatch.setattr(trash, "_folders", lambda _path: [(blocked / "Trash", None)])
    with pytest.raises(OSError, match="nothing was deleted"):
        trash.move(folder)
    assert (folder / "photos" / "a.jpg").read_bytes() == b"photo"

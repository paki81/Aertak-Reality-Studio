"""The trash of Linux (freedesktop.org Trash specification 1.0) and Mac desktops.

Files are only ever renamed into it: where a drive has no trash that can be used, nothing is deleted."""
from __future__ import annotations

import os
import stat
import sys
import time
from pathlib import Path
from urllib.parse import quote

BIN = "Recycle Bin" if os.name == "nt" else "trash"


def move(path: Path) -> Path:
    """Move a file or folder to the trash; where it is now."""
    path = Path(path).absolute()
    path = path.parent.resolve() / path.name
    problem: OSError | None = None
    for folder, top in _folders(path):
        try:
            return _into(folder, top, path)
        except OSError as error:
            problem = error
    raise OSError(f"{path.name} could not be moved to the trash, so nothing was deleted; "
                  f"delete it yourself: {path}") from problem


def _folders(path: Path) -> list[tuple[Path, Path | None]]:
    """The trash folders on ``path``'s drive, best first, each with the drive's top folder (None: the home's)."""
    uid = getattr(os, "getuid", lambda: 0)()
    mac = sys.platform == "darwin"
    if mac:
        home = Path.home() / ".Trash"
    else:
        data = os.environ.get("XDG_DATA_HOME", "")
        home = (Path(data) if os.path.isabs(data) else Path.home() / ".local" / "share") / "Trash"
    drive = path.lstat().st_dev
    found: list[tuple[Path, Path | None]] = []
    if _existing(home).stat().st_dev == drive:
        found.append((home, None))
    top = path.parent
    while top.parent != top and top.parent.stat().st_dev == drive:
        top = top.parent
    if mac:
        return [*found, (top / ".Trashes" / str(uid), top)]
    try:
        shared = (top / ".Trash").lstat()
        if stat.S_ISDIR(shared.st_mode) and shared.st_mode & stat.S_ISVTX:
            found.append((top / ".Trash" / str(uid), top))
    except OSError:
        pass
    return [*found, (top / f".Trash-{uid}", top)]


def _existing(folder: Path) -> Path:
    while not folder.exists():
        folder = folder.parent
    return folder


def _into(trash: Path, top: Path | None, path: Path) -> Path:
    if sys.platform == "darwin":
        trash.mkdir(mode=0o700, parents=True, exist_ok=True)
        for name in _names(path):
            if not os.path.lexists(trash / name):
                path.rename(trash / name)
                return trash / name
    files, notes = trash / "files", trash / "info"
    for folder in (trash, files, notes):
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    source = path if top is None else path.relative_to(top)
    text = (f"[Trash Info]\nPath={quote(source.as_posix())}\n"
            f"DeletionDate={time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
    for name in _names(path):
        note = notes / f"{name}.trashinfo"
        try:
            with open(note, "x", encoding="utf-8", newline="\n") as f:     # "x": the name is ours from here on
                f.write(text)
        except FileExistsError:
            continue
        try:
            if os.path.lexists(files / name):
                raise FileExistsError(files / name)
            path.rename(files / name)
        except FileExistsError:
            note.unlink()
            continue
        except OSError:
            note.unlink()
            raise
        return files / name
    raise FileExistsError(trash)


def _names(path: Path):
    yield path.name
    for number in range(2, 10000):
        yield f"{path.stem}.{number}{path.suffix}"

# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""360° panoramas as the six faces of a cube.

A panorama stays one photo with one pose; each of its features also says which face it lies on.
A point x in the panorama's frame (x right, y down, z to the picture's middle) is
``ROTATIONS[face] @ x`` on a face, an ordinary pinhole camera of 90 degrees without distortion.
The front face's rotation is the identity, so a photo that is no panorama is all "front" and
goes through the same code (``shaders/sfm/camera.slang`` holds the same table).

Features are found on a sheet: the faces, three by two, each with a margin so that nothing is lost
at the edges. A keypoint belongs to the face its direction falls on, so none is there twice."""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

FACES = ("front", "right", "back", "left", "up", "down")
ROTATIONS = np.array([
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
    [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
    [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
    [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    [[1, 0, 0], [0, 0, -1], [0, 1, 0]]], dtype=np.float64)
CUBE = 1000  # The camera model of a panorama in our own files: a face's OPENCV parameters.
COLUMNS, ROWS = 3, 2
MAX_FACE = 2000  # Pixels of a face on the sheet: the size ordinary photos' features are found at.
MARGIN = 1 / 16  # Of a face, around it.
MAX_SIDE = 32000  # OpenCV's remap takes no larger picture.
SUFFIX = ".360"
BELOW_FILE = "panoramas.json"  # Beside the training pictures: the part below that they leave out.
_FACE = re.compile(r"^(?P<photo>.+\.360\.[^/.]+)/(?P<face>" + "|".join(FACES) + r")\.jpg$")


def photo_name(name: str) -> str:
    """The working name of a panorama: ``a/b.jpg`` is ``a/b.360.jpg``, so that nothing kept for it
    is mistaken for the same file taken as an ordinary photo."""
    stem, dot, suffix = name.rpartition(".")
    return f"{stem}{SUFFIX}{dot}{suffix}"


def original_name(name: str) -> str:
    """A photo's name without what :func:`photo_name` added."""
    stem, dot, suffix = name.rpartition(".")
    return f"{stem[:-len(SUFFIX)]}{dot}{suffix}" if stem.endswith(SUFFIX) else name


def face_name(name: str, face: int) -> str:
    """The training picture of one face of the panorama ``name``."""
    return f"{name}/{FACES[face]}.jpg"


def split_name(name: str) -> tuple[str, int | None]:
    """(photo, face) of a training picture; the face is None for an ordinary photo."""
    found = _FACE.match(name)
    return (found["photo"], FACES.index(found["face"])) if found else (name, None)


def photo_groups(names) -> list[list[int]]:
    """The indices of the pictures of each photo, photos in the order they first appear."""
    groups: dict[str, list[int]] = {}
    for k, name in enumerate(names):
        groups.setdefault(split_name(name)[0], []).append(k)
    return list(groups.values())


def face_size(width: int, most: int) -> int:
    """Pixels of a 90 degree face as sharp as a panorama ``width`` pixels wide, at most ``most``."""
    return max(2, 2 * int(min(width / (2 * math.pi), most / 2)))


def sheet_tile(width: int) -> tuple[int, float]:
    """(pixels of a tile of the sheet, focal length) for a panorama ``width`` pixels wide."""
    size = face_size(width, MAX_FACE)
    return size + 2 * max(1, round(MARGIN * size)), size / 2.0


def focal_of(tile: int) -> float:
    """The focal length that :func:`sheet_tile` gives a tile of this size."""
    half = max(1, int(tile / (2 + 4 * MARGIN)) - 2)
    while 2 * half + 2 * max(1, round(MARGIN * 2 * half)) < tile:
        half += 1
    return float(half)


def camera_params(tile: int) -> np.ndarray:
    """A tile's OPENCV parameters."""
    focal = focal_of(tile)
    return np.array([focal, focal, tile / 2, tile / 2, 0, 0, 0, 0], np.float64)


def tile_corner(face: int, tile: int) -> tuple[int, int]:
    return face % COLUMNS * tile, face // COLUMNS * tile


def tiles(sheet: np.ndarray) -> list[np.ndarray]:
    """The six faces of a sheet, with their margins."""
    t = sheet.shape[0] // ROWS
    return [sheet[y:y + t, x:x + t] for x, y in (tile_corner(k, t) for k in range(6))]


def from_sheet(xy: np.ndarray, tile: int) -> tuple[np.ndarray, np.ndarray]:
    """(pixels in their tile, face) of points of a sheet."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    at = np.clip((xy // tile).astype(np.int64), 0, (COLUMNS - 1, ROWS - 1))
    return xy - at * tile, at[:, 0] + COLUMNS * at[:, 1]


def rays(local: np.ndarray, face: np.ndarray, tile: int, focal: float) -> np.ndarray:
    """Unit directions, in the panorama's frame, of pixels of tiles."""
    d = np.column_stack([(local - tile / 2) / focal, np.ones(len(local))])
    d = np.einsum("nji,nj->ni", ROTATIONS[face], d)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def face_of(directions: np.ndarray) -> np.ndarray:
    """The face each direction of the panorama's frame falls on."""
    return np.argmax(directions @ ROTATIONS[:, 2].T, axis=1)


def hidden_below(tile: int, focal: float, degrees: float) -> np.ndarray | None:
    """(6, tile, tile): the pixels within ``degrees`` of straight down; None when there are none."""
    if degrees <= 0:
        return None
    at = (np.arange(tile) + 0.5 - tile / 2) / focal
    x, y = np.meshgrid(at, at)
    down = np.einsum("kj,jhw->khw", ROTATIONS[:, :, 1], np.stack([x, y, np.ones_like(x)]))
    return down >= math.cos(math.radians(degrees)) * np.sqrt(x * x + y * y + 1)


@lru_cache(maxsize=4)
def hidden_in(image_dir: Path, size: int) -> np.ndarray | None:
    """What the faces in ``image_dir``, trained at this size, leave out below; None for nothing."""
    try:
        degrees = float(json.loads((Path(image_dir) / BELOW_FILE).read_text())["hide_below"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return hidden_below(size, size / 2, degrees)


def looking_down(rotations: np.ndarray) -> np.ndarray:
    """The panoramas' rotations as if each were a photo taken straight down: what levels a survey
    and finds the ground reads a photo's direction, and a panorama has none."""
    r = np.asarray(rotations)
    return np.stack([r[..., 0, :], -r[..., 2, :], r[..., 1, :]], axis=-2)


def width_of(path: Path) -> int:
    from PIL import Image
    with Image.open(path) as im:
        return im.size[0]


def read(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    flags |= cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imdecode(np.fromfile(path, np.uint8), flags)
    if image is None:
        raise OSError(f"cannot read {path}")
    return image


def reduced(width: int, height: int, focal: float) -> tuple[int, int]:
    """The size at which a panorama is as sharp as faces of this focal length; its own when that is
    hardly smaller."""
    wide = min(round(2 * math.pi * focal), MAX_SIDE - 2 * PAD)
    return (wide, max(2, round(wide * height / width))) if wide < 0.98 * width else (width, height)


def prepared(panorama: np.ndarray, focal: float) -> np.ndarray:
    """``panorama`` reduced to the sharpness of faces of this focal length, then continued past its
    left and right edge, which are the same place."""
    height, width = panorama.shape[:2]
    size = reduced(width, height, focal)
    if size != (width, height):
        panorama = cv2.resize(panorama, size, interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(panorama, 0, 0, PAD, PAD, cv2.BORDER_WRAP)


PAD = 4  # Columns repeated at either edge: more than the interpolation reads.


def face_maps(size: int, focal: float, wide: int, high: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Where each pixel of each face samples a :func:`prepared` panorama of ``wide`` x ``high`` pixels
    (without its added columns)."""
    at = (np.arange(size) + 0.5 - size / 2) / focal
    x, y = np.meshgrid(at, at)
    out = []
    for turn in ROTATIONS:
        d = np.einsum("ji,jhw->ihw", turn, np.stack([x, y, np.ones_like(x)]))
        across = np.arctan2(d[0], d[2]) / (2 * math.pi) + 0.5
        down = np.arctan2(d[1], np.hypot(d[0], d[2])) / math.pi + 0.5
        out.append(((across * wide - 0.5 + PAD).astype(np.float32), (down * high - 0.5).astype(np.float32)))
    return out


def cut(panorama: np.ndarray, size: int, focal: float, maps: dict | None = None) -> list[np.ndarray]:
    """The six faces, ``size`` pixels with this focal length. ``maps`` keeps the tables for the next."""
    source = prepared(panorama, focal)
    high, wide = source.shape[0], source.shape[1] - 2 * PAD
    key = (size, focal, wide, high)
    tables = maps.get(key) if maps is not None else None
    if tables is None:
        tables = face_maps(*key)
        if maps is not None:
            maps[key] = tables
    return [cv2.remap(source, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for u, v in tables]


def sheet(faces: list[np.ndarray]) -> np.ndarray:
    """The faces, with their margins, as one picture."""
    return np.concatenate([np.concatenate(faces[r * COLUMNS:(r + 1) * COLUMNS], 1) for r in range(ROWS)])


def wraps(image: np.ndarray) -> bool:
    """Whether a grey 2:1 picture is a whole sphere: its left and right edges continue each other, and
    its first and last rows, which go round a pole, hardly change from one pixel to the next."""
    grey = image.astype(np.float32)
    steps = np.abs(np.diff(grey, axis=1)).mean(axis=1)
    quarter = len(grey) // 4
    usual = float(steps[quarter:-quarter].mean()) + 0.5
    seam = float(np.abs(grey[:, 0] - grey[:, -1]).mean())
    return seam < 4.0 * (float(steps.mean()) + 0.5) and max(steps[0], steps[-1]) < 0.4 * usual

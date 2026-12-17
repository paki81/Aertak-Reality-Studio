# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Survey photos (JPEG, PNG, TIFF, WebP, BMP): what each says about where and when it was taken.

GPS comes from EXIF. DJI photos also carry the height above take-off and the gimbal pitch in
their XMP block; frames extracted from a video (``<clip>_frame_<n>.jpg``) carry GPS only, so
their order comes from the frame number and their stream from the clip name.

A 360 panorama (equirectangular) is known by its GPano XMP block or, without one, by being a whole
sphere twice as wide as high (:func:`panorama_kind`). Its working name says so (:mod:`engine.sfm.cube`)."""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

from engine.sfm import cube

PHOTO_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp")
_FRAME = re.compile(r"^(?P<clip>.+?)_frame_(?P<n>\d+)$", re.IGNORECASE)
_XMP = {"rel_alt": re.compile(rb'RelativeAltitude="([-+\d.]+)"'),
        "pitch": re.compile(rb'GimbalPitchDegree="([-+\d.]+)"'),
        "roll": re.compile(rb'GimbalRollDegree="([-+\d.]+)"'),
        "yaw": re.compile(rb'(?:GimbalYawDegree|FlightYawDegree)="([-+\d.]+)"')}
_GPANO = {key: re.compile(rb'GPano:' + key.encode() + rb'\s*(?:=\s*["\']|>)\s*([^"\'<]+)') for key in (
    "ProjectionType", "FullPanoWidthPixels", "FullPanoHeightPixels", "CroppedAreaImageWidthPixels",
    "CroppedAreaImageHeightPixels")}
PANORAMAS = ("auto", "all", "never")  # Which photos are panoramas: see panorama_kind.


@dataclass
class Photo:
    path: Path
    name: str
    lat: float
    lon: float
    alt: float
    width: int
    height: int
    stream: str
    order: float
    rel_alt: float | None = None
    pitch: float | None = None
    yaw: float | None = None
    roll: float | None = None
    xyz: tuple[float, float, float] | None = None
    camera: str = ""
    panorama: bool = False
    partial: bool = False  # A panorama that is not the whole sphere: not usable.

    @property
    def located(self) -> bool:
        return math.isfinite(self.lat)


def _dms(value) -> float:
    d, m, s = (float(v) for v in value)
    return d + m / 60.0 + s / 3600.0


def _timestamp(text: str | None, subsec: str | None) -> float | None:
    if not text:
        return None
    m = re.match(r"(\d{4}):(\d\d):(\d\d) (\d\d):(\d\d):(\d\d)", text.strip())
    if not m:
        return None
    import calendar
    y, mo, d, h, mi, s = (int(v) for v in m.groups())
    t = float(calendar.timegm((y, mo, d, h, mi, s)))
    if subsec and subsec.strip().isdigit():
        t += float("0." + subsec.strip())
    return t


def panorama_kind(path: Path, head: bytes, width: int, height: int, focal: bool, which: str = "auto") -> str:
    """``whole`` for a 360 panorama, ``part`` for one that does not cover the sphere, else "".

    ``auto`` believes the GPano block; without one, a photo exactly twice as wide as high that records
    no focal length is a panorama when its edges continue each other. ``all`` takes every photo of
    that shape, ``never`` none."""
    if which == "never":
        return ""
    double = abs(width - 2 * height) <= 2
    found = {k: m[1].strip().decode("ascii", "replace") for k, rx in _GPANO.items() if (m := rx.search(head))}
    if found.get("ProjectionType", "").lower() == "equirectangular":
        def covers(full: str, cropped: str) -> bool:
            try:
                return float(found[cropped]) >= 0.99 * float(found[full])
            except (KeyError, ValueError):
                return True
        whole = (double and covers("FullPanoWidthPixels", "CroppedAreaImageWidthPixels")
                 and covers("FullPanoHeightPixels", "CroppedAreaImageHeightPixels"))
        return "whole" if whole else "part"
    if not double or (which != "all" and focal):
        return ""
    if which == "all":
        return "whole"
    import cv2
    try:
        return "whole" if cube.wraps(cube.read(path, cv2.IMREAD_REDUCED_GRAYSCALE_8)) else ""
    except OSError:
        return ""


def read_photo(path: Path, root: Path | None = None, label: str = "", need_gps: bool = True,
               panoramas: str = "auto") -> Photo | None:
    """The photo's position and metadata; None when it cannot be read, or has no GPS while
    ``need_gps`` (without it, its position is NaN). ``label`` prefixes its name when the survey has
    several folders. ``panoramas``: see :func:`panorama_kind`."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            width, height = im.size
            exif = im.getexif()
            gps = exif.get_ifd(0x8825)
            sub = exif.get_ifd(0x8769)
    except OSError:
        return None
    try:
        located = bool(gps) and 2 in gps and 4 in gps and math.isfinite(_dms(gps[2]) + _dms(gps[4]))
    except (TypeError, ValueError, ZeroDivisionError):
        located = False
    if not located and need_gps:
        return None
    lat, lon = (_dms(gps[2]), _dms(gps[4])) if located else (math.nan, math.nan)
    if str(gps.get(1, "N")).upper().startswith("S"):
        lat = -lat
    if str(gps.get(3, "E")).upper().startswith("W"):
        lon = -lon
    alt = float(gps.get(6, 0.0) or 0.0) if located else math.nan
    if located and gps.get(5) in (b"\x01", 1):
        alt = -alt
    with path.open("rb") as f:
        head = f.read(131072)
    xmp = {k: (float(m[1]) if (m := rx.search(head)) else None) for k, rx in _XMP.items()}
    rel = path.relative_to(root) if root is not None else Path(path.name)
    if label:
        rel = Path(label) / rel
    name = safe_name(rel.as_posix())
    frame = _FRAME.match(path.stem)
    if frame:
        stream = (rel.parent / frame["clip"]).as_posix()
        order = float(frame["n"])
    else:
        stream = rel.parent.as_posix()
        order = _timestamp(sub.get(36867), sub.get(37521)) or 0.0
    camera = _camera(rel, exif, sub, width, height)
    kind = panorama_kind(path, head, width, height, bool(camera.split("|")[2].strip("0.")), panoramas)
    if kind == "whole":  # It looks everywhere: what it says of a gimbal is not its direction.
        name, camera = cube.photo_name(name), f"{camera}|360"
        xmp["pitch"] = xmp["yaw"] = xmp["roll"] = None
    return Photo(path=path, name=name, lat=lat, lon=lon, alt=alt, width=width, height=height,
                 stream=stream, order=order, rel_alt=xmp["rel_alt"], pitch=xmp["pitch"],
                 yaw=xmp["yaw"], roll=xmp["roll"], camera=camera,
                 panorama=kind == "whole", partial=kind == "part")


def _camera(rel: Path, exif, sub, width: int, height: int) -> str:
    """Photos with the same key share one set of lens parameters."""
    model = str(exif.get(272) or "").replace("\0", "").strip()
    try:
        focal = f"{float(sub.get(37386) or 0.0):.1f}"
    except (TypeError, ValueError, ZeroDivisionError):
        focal = ""
    return f"{rel.parent.as_posix()}|{model}|{focal}|{width}x{height}"


def safe_name(rel: str) -> str:
    """A photo's working name: its path below the survey folder, whitespace replaced (COLMAP's
    list files are whitespace-separated)."""
    return re.sub(r"\s+", "_", rel)


def labelled(roots: list[Path]) -> list[tuple[Path, str]]:
    """Each photo folder with the prefix its photos' names get: none for a single folder, else
    the folder's name (numbered when two share one)."""
    if len(roots) == 1:
        return [(Path(roots[0]), "")]
    out, seen = [], {}
    for root in roots:
        name = Path(root).name or Path(root).drive.rstrip(":") or "photos"
        seen[name] = seen.get(name, 0) + 1
        out.append((Path(root), name if seen[name] == 1 else f"{name}_{seen[name]}"))
    return out


def list_photos(root: Path, exclude: tuple[str, ...] = ()) -> list[Path]:
    """Every photo below ``root``, skipping the survey's own output folders and any folder whose
    name matches one of ``exclude`` (case-insensitive glob patterns)."""
    import fnmatch
    root = Path(root)
    pats = [e.lower() for e in exclude]
    out = []
    if "_survey" in root.parts:
        return out
    for folder, folders, names in os.walk(root):
        folders[:] = [f for f in folders if f != "_survey"
                      and not any(fnmatch.fnmatch(f.lower(), pat) for pat in pats)]
        out += [Path(folder, n) for n in names if Path(n).suffix.lower() in PHOTO_SUFFIXES]
    return sorted(out)

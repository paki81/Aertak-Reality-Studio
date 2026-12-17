"""Where a photo shows the sky, found by a small segmentation network (SkyWater-Seg: SegFormer
MiT-B2 with the classes other, sky, water, person) through ONNX Runtime: DirectML on any
DirectX 12 GPU, else the CPU.

A mask is kept as a small map of how sure the network is (:data:`SIDE` squared, int8, above 0 is
sky). Nothing is called sky without support: it must reach the photo's edge, lie above the horizon
where the camera's direction is known, and the photo must be in colour (the network takes plain
ground in thermal photos for sky)."""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from engine.sfm import cube

SIDE = 384
SKY = 1
STEPS = 12.0  # int8 steps per unit of logit.
LEAST = 0.002  # A patch smaller than this share of the photo is no sky.
MOST = 0.97  # A photo that is all sky is more likely a mistake.
GREY = 3.0  # Mean difference between colour channels below which a photo is grey.
HORIZON = 3.0  # Degrees below the horizon at which sky can still show, for a tilted frame.
STEEP = -55.0  # A gimbal pitch from which no horizon is in view.
IGNORED, SKY_ALPHA = 0, 128  # A target's alpha where nothing is learned, and where the sky is.
UP, DOWN = cube.FACES.index("up"), cube.FACES.index("down")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
UPRIGHT = {3: 2, 6: 3, 8: 1}  # EXIF orientation -> quarter turns (np.rot90) to upright.


def quarter_turns(camera, up) -> int:
    """The turns (np.rot90) that put a photo upright, from its camera and the world's ``up``."""
    x, y, _ = np.asarray(camera.view_matrix, np.float64)[:3, :3] @ np.asarray(up, np.float64)
    if np.hypot(x, y) < 0.2:
        return 0
    return (int(np.argmax([-y, x, y, -x]))) % 4


def above_horizon(camera, up, side: int = SIDE) -> np.ndarray:
    """Which of the map's cells look no lower than :data:`HORIZON` below the horizon."""
    proj = np.asarray(camera.proj_matrix, np.float64)
    x, y, z = np.asarray(camera.view_matrix, np.float64)[:3, :3] @ np.asarray(up, np.float64)
    ndc = (np.arange(side) + 0.5) / side * 2 - 1
    u = (ndc - proj[0, 2]) / proj[0, 0]
    v = (ndc[:, None] - proj[1, 2]) / proj[1, 1]
    height = (x * u + y * v + z) / np.sqrt(u * u + v * v + 1)
    return height >= np.sin(np.radians(-HORIZON))


def supported(sure: np.ndarray, allowed: np.ndarray | None = None, overhead: bool = False) -> np.ndarray | None:
    """``sure`` without the patches that cannot be sky; None when none is left. ``overhead``: the
    photo looks straight up, so it may be all sky, or sky in the middle only."""
    sky = sure > 0
    if allowed is not None:
        sky &= allowed
    count, labels, stats, _ = cv2.connectedComponentsWithStats(sky.astype(np.uint8), connectivity=4)
    h, w = sky.shape
    for k in range(1, count):
        x, y, cw, ch, area = stats[k]
        inside = not overhead and x > 0 and y > 0 and x + cw < w and y + ch < h
        if inside or area < LEAST * sky.size:
            sky[labels == k] = False
    if not sky.any() or (sky.mean() > MOST and not overhead):
        return None
    return np.where(sky, np.maximum(sure, 1), np.minimum(sure, 0)).astype(np.int8)


def at_points(sure: np.ndarray | None, x: np.ndarray, y: np.ndarray, width: int, height: int) -> np.ndarray:
    """Which points (in pixels of a photo of that size) lie in the sky."""
    if sure is None or not len(x):
        return np.zeros(len(x), bool)
    rows = np.clip((np.asarray(y) / height * sure.shape[0]).astype(int), 0, sure.shape[0] - 1)
    cols = np.clip((np.asarray(x) / width * sure.shape[1]).astype(int), 0, sure.shape[1] - 1)
    return sure[rows, cols] > 0


def into_alpha(sure: np.ndarray, width: int, height: int) -> np.ndarray:
    """A target's alpha channel: 255 to learn from, SKY_ALPHA in the sky, and IGNORED in a thin band
    on the sky's side of the edge, where the mask is not exact."""
    fine = cv2.resize(sure.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    sky = (fine > 0).astype(np.uint8)
    band = max(1, round(max(width, height) / SIDE))
    core = cv2.erode(sky, np.ones((2 * band + 1, 2 * band + 1), np.uint8), borderType=cv2.BORDER_REPLICATE)
    return np.where(core > 0, SKY_ALPHA, np.where(sky > 0, IGNORED, 255)).astype(np.uint8)


class SkyFinder:
    """The network, loaded at its first use; safe to call from several threads."""

    def __init__(self, model: str | Path) -> None:
        self.model = str(model)
        self._lock = threading.Lock()
        self._session = None
        self.on = ""

    def _load(self):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.log_severity_level = 3
        if "DmlExecutionProvider" in ort.get_available_providers():
            try:
                options.enable_mem_pattern = False
                session = ort.InferenceSession(self.model, options, providers=[
                    ("DmlExecutionProvider", {"performance_preference": "high_performance"}),
                    "CPUExecutionProvider"])
                session.run(None, {"input": np.zeros((1, 3, SIDE, SIDE), np.float32)})
                self.on = "GPU" if "DmlExecutionProvider" in session.get_providers() else "CPU"
                return session
            except Exception as error:  # noqa: BLE001 - a driver that cannot run it: the CPU can
                print(f"[sky] the GPU cannot run the sky network ({error}); using the CPU", flush=True)
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.on = "CPU"
        return ort.InferenceSession(self.model, options, providers=["CPUExecutionProvider"])

    def close(self) -> None:
        """Frees the network's GPU memory; it loads again when needed."""
        with self._lock:
            self._session = None

    def find(self, rgb: np.ndarray, turns: int = 0, allowed: np.ndarray | None = None,
             overhead: bool = False) -> np.ndarray | None:
        """The sky of a photo (uint8 RGB), as a map of how sure it is; None without sky."""
        small = cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        spread = small.max(axis=2).astype(np.float32) - small.min(axis=2)
        if float(spread.mean()) < GREY:
            return None
        if allowed is not None and not allowed.any():
            return None
        x = (np.rot90(small, turns).astype(np.float32) / 255 - MEAN) / STD
        with self._lock:
            if self._session is None:
                self._session = self._load()
            logits = self._session.run(None, {"input": x.transpose(2, 0, 1)[None]})[0][0]
        sure = logits[SKY] - np.delete(logits, SKY, axis=0).max(axis=0)
        sure = np.clip(np.rint(np.rot90(sure, -turns) * STEPS), -127, 127).astype(np.int8)
        return supported(sure, allowed, overhead)

    def of_sheet(self, path: Path) -> list[np.ndarray | None]:
        """The sky of each face of a panorama's sheet, with its margin; none is looked for below."""
        return [None if k == DOWN else self.find(face[..., ::-1], overhead=k == UP)
                for k, face in enumerate(cube.tiles(cube.read(path)))]

    def of_file(self, path: Path, pitch: float | None = None) -> np.ndarray | None:
        """The sky of a photo as stored (before its EXIF rotation)."""
        if pitch is not None and pitch < STEEP:
            return None
        from PIL import Image
        flags = cv2.IMREAD_REDUCED_COLOR_2 | cv2.IMREAD_IGNORE_ORIENTATION
        bgr = cv2.imread(str(path), flags)
        if bgr is None:
            bgr = cv2.imdecode(np.fromfile(path, np.uint8), flags)
        if bgr is None:
            return None
        with Image.open(path) as im:
            turns = UPRIGHT.get(im.getexif().get(274), 0)
        return self.find(bgr[..., ::-1], turns)


class SkyTargets:
    """The sky of the photos a model trains on, kept in ``folder`` so that it is found once."""

    def __init__(self, finder: SkyFinder, folder: Path | None = None, up=(0.0, 0.0, 1.0)) -> None:
        self.finder, self.folder, self.up = finder, folder and Path(folder), up
        self.found = self.photos = 0
        self.failed = False

    def alpha(self, name: str, rgb: np.ndarray, camera) -> np.ndarray | None:
        """The alpha channel for a photo (uint8 RGB), None when it shows no sky."""
        file = self.folder / f"{name}.sky.png" if self.folder else None
        sure = None
        if file is not None and file.is_file():
            stored = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_GRAYSCALE)
            if stored is not None and stored.shape == (SIDE, SIDE):
                sure = (stored.astype(np.int16) - 128).astype(np.int8)
            elif stored is not None:
                file = None  # A single pixel: no sky.
        if self.failed and sure is None:
            return None
        if sure is None and file is not None or self.folder is None:
            turns, allowed = 0, None
            if self.up is not None:
                turns, allowed = quarter_turns(camera, self.up), above_horizon(camera, self.up)
            try:
                sure = self.finder.find(rgb, turns, allowed, cube.split_name(name)[1] == UP)
            except Exception as error:  # noqa: BLE001 - a network that fails only means no masks
                if not self.failed:
                    print(f"[sky] the sky could not be masked: {error}", flush=True)
                self.failed = True
                return None
            if file is not None:
                file.parent.mkdir(parents=True, exist_ok=True)
                data = np.zeros((1, 1), np.uint8) if sure is None else (sure.astype(np.int16) + 128).astype(np.uint8)
                part = file.with_name(f"{file.name}.{threading.get_ident()}.part")
                cv2.imencode(".png", data)[1].tofile(part)
                part.replace(file)
        self.photos += 1
        if sure is None:
            return None
        self.found += 1
        return into_alpha(sure, rgb.shape[1], rgb.shape[0])

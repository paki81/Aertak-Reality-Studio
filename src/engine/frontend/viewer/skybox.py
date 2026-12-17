"""The sky behind the model in the 3D view: one that comes with Aertak, or any 360-degree picture. Only the view shows it:
the model, its training and every export are without."""
from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import slangpy as spy

WIDEST = 4096  # A wider picture is made smaller: 32 MB of video memory at most.
SKIES = Path(__file__).with_name("skies")  # From Poly Haven (CC0), see NOTICE.md.
FILTERS = [("360-degree image", "*.jpg;*.jpeg;*.png;*.hdr;*.tif;*.tiff;*.webp;*.bmp")]


def read_panorama(path: str | Path) -> np.ndarray:
    """A 360-degree picture (equirectangular, twice as wide as high) as RGBA (uint8, sRGB)."""
    import cv2
    data = np.fromfile(path, np.uint8)  # cv2.imread cannot open every path on Windows.
    image = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH) if len(data) else None
    if image is None:
        raise ValueError("it is not an image Aertak can read")
    height, width = image.shape[:2]
    if not 1.9 <= width / height <= 2.1:
        raise ValueError(f"a 360-degree image is twice as wide as it is high, this one is {width} x {height}")
    if width > WIDEST:
        image = cv2.resize(image, (WIDEST, WIDEST // 2), interpolation=cv2.INTER_AREA)
    if image.dtype == np.uint16:
        image = (image / 257.0 + 0.5).astype(np.uint8)
    elif image.dtype != np.uint8:  # Linear light without an upper limit (.hdr): exposed for its middle.
        light = np.maximum(np.nan_to_num(image.astype(np.float32), posinf=1e6), 0)
        light *= 0.35 / max(float(np.median(light.max(axis=2))), 1e-6)
        light = light * (1 + light / 16) / (1 + light)
        image = np.clip(np.where(light <= 0.0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - 0.055) * 255 + 0.5,
                        0, 255).astype(np.uint8)
    return np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGBA))


def rays(camera, up, turn: float = 0.0) -> np.ndarray:
    """Where the camera looks, in the sky's frame (east, north, up): the direction at the view's top left
    corner, and how it changes to the right and to the bottom edge (3 x 3, one per row). ``turn`` degrees turn
    the sky clockwise, seen from above."""
    proj, view = np.asarray(camera.proj_matrix, np.float64), np.asarray(camera.view_matrix, np.float64)[:3, :3]
    up = np.asarray(up, np.float64) / np.linalg.norm(up)
    north = np.eye(3)[1] if abs(up[1]) < 0.9 else np.eye(3)[2]
    north = north - up * (north @ up)
    north /= np.linalg.norm(north)
    east, a = np.cross(north, up), np.radians(turn)
    frame = np.stack([np.cos(a) * east - np.sin(a) * north, np.sin(a) * east + np.cos(a) * north, up])
    corners = np.array([[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]])
    look = np.c_[(corners - proj[:2, 2]) / [proj[0, 0], proj[1, 1]], np.ones(3)] @ view @ frame.T
    return np.stack([look[0], look[1] - look[0], look[2] - look[0]])


class Skybox:
    """The sky's texture. Pictures are read on a thread of their own; until then the last one stays."""

    def __init__(self, device: spy.Device, *, ready: Callable[[], None], problem: Callable[[str], None]) -> None:
        self._device, self._ready, self._problem = device, ready, problem
        self._shown: str | None = None
        self._asked: str | None = None
        self._read: tuple[str, np.ndarray | None] | None = None
        self._texture: spy.Texture | None = None

    def texture(self, encoder: spy.CommandEncoder, source: str | None) -> spy.Texture | None:
        """The texture for ``source`` (a file, None for no sky), uploaded with ``encoder`` when it is new.
        Called by the window's thread only."""
        if source is None:
            self._shown = self._asked = self._texture = None
            return None
        if source != self._shown and source != self._asked:
            self._asked = source
            threading.Thread(target=self._load, args=(source,), name="skybox", daemon=True).start()
        done = self._read
        if done is not None and done[0] == self._asked:
            self._read, self._asked, self._shown, pixels = None, None, done[0], done[1]
            self._texture = None
            if pixels is not None:
                self._texture = self._device.create_texture(
                    type=spy.TextureType.texture_2d, format=spy.Format.rgba8_unorm, width=pixels.shape[1],
                    height=pixels.shape[0], label="viewer_sky",
                    usage=spy.TextureUsage.shader_resource | spy.TextureUsage.copy_destination)
                encoder.upload_texture_data(self._texture, 0, 0, pixels)
        return self._texture

    def _load(self, source: str) -> None:
        pixels = None
        try:
            pixels = read_panorama(source)
        except Exception as error:  # noqa: BLE001 - the view goes on with a plain background
            self._problem(f"The sky image {Path(source).name} cannot be shown: {error}")
        if source == self._asked:
            self._read = source, pixels
            self._ready()

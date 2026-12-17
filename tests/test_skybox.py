"""The sky behind the model: where it is drawn, which pictures it takes, and that only the view shows it."""
import cv2
import numpy as np
import pytest

from engine.data.dataset import simple_camera
from engine.frontend.viewer import skybox
from engine.frontend.viewer.ui import studio


def _write(path, image) -> None:
    cv2.imencode(path.suffix, image)[1].tofile(path)


def _colours() -> np.ndarray:
    """North red, east green, south blue, west white; the top yellow and the bottom black."""
    image = np.zeros((90, 180, 4), np.uint8)
    for k, colour in enumerate([(0, 0, 255), (255, 255, 255), (255, 0, 0), (0, 255, 0)]):
        image[:, (np.arange(180) + 22) // 45 % 4 == k, :3] = colour
    image[:20, :, :3], image[70:, :, :3], image[..., 3] = (255, 255, 0), 0, 255
    return image


def test_rays_follow_the_camera_and_the_up_of_the_scene():
    for up, look in (((0, 0, 1), (0, 5, 0)), ((0, -1, 0), (0, 0, 5))):
        camera = simple_camera(200, 100, eye=(0, 0, 0), target=look, up=tuple(-np.array(up)))
        corner, right, down = skybox.rays(camera, up)
        middle = corner + 0.5 * right + 0.5 * down
        assert abs(middle[2]) < 1e-6                         # Level.
        assert (corner + 0.5 * right)[2] > 0 > (corner + 0.5 * right + down)[2]  # The sky is above.
        assert np.linalg.norm(right) == pytest.approx(2 * np.linalg.norm(down), rel=1e-5)


def test_turning_the_sky_moves_what_is_ahead():
    camera = simple_camera(200, 100, eye=(0, 0, 0), target=(0, 5, 0), up=(0, 0, -1))
    for turn, ahead in ((0, (0, 1, 0)), (90, (-1, 0, 0)), (180, (0, -1, 0)), (360, (0, 1, 0))):
        corner, right, down = skybox.rays(camera, (0, 0, 1), turn)
        np.testing.assert_allclose(corner + 0.5 * right + 0.5 * down, ahead, atol=1e-6)


@pytest.mark.parametrize("sky", studio.SKIES)
def test_the_skies_that_come_with_aertak_can_be_read(sky):
    pixels = skybox.read_panorama(studio.sky_source(studio.ViewportSettings(sky=sky)))
    assert pixels.shape == (2048, 4096, 4)


@pytest.mark.parametrize("name", ["cielo \u00e8 \u7a7a.jpg", "sky.png", "sky.hdr"])
def test_a_panorama_is_read(tmp_path, name):
    image = np.full((100, 200, 3), (200, 120, 60), np.uint8)
    _write(tmp_path / name, image.astype(np.float32) * 20 if name.endswith("hdr") else image)
    pixels = skybox.read_panorama(tmp_path / name)
    assert pixels.shape == (100, 200, 4) and pixels.dtype == np.uint8 and (pixels[..., 3] == 255).all()
    assert pixels[50, 50, 0] < pixels[50, 50, 1] < pixels[50, 50, 2]
    assert 60 < pixels[..., 2].mean() < 250


def test_a_wide_panorama_is_made_smaller_and_other_files_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(skybox, "WIDEST", 128)
    _write(tmp_path / "wide.png", np.zeros((100, 200, 3), np.uint8))
    assert skybox.read_panorama(tmp_path / "wide.png").shape == (64, 128, 4)
    _write(tmp_path / "photo.png", np.zeros((300, 400, 3), np.uint8))
    with pytest.raises(ValueError, match="twice as wide"):
        skybox.read_panorama(tmp_path / "photo.png")
    (tmp_path / "text.jpg").write_text("no image")
    with pytest.raises(ValueError, match="not an image"):
        skybox.read_panorama(tmp_path / "text.jpg")


def test_a_sky_lies_over_the_background_of_older_projects():
    assert [b[0] for b in studio.BACKGROUNDS] == ["Studio gradient", "Black", "Charcoal", "Mid gray", "White"]
    assert studio.sky_source(studio.ViewportSettings(background=4)) is None
    assert studio.sky_source(studio.ViewportSettings(sky="C:/my/sky.jpg")) == "C:/my/sky.jpg"


def _present(device, pixels, camera, alpha: float = 0.0, shown: str | None = "x"):
    import slangpy as spy

    from _gpu_testkit import get_slang_session
    from engine.frontend.viewer.ui.dock import Rect
    from engine.frontend.viewer.viewer import _Presenter
    w, h = camera.image_size
    presenter = _Presenter(device, get_slang_session(device, None))
    presenter.ensure(w, h)
    model = device.create_texture(format=spy.Format.rgba32_float, width=w, height=h,
                                  usage=spy.TextureUsage.shader_resource | spy.TextureUsage.copy_destination)
    model.copy_from_numpy(np.full((h, w, 4), (0.4 * alpha, 0, 0, alpha), np.float32))
    box = skybox.Skybox(device, ready=lambda: None, problem=lambda text: None)
    box._asked, box._read = "x", ("x", pixels)
    encoder = device.create_command_encoder()
    texture = box.texture(encoder, shown)
    presenter.record(encoder, source=model, src_size=(w, h), viewport=Rect(0, 0, w, h), has_scene=True, background=1,
                     sky=texture, sky_rays=skybox.rays(camera, (0, 0, 1)))
    device.submit_command_buffer(encoder.finish())
    device.wait_for_idle()
    return presenter.texture.to_numpy()[..., :3]


@pytest.mark.gpu
def test_each_direction_shows_its_part_of_the_picture(gpu_device):
    seen = {}
    for name, target, up in (("north", (0, 5, 0), (0, 0, -1)), ("east", (5, 0, 0), (0, 0, -1)),
                             ("south", (0, -5, 0), (0, 0, -1)), ("west", (-5, 0, 0), (0, 0, -1)),
                             ("top", (0, 0, 5), (0, 1, 0)), ("bottom", (0, 0, -5), (0, 1, 0))):
        out = _present(gpu_device, _colours(), simple_camera(48, 32, eye=(3, 2, 1), up=up,
                                                             target=tuple(np.add(target, (3, 2, 1)))))
        seen[name] = tuple(int(v) for v in out[16, 24])
    assert seen == {"north": (255, 0, 0), "east": (0, 255, 0), "south": (0, 0, 255), "west": (255, 255, 255),
                    "top": (255, 255, 0), "bottom": (0, 0, 0)}


@pytest.mark.gpu
def test_the_model_covers_the_sky_and_no_sky_leaves_the_plain_background(gpu_device):
    camera = simple_camera(48, 32, eye=(0, 0, 0), target=(0, 5, 0), up=(0, 0, -1))
    assert tuple(_present(gpu_device, _colours(), camera, alpha=1.0)[16, 24]) == (102, 0, 0)
    assert (_present(gpu_device, _colours(), camera, shown=None) == 0).all()


@pytest.mark.gpu
def test_a_picture_is_read_beside_the_window_and_a_bad_one_is_reported_once(gpu_device, tmp_path):
    import threading
    ready, problems = threading.Event(), []
    box = skybox.Skybox(gpu_device, ready=ready.set, problem=problems.append)
    _write(tmp_path / "sky.png", np.zeros((100, 200, 3), np.uint8))

    def show(source):
        ready.clear()
        encoder = gpu_device.create_command_encoder()
        box.texture(encoder, source)
        assert ready.wait(20)
        texture = box.texture(encoder, source)
        gpu_device.submit_command_buffer(encoder.finish())
        gpu_device.wait_for_idle()
        return texture
    assert show(str(tmp_path / "sky.png")).width == 200
    missing = str(tmp_path / "gone.jpg")
    assert show(missing) is None and len(problems) == 1 and "gone.jpg" in problems[0]
    assert box.texture(None, missing) is None and len(problems) == 1

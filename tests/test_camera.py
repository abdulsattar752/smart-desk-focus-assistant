"""How the camera is opened: HD by default, Motion-JPEG asked for HD modes (a fake capture device, no webcam)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.utils import camera as camera_module
from src.utils.camera import Camera, CameraError
from src.utils.config import CameraConfig


class FakeCapture:
    """Records every ``set()`` call and delivers black frames of the requested size."""

    instances: list["FakeCapture"] = []

    def __init__(self, index: int, backend: int) -> None:
        self.index, self.backend = index, backend
        self.calls: list[tuple[int, float]] = []
        self.size = {cv2.CAP_PROP_FRAME_WIDTH: 640.0, cv2.CAP_PROP_FRAME_HEIGHT: 480.0}
        self.opened = True
        FakeCapture.instances.append(self)

    def isOpened(self) -> bool:
        return self.opened

    def set(self, prop: int, value: float) -> bool:
        self.calls.append((prop, value))
        if prop in self.size:
            self.size[prop] = value
        return True

    def get(self, prop: int) -> float:
        return self.size.get(prop, 0.0)

    def read(self) -> tuple[bool, np.ndarray]:
        return True, np.zeros((int(self.size[cv2.CAP_PROP_FRAME_HEIGHT]), int(self.size[cv2.CAP_PROP_FRAME_WIDTH]), 3), np.uint8)

    def release(self) -> None:
        self.opened = False


@pytest.fixture(autouse=True)
def fake_capture(monkeypatch: pytest.MonkeyPatch) -> type[FakeCapture]:
    FakeCapture.instances = []
    monkeypatch.setattr(camera_module.cv2, "VideoCapture", FakeCapture)
    return FakeCapture


def opened(config: CameraConfig) -> FakeCapture:
    with Camera(config) as cam:
        assert cam.is_open
    return FakeCapture.instances[0]


class TestDefaults:
    def test_the_camera_opens_in_hd_by_default(self) -> None:
        config = CameraConfig()
        assert (config.width, config.height) == (1280, 720)


class TestMotionJpeg:
    def test_an_hd_request_asks_for_motion_jpeg_before_the_size(self) -> None:
        capture = opened(CameraConfig())
        props = [prop for prop, _ in capture.calls]
        assert props.index(cv2.CAP_PROP_FOURCC) < props.index(cv2.CAP_PROP_FRAME_WIDTH)
        assert (cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*"MJPG"))) in [(p, float(v)) for p, v in capture.calls]

    def test_a_small_request_leaves_the_format_to_the_driver(self) -> None:
        capture = opened(CameraConfig(width=640, height=480))
        assert cv2.CAP_PROP_FOURCC not in [prop for prop, _ in capture.calls]

    def test_the_requested_size_and_a_one_frame_buffer_are_still_set(self) -> None:
        capture = opened(CameraConfig())
        assert (cv2.CAP_PROP_FRAME_WIDTH, 1280) in capture.calls and (cv2.CAP_PROP_FRAME_HEIGHT, 720) in capture.calls
        assert (cv2.CAP_PROP_BUFFERSIZE, 1) in capture.calls

    def test_frames_arrive_at_the_requested_size(self) -> None:
        with Camera(CameraConfig()) as cam:
            assert cam.frame_size == (1280, 720)
            assert cam.read().shape == (720, 1280, 3)


class TestFailure:
    def test_a_camera_that_will_not_open_raises_the_friendly_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class Closed(FakeCapture):
            def __init__(self, index: int, backend: int) -> None:
                super().__init__(index, backend)
                self.opened = False

        monkeypatch.setattr(camera_module.cv2, "VideoCapture", Closed)
        with pytest.raises(CameraError, match="Could not open webcam"):
            Camera(CameraConfig()).open()

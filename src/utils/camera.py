"""Webcam access with explicit error handling and guaranteed release.

``Camera`` wraps :class:`cv2.VideoCapture`.  It is a context manager so the
device is released even when an exception interrupts the processing loop::

    with Camera(CameraConfig()) as cam:
        frame = cam.read()
"""

from __future__ import annotations

import logging
import os
import sys
import time

# The default Windows MSMF backend can take ~30 s to open some webcams because of
# hardware-transform initialisation.  This must be set *before* cv2 is imported.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2  # noqa: E402  (import order is intentional, see above)
import numpy as np  # noqa: E402

from src.utils.config import CameraConfig  # noqa: E402

logger = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or stops delivering frames."""


def _candidate_backends() -> list[tuple[str, int]]:
    """Capture backends to try, in order of preference for the current OS."""
    if sys.platform.startswith("win"):
        return [("DirectShow", cv2.CAP_DSHOW), ("MediaFoundation", cv2.CAP_MSMF), ("Any", cv2.CAP_ANY)]
    if sys.platform == "darwin":
        return [("AVFoundation", cv2.CAP_AVFOUNDATION), ("Any", cv2.CAP_ANY)]
    return [("V4L2", cv2.CAP_V4L2), ("Any", cv2.CAP_ANY)]


class Camera:
    """A single webcam stream.

    Args:
        config: Capture settings (device index, resolution, mirroring).
    """

    def __init__(self, config: CameraConfig) -> None:
        self._config = config
        self._capture: cv2.VideoCapture | None = None
        self.backend_name: str = "not opened"

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    @property
    def is_open(self) -> bool:
        """True while the underlying device is open."""
        return self._capture is not None and self._capture.isOpened()

    def open(self) -> None:
        """Open the webcam, trying several backends.

        Raises:
            CameraError: if no backend can open the device *and* deliver a frame.
        """
        if self.is_open:
            return

        failures: list[str] = []
        for backend_name, backend in _candidate_backends():
            capture = cv2.VideoCapture(self._config.index, backend)
            if not capture.isOpened():
                capture.release()
                failures.append(f"{backend_name}: could not open device {self._config.index}")
                continue

            if self._config.width >= 1280:
                # HD over USB 2 only reaches 30 fps as Motion-JPEG (raw YUY2 is limited to about 10 fps), so ask for it
                # first.  A driver that does not offer it keeps its own format; nothing else changes.
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.height)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # prefer fresh frames over queued ones

            if self._warm_up(capture):
                self._capture = capture
                self.backend_name = backend_name
                width, height = self.frame_size
                logger.info("Camera %d opened via %s (%dx%d)", self._config.index, backend_name, width, height)
                return

            capture.release()
            failures.append(f"{backend_name}: opened but returned no frames")

        raise CameraError(
            f"Could not open webcam {self._config.index}. Tried: {'; '.join(failures)}. "
            "Check that a camera is connected, that no other app (Zoom, Teams, browser) is using it, "
            "and that Windows Settings > Privacy > Camera allows desktop apps."
        )

    def _warm_up(self, capture: cv2.VideoCapture) -> bool:
        """Discard a few frames so auto-exposure settles; True if frames arrive."""
        got_frame = False
        for _ in range(max(1, self._config.warmup_frames)):
            ok, frame = capture.read()
            got_frame = ok and frame is not None and frame.size > 0
            if not got_frame:
                time.sleep(0.05)
        return got_frame

    def release(self) -> None:
        """Release the device.  Safe to call more than once."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
            logger.info("Camera %d released", self._config.index)

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.release()

    # ------------------------------------------------------------------ #
    # Frames
    # ------------------------------------------------------------------ #
    @property
    def frame_size(self) -> tuple[int, int]:
        """Actual ``(width, height)`` delivered by the driver (may differ from the request)."""
        if self._capture is None:
            return (self._config.width, self._config.height)
        return (
            int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def read(self) -> np.ndarray:
        """Grab one BGR frame (mirrored if configured).

        Raises:
            CameraError: if the camera is closed or a frame cannot be read
                (e.g. the device was unplugged).
        """
        if self._capture is None:
            raise CameraError("Camera is not open.")
        ok, frame = self._capture.read()
        if not ok or frame is None or frame.size == 0:
            raise CameraError("The webcam stopped delivering frames (was it unplugged or taken by another app?).")
        return cv2.flip(frame, 1) if self._config.mirror else frame

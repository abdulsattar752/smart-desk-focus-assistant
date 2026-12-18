"""Face detection and 478-point landmark tracking with MediaPipe FaceLandmarker.

MediaPipe 1.x only ships the *Tasks* API (the old ``mp.solutions.face_mesh`` was
removed).  The Tasks API needs a model file (``face_landmarker.task``, ~3.7 MB)
that is not bundled with the pip package, so :func:`ensure_face_model` downloads
it once into ``models/`` the first time the app runs.

Typical use::

    tracker = FaceTracker(settings.face)
    face = tracker.detect(frame_bgr, timestamp_s=time.monotonic())
    if face is not None:
        print(face.pixel_xy.shape)  # (478, 2)
    tracker.close()
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from src.utils.config import FaceConfig, resolve_path
from src.utils.model_download import download_model, model_is_present

logger = logging.getLogger(__name__)


class FaceModelError(RuntimeError):
    """Raised when the FaceLandmarker model cannot be found, downloaded or loaded."""


@dataclass(frozen=True, eq=False)
class FaceLandmarks:
    """Landmarks of one face in one frame.

    Attributes:
        normalized: Array of shape ``(N, 3)``; ``x``/``y`` are fractions of the
            image width/height (0..1), ``z`` is a relative depth value.
        frame_width: Width in pixels of the frame the landmarks belong to.
        frame_height: Height in pixels of that frame.
    """

    normalized: np.ndarray
    frame_width: int
    frame_height: int

    @cached_property
    def pixel_xy(self) -> np.ndarray:
        """Landmarks as ``(N, 2)`` float pixel coordinates.

        Geometry such as the Eye Aspect Ratio must be computed in *pixels*:
        normalised x and y are scaled by different sizes (width vs height), so
        distances measured in normalised units are distorted on a 4:3 frame.
        """
        scale = np.array([self.frame_width, self.frame_height], dtype=np.float32)
        return self.normalized[:, :2] * scale

    @cached_property
    def bounding_box(self) -> tuple[int, int, int, int]:
        """Tight ``(x1, y1, x2, y2)`` pixel box around all landmarks."""
        xy = self.pixel_xy
        x1, y1 = np.floor(xy.min(axis=0)).astype(int)
        x2, y2 = np.ceil(xy.max(axis=0)).astype(int)
        return int(x1), int(y1), int(x2), int(y2)

    @property
    def area(self) -> float:
        """Pixel area of the bounding box (used to pick the main face)."""
        x1, y1, x2, y2 = self.bounding_box
        return float(max(0, x2 - x1) * max(0, y2 - y1))


def ensure_face_model(config: FaceConfig) -> Path:
    """Return the path of the FaceLandmarker model, downloading it if missing.

    The download is a one-off (~3.7 MB) from Google's public MediaPipe model
    bucket.  It is written to a ``.part`` file first and renamed on success so
    an interrupted download can never leave a corrupt model behind.

    Raises:
        FaceModelError: if the file is missing and cannot be downloaded.
    """
    path = resolve_path(config.model_path)
    if model_is_present(path):
        return path
    return download_model(config.model_url, path, "Face model", FaceModelError)


class FaceTracker:
    """Detects the main face and returns its landmarks.

    Uses MediaPipe's ``VIDEO`` running mode: after the first detection the model
    *tracks* the face between frames, which is faster and steadier than running
    the full detector on every frame.  Timestamps passed to MediaPipe must be
    strictly increasing, which :meth:`detect` guarantees.

    Args:
        config: Model path and confidence thresholds.

    Raises:
        FaceModelError: if the model cannot be obtained or loaded.
    """

    def __init__(self, config: FaceConfig) -> None:
        self._config = config
        self._last_timestamp_ms = -1
        model_path = ensure_face_model(config)
        try:
            # Imported lazily so modules that only need the data classes (and the
            # unit tests) do not pay MediaPipe's import time.
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            self._mp = mp
            options = vision.FaceLandmarkerOptions(
                # Passing the bytes (not the path) avoids Windows non-ASCII path issues.
                base_options=BaseOptions(model_asset_buffer=model_path.read_bytes()),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=2,  # we keep the largest, so a person walking behind does not confuse us
                min_face_detection_confidence=config.min_detection_confidence,
                min_face_presence_confidence=config.min_presence_confidence,
                min_tracking_confidence=config.min_tracking_confidence,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:  # MediaPipe raises plain RuntimeError/ValueError subclasses
            raise FaceModelError(f"Failed to load the MediaPipe FaceLandmarker model: {exc}") from exc
        logger.info("FaceLandmarker ready (model: %s)", model_path.name)

    def detect(self, frame_bgr: np.ndarray, timestamp_s: float) -> FaceLandmarks | None:
        """Find the main face in a BGR frame.

        Args:
            frame_bgr: OpenCV frame (``H x W x 3``, uint8).
            timestamp_s: Monotonic capture time in seconds.

        Returns:
            Landmarks of the largest face, or ``None`` when no face is visible.
        """
        height, width = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = max(int(timestamp_s * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.face_landmarks:
            return None

        faces = [
            FaceLandmarks(
                normalized=np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32),
                frame_width=width,
                frame_height=height,
            )
            for landmarks in result.face_landmarks
        ]
        return max(faces, key=lambda face: face.area)

    def close(self) -> None:
        """Release the MediaPipe graph.  Safe to call more than once."""
        landmarker, self._landmarker = getattr(self, "_landmarker", None), None
        if landmarker is not None:
            landmarker.close()

    def __enter__(self) -> "FaceTracker":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()


def face_connections() -> dict[str, list[tuple[int, int]]]:
    """Landmark index pairs for the main face regions, grouped by name.

    Used by the overlay renderer to draw the face oval, eyes, brows, lips and
    irises as polylines.  Imported lazily for the same reason as in
    :class:`FaceTracker`.
    """
    from mediapipe.tasks.python import vision

    source = vision.FaceLandmarksConnections
    groups = {
        "oval": source.FACE_LANDMARKS_FACE_OVAL,
        "left_eye": source.FACE_LANDMARKS_LEFT_EYE,
        "right_eye": source.FACE_LANDMARKS_RIGHT_EYE,
        "left_brow": source.FACE_LANDMARKS_LEFT_EYEBROW,
        "right_brow": source.FACE_LANDMARKS_RIGHT_EYEBROW,
        "left_iris": source.FACE_LANDMARKS_LEFT_IRIS,
        "right_iris": source.FACE_LANDMARKS_RIGHT_IRIS,
        "lips": source.FACE_LANDMARKS_LIPS,
        "nose": source.FACE_LANDMARKS_NOSE,
    }
    return {name: [(c.start, c.end) for c in connections] for name, connections in groups.items()}

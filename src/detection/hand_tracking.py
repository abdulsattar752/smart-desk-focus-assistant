"""Hand detection and 21-point landmark tracking with MediaPipe HandLandmarker.

Like the face tracker, this uses MediaPipe's *Tasks* API in ``VIDEO`` mode: after
the first detection the model tracks each hand between frames, which is faster and
steadier than detecting from scratch every frame.  The model file
(``hand_landmarker.task``, ~7.8 MB) is downloaded once into ``models/``.

Hands entering and leaving the frame need no special handling here: a frame without
a hand simply returns an empty tuple, and the tracker re-acquires the hand the moment
it is visible again.

Typical use::

    tracker = HandTracker(settings.hands)
    for hand in tracker.detect(frame_bgr, time.monotonic()):
        print(hand.palm_center, hand.fingertips)
    tracker.close()
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.utils.config import HandsConfig, resolve_path
from src.utils.model_download import download_model, model_is_present

logger = logging.getLogger(__name__)

# MediaPipe's 21 hand landmarks: 0 = wrist, then four joints per finger (thumb, index, middle, ring, pinky).
HAND_LANDMARK_COUNT = 21
FINGERTIP_INDICES = (4, 8, 12, 16, 20)
PALM_INDICES = (0, 5, 9, 13, 17)  # wrist + the knuckle of each finger: a stable "palm centre"


class HandModelError(RuntimeError):
    """Raised when the HandLandmarker model cannot be found, downloaded or loaded."""


@dataclass(frozen=True, eq=False)
class HandLandmarks:
    """Landmarks of one hand in one frame.

    Attributes:
        normalized: Array ``(21, 3)``; ``x``/``y`` are fractions of the image width/height.
        frame_width: Width in pixels of the frame the landmarks belong to.
        frame_height: Height in pixels of that frame.
        handedness: ``"Left"`` or ``"Right"`` as reported by MediaPipe (it assumes a mirrored
            selfie image, which is what the camera module produces), or ``""`` if unknown.
        score: Handedness confidence (0..1).
    """

    normalized: np.ndarray
    frame_width: int
    frame_height: int
    handedness: str = ""
    score: float = 0.0

    @cached_property
    def pixel_xy(self) -> np.ndarray:
        """Landmarks as ``(21, 2)`` float pixel coordinates (distances must be measured in pixels)."""
        scale = np.array([self.frame_width, self.frame_height], dtype=np.float32)
        return self.normalized[:, :2] * scale

    @cached_property
    def bounding_box(self) -> tuple[float, float, float, float]:
        """Tight ``(x1, y1, x2, y2)`` pixel box around all 21 landmarks."""
        xy = self.pixel_xy
        x1, y1 = xy.min(axis=0)
        x2, y2 = xy.max(axis=0)
        return float(x1), float(y1), float(x2), float(y2)

    @cached_property
    def size(self) -> float:
        """The longer side of the bounding box in pixels: a stand-in for "how big is this hand"."""
        x1, y1, x2, y2 = self.bounding_box
        return max(x2 - x1, y2 - y1, 1.0)

    @cached_property
    def palm_center(self) -> tuple[float, float]:
        """Mean of the wrist and the four finger knuckles, in pixels."""
        x, y = self.pixel_xy[list(PALM_INDICES)].mean(axis=0)
        return float(x), float(y)

    @cached_property
    def fingertips(self) -> np.ndarray:
        """Thumb, index, middle, ring and pinky tips as ``(5, 2)`` pixel coordinates."""
        return self.pixel_xy[list(FINGERTIP_INDICES)]


def ensure_hand_model(config: HandsConfig) -> Path:
    """Return the path of the HandLandmarker model, downloading it if missing.

    Raises:
        HandModelError: if the file is missing and cannot be downloaded.
    """
    path = resolve_path(config.model_path)
    if model_is_present(path):
        return path
    return download_model(config.model_url, path, "Hand model", HandModelError)


class HandTracker:
    """Detects up to ``max_hands`` hands and returns their landmarks.

    Timestamps given to MediaPipe must be strictly increasing, which :meth:`detect`
    guarantees.

    Args:
        config: Model path, number of hands and confidence thresholds.

    Raises:
        HandModelError: if the model cannot be obtained or loaded.
    """

    def __init__(self, config: HandsConfig) -> None:
        self._config = config
        self._last_timestamp_ms = -1
        model_path = ensure_hand_model(config)
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            self._mp = mp
            options = vision.HandLandmarkerOptions(
                # Passing the bytes (not the path) avoids Windows non-ASCII path issues.
                base_options=BaseOptions(model_asset_buffer=model_path.read_bytes()),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=config.max_hands,
                min_hand_detection_confidence=config.min_detection_confidence,
                min_hand_presence_confidence=config.min_presence_confidence,
                min_tracking_confidence=config.min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as exc:  # MediaPipe raises plain RuntimeError/ValueError subclasses
            raise HandModelError(f"Failed to load the MediaPipe HandLandmarker model: {exc}") from exc
        logger.info("HandLandmarker ready (model: %s, up to %d hands)", model_path.name, config.max_hands)

    def detect(self, frame_bgr: np.ndarray, timestamp_s: float) -> tuple[HandLandmarks, ...]:
        """Find the hands in a BGR frame.

        Args:
            frame_bgr: OpenCV frame (``H x W x 3``, uint8).
            timestamp_s: Monotonic capture time in seconds.

        Returns:
            One :class:`HandLandmarks` per visible hand (empty when none is in view).
        """
        height, width = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = max(int(timestamp_s * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        result = self._landmarker.detect_for_video(image, timestamp_ms)
        hands: list[HandLandmarks] = []
        for index, landmarks in enumerate(result.hand_landmarks or []):
            label, score = "", 0.0
            if result.handedness and index < len(result.handedness) and result.handedness[index]:
                best = result.handedness[index][0]
                label, score = best.category_name or "", float(best.score or 0.0)
            hands.append(
                HandLandmarks(
                    normalized=np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32),
                    frame_width=width,
                    frame_height=height,
                    handedness=label,
                    score=score,
                )
            )
        return tuple(hands)

    def close(self) -> None:
        """Release the MediaPipe graph.  Safe to call more than once."""
        landmarker, self._landmarker = getattr(self, "_landmarker", None), None
        if landmarker is not None:
            landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()


@lru_cache(maxsize=1)
def hand_connections() -> tuple[tuple[int, int], ...]:
    """Landmark index pairs that make up the hand skeleton (used by the overlay renderer)."""
    from mediapipe.tasks.python import vision

    return tuple((c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS)

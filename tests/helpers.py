"""Shared builders and fakes for the unit tests (no camera, no models)."""

from __future__ import annotations

import numpy as np

from src.detection.eye_tracking import LEFT_EYE_EAR_INDICES, RIGHT_EYE_EAR_INDICES
from src.detection.face_tracking import FaceLandmarks
from src.core.recognition import HandsStatus, RecognitionStatus, RecognizedObject
from src.detection.hand_object import Association
from src.detection.hand_tracking import HandLandmarks


def held_status(
    label: str = "cell phone",
    association: Association = Association.HELD,
    confidence: float = 0.85,
    box: tuple[int, int, int, int] = (250, 170, 390, 310),
    hands: tuple[HandLandmarks, ...] = (),
) -> RecognitionStatus:
    """A recognition result with one confirmed object (what ``RecognitionEngine`` would return)."""
    obj = RecognizedObject(label, confidence, box, association, "", confirmed=True)
    return RecognitionStatus(
        objects_enabled=True,
        hands=HandsStatus(enabled=True, hands=hands),
        objects=(obj,),
        primary=obj,
    )


class FakeRecognition:
    """Stands in for ``RecognitionEngine`` inside a ``FocusEngine`` (records what the engine asks of it)."""

    def __init__(self) -> None:
        self.status = RecognitionStatus()
        self.warnings: list[str] = []
        self.classes = frozenset({"cup", "book", "bottle"})
        self.process_error: Exception | None = None
        self.process_calls = 0
        self.resets = 0
        self.closed = 0
        self.yolo: object | None = None
        self.applied: list[object] = []

    @property
    def selected_classes(self) -> frozenset[str]:
        return self.classes

    def load(self) -> list[str]:
        return list(self.warnings)

    def attach_yolo(self, yolo: object) -> list[str]:
        self.yolo = yolo
        return []

    def process(self, frame: np.ndarray, now: float) -> RecognitionStatus:
        self.process_calls += 1
        if self.process_error:
            raise self.process_error
        return self.status

    def apply_settings(self, settings: object) -> None:
        self.applied.append(settings)

    def reset(self) -> None:
        self.resets += 1

    def close(self) -> None:
        self.closed += 1


class StubYolo:
    """Stands in for ``YoloDetector`` inside a ``FocusEngine``; records how it was configured."""

    instances: list["StubYolo"] = []

    def __init__(self, config: object) -> None:
        self.configured: list[tuple[frozenset[str], float, float]] = []
        self.resets = 0
        StubYolo.instances.append(self)

    @property
    def class_names(self) -> frozenset[str]:
        return frozenset({"cell phone", "cup", "book", "bottle"})

    def configure(self, classes, min_confidence: float, min_interval_s: float) -> list[str]:
        self.configured.append((frozenset(classes), min_confidence, min_interval_s))
        return []

    def update_config(self, config: object) -> None:
        pass

    def reset(self) -> None:
        self.resets += 1


def make_eye(ear: float, width: float = 30.0) -> np.ndarray:
    """Six eye points (p1..p6) whose EAR is exactly ``ear`` and whose corner distance is ``width``."""
    half_gap = ear * width / 2.0
    return np.array(
        [
            [0, 0],
            [width / 3, half_gap],
            [2 * width / 3, half_gap],
            [width, 0],
            [2 * width / 3, -half_gap],
            [width / 3, -half_gap],
        ],
        dtype=float,
    )


def make_landmarks(
    left_ear: float,
    right_ear: float,
    width: int = 640,
    height: int = 480,
    left_width: float = 30.0,
    right_width: float = 30.0,
) -> FaceLandmarks:
    """A fake 478-point face whose eyes have the requested EAR and pixel width."""
    pixels = np.zeros((478, 2), dtype=np.float32)
    pixels[list(LEFT_EYE_EAR_INDICES)] = make_eye(left_ear, left_width) + [400, 200]
    pixels[list(RIGHT_EYE_EAR_INDICES)] = make_eye(right_ear, right_width) + [200, 200]
    normalized = np.zeros((478, 3), dtype=np.float32)
    normalized[:, 0] = pixels[:, 0] / width
    normalized[:, 1] = pixels[:, 1] / height
    return FaceLandmarks(normalized, width, height)


def make_hand(
    center: tuple[float, float] = (320.0, 240.0),
    size: float = 100.0,
    tips: dict[int, tuple[float, float]] | None = None,
    width: int = 640,
    height: int = 480,
) -> HandLandmarks:
    """A synthetic hand whose bounding box is about ``size`` pixels tall, centred on ``center``.

    Layout: wrist at the bottom, the four knuckles across the middle, fingertips at the top and the
    thumb tip to the left.  ``tips`` moves individual landmarks (index -> pixel position), which is how
    the tests put fingertips inside or outside an object box.
    """
    cx, cy = center
    pixels = np.tile(np.array([cx, cy], dtype=np.float32), (21, 1))
    pixels[0] = (cx, cy + size / 2)  # wrist
    for knuckle, dx in zip((5, 9, 13, 17), (-0.3, -0.1, 0.1, 0.3)):
        pixels[knuckle] = (cx + dx * size, cy)
    for tip, dx in zip((8, 12, 16, 20), (-0.3, -0.1, 0.1, 0.3)):
        pixels[tip] = (cx + dx * size, cy - size / 2)
    pixels[4] = (cx - 0.5 * size, cy - 0.1 * size)  # thumb tip
    for index, position in (tips or {}).items():
        pixels[index] = position
    normalized = np.zeros((21, 3), dtype=np.float32)
    normalized[:, 0] = pixels[:, 0] / width
    normalized[:, 1] = pixels[:, 1] / height
    return HandLandmarks(normalized, width, height, handedness="Right", score=0.95)


class FakeClock:
    """A controllable monotonic clock."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now

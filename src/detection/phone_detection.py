"""Mobile-phone detection with YOLOv8 (Ultralytics) plus temporal confirmation.

Three small classes with one job each:

* :class:`PhoneDetector` -- runs YOLOv8 on one frame and returns phone boxes.
* :class:`PhoneConfirmer` -- pure logic: a phone only counts once it has been
  seen in several consecutive inference runs, and only disappears after several
  consecutive misses.  A phone seen for a single frame never raises an alert.
* :class:`PhoneMonitor` -- decides *when* to run YOLO (it is by far the most
  expensive step, so it runs a few times per second, not on every frame) and
  feeds the results to the confirmer.

What is detected: the COCO class ``cell phone``.  The detector sees a phone *in
the frame*; it cannot know whether it is being used.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from src.detection.yolo_backend import YoloDetector, YoloModelError, ensure_yolo_model
from src.utils.config import PhoneConfig

logger = logging.getLogger(__name__)

PHONE_CLASS_NAME = "cell phone"  # COCO class name (id 67 in the standard 80-class list)

# The model-loading code now lives in ``yolo_backend`` (it is shared with object recognition).
# These names keep working for existing callers.
PhoneModelError = YoloModelError
ensure_phone_model = ensure_yolo_model


@dataclass(frozen=True)
class PhoneBox:
    """One detected phone: pixel corners and model confidence (0..1)."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float


@dataclass(frozen=True)
class PhoneStatus:
    """Phone-detection state for the current frame.

    Attributes:
        confirmed: True once a phone has been seen in enough consecutive runs.
        boxes: Boxes from the most recent inference (candidates or confirmed).
        confidence: Highest confidence among ``boxes`` (0 if none).
        consecutive_hits: Current streak of inference runs that contained a phone.
        inference_ran: True if YOLO actually ran for this frame.
        inference_ms: Duration of that inference (``None`` if it did not run).
    """

    confirmed: bool = False
    boxes: tuple[PhoneBox, ...] = ()
    confidence: float = 0.0
    consecutive_hits: int = 0
    inference_ran: bool = False
    inference_ms: float | None = None


class SupportsDetect(Protocol):
    """Anything that can find phones in a frame (the real detector or a test double)."""

    def detect(self, frame_bgr: np.ndarray) -> list[PhoneBox]: ...


class PhoneDetector:
    """Returns only ``cell phone`` detections from a YOLOv8 model.

    The model lives in a :class:`~src.detection.yolo_backend.YoloDetector`.  By default
    the phone detector creates (and owns) one; the focus engine instead passes the
    *shared* detector so object recognition and phone detection use a single model and
    a single inference per frame.

    Args:
        config: Model name, confidence threshold and inference size.
        yolo: A shared detector, or ``None`` to create a private one.

    Raises:
        PhoneModelError: if the weights cannot be obtained or are not a COCO model.
    """

    def __init__(self, config: PhoneConfig, yolo: YoloDetector | None = None) -> None:
        self._config = config
        self._owns_yolo = yolo is None
        self._yolo = yolo if yolo is not None else YoloDetector(config)
        if PHONE_CLASS_NAME not in self._yolo.class_names:
            raise PhoneModelError(
                f"{self._yolo.weights_name} has no {PHONE_CLASS_NAME!r} class; use a COCO-trained model such as yolov8n.pt."
            )
        self._configure_private_backend()
        logger.info("Phone detection ready: %s, class %r", self._yolo.weights_name, PHONE_CLASS_NAME)

    def _configure_private_backend(self) -> None:
        if self._owns_yolo:  # a shared backend is configured by whoever owns it (the focus engine)
            self._yolo.update_config(self._config)
            self._yolo.configure([PHONE_CLASS_NAME], self._config.confidence, 0.0)

    def update_config(self, config: PhoneConfig) -> None:
        """Apply new confidence / image-size values (the model itself is not reloaded)."""
        self._config = config
        self._configure_private_backend()

    def detect(self, frame_bgr: np.ndarray) -> list[PhoneBox]:
        """Find phones in a BGR frame.

        Returns:
            Boxes with confidence >= ``PhoneConfig.confidence``, highest first.
        """
        batch = self._yolo.detect(frame_bgr)
        return [
            PhoneBox(box.x1, box.y1, box.x2, box.y2, box.confidence)
            for box in batch.boxes  # already sorted by confidence
            if box.class_name == PHONE_CLASS_NAME and box.confidence >= self._config.confidence
        ]


# --------------------------------------------------------------------------- #
# Temporal filtering
# --------------------------------------------------------------------------- #
class PhoneConfirmer:
    """Requires a phone to persist across several inference runs before it counts.

    * Confirmed after ``confirm_detections`` consecutive runs that contain a phone.
    * Cleared after ``clear_detections`` consecutive runs without one (so a single
      missed detection while the phone is still in view does not drop the alert).

    Args:
        config: Confirmation / clearing run counts.
    """

    def __init__(self, config: PhoneConfig) -> None:
        self._config = config
        self._hits = 0
        self._misses = 0
        self._confirmed = False

    def update_config(self, config: PhoneConfig) -> None:
        """Apply new run counts without resetting the current streaks."""
        self._config = config

    def reset(self) -> None:
        """Forget all streaks."""
        self._hits = self._misses = 0
        self._confirmed = False

    def update(self, boxes: Sequence[PhoneBox]) -> PhoneStatus:
        """Register the result of one inference run and return the filtered status."""
        cfg = self._config
        if boxes:
            self._hits += 1
            self._misses = 0
            if self._hits >= cfg.confirm_detections:
                self._confirmed = True
        else:
            self._misses += 1
            self._hits = 0
            if self._misses >= cfg.clear_detections:
                self._confirmed = False

        return PhoneStatus(
            confirmed=self._confirmed,
            boxes=tuple(boxes),
            confidence=max((box.confidence for box in boxes), default=0.0),
            consecutive_hits=self._hits,
        )


# --------------------------------------------------------------------------- #
# Scheduling
# --------------------------------------------------------------------------- #
class PhoneMonitor:
    """Runs phone detection at a limited rate and filters the results over time.

    YOLO on a laptop CPU takes tens to hundreds of milliseconds, so running it on
    every camera frame would make the whole app stutter.  Instead it runs at most
    once per ``inference_interval_seconds``; in between, the latest status is
    returned (the confirmed/not-confirmed decision stays valid, the boxes are at
    most one interval old).

    Args:
        config: Phone settings.
        detector: Object with a ``detect(frame)`` method.  Defaults to a real
            :class:`PhoneDetector`; tests pass a fake.
    """

    def __init__(self, config: PhoneConfig, detector: SupportsDetect | None = None) -> None:
        self._config = config
        self._detector: SupportsDetect | None = detector
        self._yolo: YoloDetector | None = None
        self._confirmer = PhoneConfirmer(config)
        self._last_run: float | None = None
        self._last_status = PhoneStatus()

    def attach_yolo(self, yolo: YoloDetector) -> None:
        """Use a shared YOLO model (called by the focus engine) instead of loading a private one."""
        self._yolo = yolo

    def update_config(self, config: PhoneConfig) -> None:
        """Apply new settings; the YOLO model is only loaded when phone detection is enabled."""
        self._config = config
        self._confirmer.update_config(config)
        if isinstance(self._detector, PhoneDetector):
            self._detector.update_config(config)
        if not config.enabled:
            self.reset()

    def reset(self) -> None:
        """Forget all detections and streaks."""
        self._confirmer.reset()
        self._last_run = None
        self._last_status = PhoneStatus()

    def load(self) -> None:
        """Load (and if necessary download) the YOLO model now instead of on the first frame.

        Raises:
            PhoneModelError: if the model cannot be obtained or loaded.
        """
        if self._detector is None and self._config.enabled:
            self._detector = PhoneDetector(self._config, yolo=self._yolo)

    def process(self, frame_bgr: np.ndarray, now: float) -> PhoneStatus:
        """Return the phone status for this frame, running YOLO only when it is due.

        Args:
            frame_bgr: Current BGR frame.
            now: Current time in seconds (monotonic).
        """
        if not self._config.enabled:
            return PhoneStatus()

        due = self._last_run is None or now - self._last_run >= self._config.inference_interval_seconds
        if not due:
            return PhoneStatus(
                confirmed=self._last_status.confirmed,
                boxes=self._last_status.boxes,
                confidence=self._last_status.confidence,
                consecutive_hits=self._last_status.consecutive_hits,
            )

        self.load()  # normally already done at start-up; this is the safety net
        assert self._detector is not None
        started = time.perf_counter()
        boxes = self._detector.detect(frame_bgr)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        self._last_run = now
        status = self._confirmer.update(boxes)
        self._last_status = PhoneStatus(
            confirmed=status.confirmed,
            boxes=status.boxes,
            confidence=status.confidence,
            consecutive_hits=status.consecutive_hits,
            inference_ran=True,
            inference_ms=elapsed_ms,
        )
        return self._last_status

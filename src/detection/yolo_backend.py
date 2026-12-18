"""One shared YOLOv8 model for phone detection *and* object recognition.

YOLO is by far the most expensive step of the pipeline (tens to hundreds of
milliseconds per frame on a laptop CPU), so it must never run twice for the same
frame.  Two features need it:

* phone detection (``PhoneDetector`` -> focus state PHONE DETECTED), and
* object recognition ("You are holding a book").

Both read their boxes from the same :class:`YoloDetector`, which

* loads the model **once**,
* runs it for the *union* of the classes the consumers asked for,
* reuses the result when it is asked twice for the same frame (per-frame cache), and
* throttles itself: with ``min_interval_s`` set it only runs again after that much
  time has passed and otherwise returns the previous batch.

Consumers then filter the batch by class and by their own confidence threshold,
so adding the object feature does not change what phone detection reports.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from src.utils.config import PhoneConfig, resolve_path

logger = logging.getLogger(__name__)

_THROTTLE_SLACK = 0.9


class YoloModelError(RuntimeError):
    """Raised when the YOLO model cannot be found, downloaded or loaded."""


@dataclass(frozen=True)
class ObjectBox:
    """One YOLO detection: pixel corners, confidence (0..1) and the COCO class."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int
    class_name: str

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return float(self.width * self.height)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0


@dataclass(frozen=True)
class DetectionBatch:
    """The result of one YOLO inference.

    Attributes:
        boxes: All detections of the requested classes, highest confidence first.
        seq: Counts real inferences.  A consumer that sees the same ``seq`` twice is
            looking at the same result and must not count it as a new observation.
        inference_ms: How long that inference took.
        ran: True if *this call* ran YOLO, False if a cached batch was returned.
    """

    boxes: tuple[ObjectBox, ...] = ()
    seq: int = 0
    inference_ms: float = 0.0
    ran: bool = False


# --------------------------------------------------------------------------- #
# Model handling
# --------------------------------------------------------------------------- #
def disable_ultralytics_analytics() -> None:
    """Turn off Ultralytics' anonymous usage analytics (``sync``).

    This app handles webcam frames, so nothing should phone home by default.  The
    setting is stored in Ultralytics' own settings file; undo it with
    ``yolo settings sync=True``.
    """
    try:
        from ultralytics import settings

        if settings.get("sync", False):
            settings.update({"sync": False})
            logger.info("Ultralytics analytics disabled (settings: sync=False).")
    except Exception as exc:  # never let a telemetry switch break detection
        logger.debug("Could not change Ultralytics settings: %s", exc)


def ensure_yolo_model(config: PhoneConfig) -> Path:
    """Return the path of the YOLO weights, downloading them on first use.

    ``yolov8n.pt`` (~6 MB) is fetched from the official Ultralytics GitHub
    release into ``models/`` the first time the app runs.

    Raises:
        YoloModelError: if the file is missing and cannot be downloaded.
    """
    path = resolve_path(config.model_dir) / config.model_name
    if path.is_file():
        return path

    logger.info("YOLO weights not found at %s - downloading (one-time, ~6 MB)...", path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from ultralytics.utils.downloads import attempt_download_asset

        attempt_download_asset(str(path), progress=False)
    except Exception as exc:
        raise YoloModelError(
            f"Could not download {config.model_name} ({exc}). Download it manually from "
            f"https://github.com/ultralytics/assets/releases and save it as {path}."
        ) from exc
    if not path.is_file():
        raise YoloModelError(f"{config.model_name} is not an official Ultralytics asset and was not found at {path}.")
    return path


# --------------------------------------------------------------------------- #
# Detector
# --------------------------------------------------------------------------- #
class YoloDetector:
    """A loaded YOLOv8 model that serves several consumers with one inference per frame.

    Args:
        config: Model name / directory, image size and device (the ``PHONE_*`` settings).
        clock: Monotonic time source (injectable for tests).
        model: An already-loaded model object (``predict`` + ``names``).  Tests pass a fake;
            normally ``None`` and the weights are loaded from ``models/``.

    Raises:
        YoloModelError: if the weights cannot be obtained or loaded.
    """

    def __init__(self, config: PhoneConfig, clock: Callable[[], float] = time.monotonic, model: object | None = None) -> None:
        self._config = config
        self._clock = clock
        if model is not None:
            self._model = model
            self.weights_name = config.model_name
        else:
            disable_ultralytics_analytics()
            weights = ensure_yolo_model(config)
            try:
                from ultralytics import YOLO

                self._model = YOLO(str(weights))
            except Exception as exc:
                raise YoloModelError(f"Failed to load YOLO model {weights.name}: {exc}") from exc
            self.weights_name = weights.name
        self._names: dict[int, str] = dict(getattr(self._model, "names", {}) or {})
        self._ids_by_name = {name: class_id for class_id, name in self._names.items()}

        self._class_ids: tuple[int, ...] = ()
        self._min_confidence = config.confidence
        self._min_interval_s = 0.0

        self._cached: DetectionBatch | None = None
        self._cached_frame: np.ndarray | None = None
        self._last_run: float | None = None
        self._seq = 0

        # The first inference initialises lazily and is slow; pay that cost now.
        size = config.image_size
        self._predict(np.zeros((size, size, 3), dtype=np.uint8), classes=None, conf=1.0)
        logger.info("YOLO ready: %s (%d classes)", self.weights_name, len(self._names))

    # ------------------------------------------------------------------ #
    @property
    def class_names(self) -> frozenset[str]:
        """Every class name the model can output."""
        return frozenset(self._ids_by_name)

    def configure(self, class_names: Iterable[str], min_confidence: float, min_interval_s: float) -> list[str]:
        """Choose what the next inferences look for.

        Args:
            class_names: Classes to detect (the union over all consumers).
            min_confidence: The lowest confidence any consumer cares about.
            min_interval_s: Do not run YOLO more often than this (0 = on every call).

        Returns:
            Requested names the model does not know (they are ignored).
        """
        known: set[int] = set()
        unknown: list[str] = []
        for name in class_names:
            class_id = self._ids_by_name.get(name)
            if class_id is None:
                unknown.append(name)
            else:
                known.add(class_id)
        new_ids = tuple(sorted(known))
        if new_ids != self._class_ids or min_confidence != self._min_confidence:
            self._cached = None  # a result computed for other classes / thresholds must not be reused
            self._cached_frame = None
        self._class_ids = new_ids
        self._min_confidence = min_confidence
        self._min_interval_s = max(0.0, min_interval_s)
        return unknown

    def update_config(self, config: PhoneConfig) -> None:
        """Apply a new image size / device (the model itself is not reloaded)."""
        self._config = config

    def reset(self) -> None:
        """Forget the cached batch (new session)."""
        self._cached = None
        self._cached_frame = None
        self._last_run = None

    def detect(self, frame_bgr: np.ndarray) -> DetectionBatch:
        """Return detections for ``frame_bgr``, running YOLO only when necessary.

        * The same frame object asked twice -> the cached batch (``ran=False``).
        * A new frame within ``min_interval_s`` of the last inference -> the cached batch.
        * Otherwise YOLO runs and the result is cached.
        """
        if not self._class_ids:
            return DetectionBatch()
        now = self._clock()
        if self._cached is not None:
            if frame_bgr is self._cached_frame:
                return replace(self._cached, ran=False)
            # The throttle compares *start* times and allows 10% slack, so a consumer that schedules
            # itself on the same interval (the phone monitor) is never handed a stale batch just
            # because of float rounding or the time an inference took.
            if self._last_run is not None and now - self._last_run < _THROTTLE_SLACK * self._min_interval_s:
                return replace(self._cached, ran=False)

        started = time.perf_counter()
        boxes = self._predict(frame_bgr, classes=list(self._class_ids), conf=self._min_confidence)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        self._seq += 1
        self._last_run = now
        self._cached = DetectionBatch(boxes=tuple(boxes), seq=self._seq, inference_ms=elapsed_ms, ran=True)
        self._cached_frame = frame_bgr
        return self._cached

    # ------------------------------------------------------------------ #
    def _predict(self, frame_bgr: np.ndarray, classes: list[int] | None, conf: float) -> list[ObjectBox]:
        results = self._model.predict(
            source=frame_bgr,  # numpy arrays are interpreted as BGR (OpenCV convention)
            classes=classes,
            conf=conf,
            imgsz=self._config.image_size,
            device=self._config.device,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        coords = boxes.xyxy.cpu().numpy().astype(int)
        scores = boxes.conf.cpu().numpy()
        ids = boxes.cls.cpu().numpy().astype(int)
        found = [
            ObjectBox(int(x1), int(y1), int(x2), int(y2), float(score), int(class_id), self._names.get(int(class_id), str(class_id)))
            for (x1, y1, x2, y2), score, class_id in zip(coords, scores, ids)
        ]
        return sorted(found, key=lambda box: box.confidence, reverse=True)

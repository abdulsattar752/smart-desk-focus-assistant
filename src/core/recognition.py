"""Hand and object recognition: "what is in front of the camera, and is it in my hand?"

Data flow for one frame (``RecognitionEngine.process``)::

    frame --> HandTracker.detect ----------------> hands (0, 1 or 2 HandLandmarks)
    frame --> YoloDetector.detect (shared) ------> DetectionBatch  (a NEW batch only every ~0.3 s)
                  |  for every box of an allowed class:
                  |     best_association(hands, box) --> HELD / NEAR / NONE
                  |     confidence >= known?         --> named object
                  |     low confidence but in/near a hand --> "Unknown Object"
                  v
              ObjectTracker.update  (an object must be seen in several consecutive batches)
                  v
              RecognitionStatus  (hands, confirmed objects, the "primary" object)

Nothing here speaks or draws; the announcer (``alerts/announcer.py``) and the dashboard only *read*
the immutable :class:`RecognitionStatus`.

Honesty notes
-------------
* The app can only name what YOLOv8 knows (the 80 COCO classes).  Everything else is *not*
  recognised; low-confidence detections are shown as "Unknown Object", never guessed.
* "Held" is an estimate from 2-D geometry (see ``detection/hand_object.py``), not a grasp sensor.
* If no hand is found, objects are still named, but never described as held.
"""

from __future__ import annotations

import logging
import dataclasses
from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from src.detection.hand_object import Association, AssociationResult, best_association, rank
from src.detection.hand_tracking import HandLandmarks, HandModelError, HandTracker
from src.detection.object_catalog import UNKNOWN_LABEL, display_name, parse_class_list, spoken_name
from src.detection.phone_detection import PHONE_CLASS_NAME
from src.detection.yolo_backend import DetectionBatch, ObjectBox, YoloDetector
from src.utils.config import Settings

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Result types (immutable, safe to hand to the UI thread)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HandsStatus:
    """Hand-tracking result for the current frame.

    Attributes:
        enabled: Hand tracking is switched on (and not failed).
        hands: Landmarks of every visible hand.
        error: Why hand tracking is unavailable, if it failed to load.
    """

    enabled: bool = False
    hands: tuple[HandLandmarks, ...] = field(default=(), repr=False)
    error: str | None = None

    @property
    def count(self) -> int:
        """Number of visible hands (0, 1 or 2)."""
        return len(self.hands)


@dataclass(frozen=True)
class RecognizedObject:
    """One object the app is reporting.

    Attributes:
        label: COCO class name (``"cell phone"``) or :data:`UNKNOWN_LABEL`.
        confidence: YOLO confidence (0..1) of the best box.
        box: ``(x1, y1, x2, y2)`` in pixels.
        association: How it relates to the hand (``HELD`` is the *conservative* verdict over
            the last few YOLO runs).
        evidence: One sentence explaining the association.
        confirmed: True once it was seen in enough consecutive YOLO runs.
        source: Which recogniser named it: ``"yolo"`` (fast, 80 COCO classes) or ``"openvocab"``
            (text-prompted model, the everyday-object vocabulary).
        uncertain: The name is a good guess rather than a sure thing (confidence below
            ``OBJECTS_SURE_CONFIDENCE``).  The voice then says "appears to be" instead of "you are holding".
    """

    label: str
    confidence: float
    box: tuple[int, int, int, int]
    association: Association = Association.NONE
    evidence: str = ""
    confirmed: bool = False
    source: str = "yolo"
    uncertain: bool = False

    @property
    def is_unknown(self) -> bool:
        return self.label == UNKNOWN_LABEL

    @property
    def display_name(self) -> str:
        """Name for the screen, e.g. ``"Mobile Phone"`` or ``"Unknown Object"``."""
        return display_name(self.label)

    @property
    def spoken_name(self) -> str:
        """Name for the voice, e.g. ``"mobile phone"``."""
        return spoken_name(self.label)


@dataclass(frozen=True)
class RecognitionStatus:
    """Everything the recognition stage knows about one frame.

    Attributes:
        objects_enabled: Object recognition is switched on (and not failed).
        hands: Hand-tracking result.
        objects: Confirmed objects, best first.
        candidates: Objects seen but not yet confirmed (drawn thinly, never announced).
        primary: The object to report: held beats near beats alone, then higher confidence.
        error: Why object recognition is unavailable, if it failed.
        inference_ran: True if a *new* YOLO result arrived with this frame.
    """

    objects_enabled: bool = False
    hands: HandsStatus = field(default_factory=HandsStatus)
    objects: tuple[RecognizedObject, ...] = ()
    candidates: tuple[RecognizedObject, ...] = ()
    primary: RecognizedObject | None = None
    error: str | None = None
    inference_ran: bool = False


# --------------------------------------------------------------------------- #
# Temporal confirmation (pure logic)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Observation:
    """One object seen in one YOLO run (before any temporal filtering)."""

    label: str
    confidence: float
    box: tuple[int, int, int, int]
    association: AssociationResult


@dataclass
class _Track:
    hits: int = 0
    misses: int = 0
    confirmed: bool = False
    last: Observation | None = None
    history: deque[AssociationResult] = field(default_factory=lambda: deque(maxlen=2))


class ObjectTracker:
    """Requires an object to persist across several YOLO runs before it counts.

    * Confirmed after ``confirm`` consecutive runs that contain it; forgotten after ``clear``
      consecutive runs without it, so one missed detection does not drop it.
    * The reported association is the *weakest* of the last ``confirm`` observations: an object
      is only called "held" after the evidence agreed several times in a row, while a clear
      sign that the hand let go lowers it at once.

    The class knows nothing about cameras or YOLO; it is fed lists of :class:`Observation`.
    """

    def __init__(self, confirm: int, clear: int) -> None:
        self._confirm = max(1, confirm)
        self._clear = max(1, clear)
        self._tracks: dict[str, _Track] = {}

    def update_config(self, confirm: int, clear: int) -> None:
        """Apply new run counts without forgetting the current tracks."""
        self._confirm = max(1, confirm)
        self._clear = max(1, clear)
        for track in self._tracks.values():
            track.history = deque(track.history, maxlen=self._confirm)

    def reset(self) -> None:
        """Forget everything."""
        self._tracks.clear()

    def update(self, observations: Sequence[Observation]) -> tuple[list[RecognizedObject], list[RecognizedObject]]:
        """Register one YOLO run.

        Returns:
            ``(confirmed, pending)`` lists of :class:`RecognizedObject`, best first.
        """
        best: dict[str, Observation] = {}
        for obs in observations:  # one observation per label: the strongest association, then confidence
            current = best.get(obs.label)
            if current is None or (rank(obs.association.level), obs.confidence) > (rank(current.association.level), current.confidence):
                best[obs.label] = obs

        for label, obs in best.items():
            track = self._tracks.setdefault(label, _Track(history=deque(maxlen=self._confirm)))
            track.hits += 1
            track.misses = 0
            track.last = obs
            track.history.append(obs.association)
            if track.hits >= self._confirm:
                track.confirmed = True

        for label in list(self._tracks):
            if label in best:
                continue
            track = self._tracks[label]
            track.misses += 1
            track.hits = 0
            if track.misses >= self._clear:
                del self._tracks[label]

        return self._snapshot()

    def snapshot(self) -> tuple[list[RecognizedObject], list[RecognizedObject]]:
        """The current ``(confirmed, pending)`` lists without registering a new run."""
        return self._snapshot()

    def _snapshot(self) -> tuple[list[RecognizedObject], list[RecognizedObject]]:
        confirmed: list[RecognizedObject] = []
        pending: list[RecognizedObject] = []
        for label, track in self._tracks.items():
            if track.last is None:
                continue
            weakest = min(track.history, key=lambda a: rank(a.level)) if track.history else track.last.association
            item = RecognizedObject(
                label=label,
                confidence=track.last.confidence,
                box=track.last.box,
                association=weakest.level,
                evidence=weakest.evidence,
                confirmed=track.confirmed,
            )
            (confirmed if track.confirmed else pending).append(item)
        order = lambda o: (-rank(o.association), o.is_unknown, -o.confidence)  # noqa: E731
        return sorted(confirmed, key=order), sorted(pending, key=order)


# --------------------------------------------------------------------------- #
# The recognition stage
# --------------------------------------------------------------------------- #
class RecognitionEngine:
    """Hand tracking + object recognition + hand/object association for each frame.

    Collaborators can be injected (used by the tests).  The YOLO model is *shared* with phone
    detection: the focus engine creates one :class:`YoloDetector` and hands it over through
    :meth:`attach_yolo`.

    Args:
        settings: Application settings.
        hand_tracker: Optional pre-built hand tracker.
    """

    def __init__(self, settings: Settings, *, hand_tracker: HandTracker | None = None) -> None:
        self._settings = settings
        self._hands: HandTracker | None = hand_tracker
        self._hands_failed = False
        self._hands_error: str | None = None
        self._yolo: YoloDetector | None = None
        self._selected: frozenset[str] = frozenset()
        self._tracker = ObjectTracker(settings.objects.confirm_detections, settings.objects.clear_detections)
        self._last_seq = 0
        self._frame_counter = 0
        self._last_hands: tuple[HandLandmarks, ...] = ()
        self._last_status = RecognitionStatus()

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    @property
    def hands_error(self) -> str | None:
        """Why hand tracking is unavailable (``None`` if it is fine or disabled)."""
        return self._hands_error

    @property
    def selected_classes(self) -> frozenset[str]:
        """COCO classes the object recogniser wants from the shared YOLO model."""
        return self._selected

    def attach_yolo(self, yolo: YoloDetector) -> list[str]:
        """Use the shared YOLO model and resolve ``OBJECTS_CLASSES`` against its vocabulary.

        Returns:
            Warnings for configured class names the model does not know.
        """
        self._yolo = yolo
        return self._resolve_classes()

    def _resolve_classes(self) -> list[str]:
        if self._yolo is None:
            return []
        self._selected, unknown = parse_class_list(self._settings.objects.classes, self._yolo.class_names)
        if unknown:
            logger.warning("OBJECTS_CLASSES contains names the model does not know: %s", ", ".join(unknown))
            return [f"Unknown object class name(s) ignored: {', '.join(unknown)}."]
        return []

    def load(self) -> list[str]:
        """Load the hand model (downloading it on first use).

        Returns:
            Warnings for non-fatal problems (hand tracking unavailable); never raises for a
            missing hand model, so the rest of the app keeps working.
        """
        warnings: list[str] = []
        if self._settings.hands.enabled and self._hands is None and not self._hands_failed:
            try:
                self._hands = HandTracker(self._settings.hands)
            except HandModelError as exc:
                self._disable_hands(exc)
                warnings.append(f"Hand tracking is disabled: {exc}")
        return warnings

    def close(self) -> None:
        """Release the hand model.  Safe to call more than once."""
        tracker, self._hands = self._hands, None
        if tracker is not None:
            tracker.close()

    def reset(self) -> None:
        """Forget everything seen so far (new session)."""
        self._tracker.reset()
        self._last_seq = 0
        self._frame_counter = 0
        self._last_hands = ()
        self._last_status = RecognitionStatus()

    def apply_settings(self, settings: Settings) -> None:
        """Apply new thresholds to a running engine."""
        previous = self._settings
        self._settings = settings
        self._tracker.update_config(settings.objects.confirm_detections, settings.objects.clear_detections)
        if settings.objects.classes != previous.objects.classes:
            self._resolve_classes()
        if settings.hands.enabled and not previous.hands.enabled:
            self._hands_failed, self._hands_error = False, None  # allow a retry after a toggle
        if not settings.hands.enabled:
            self._last_hands = ()
        if not settings.objects.enabled:
            self._tracker.reset()

    # ------------------------------------------------------------------ #
    # Per-frame processing
    # ------------------------------------------------------------------ #
    def process(self, frame_bgr: np.ndarray, now: float) -> RecognitionStatus:
        """Analyse one frame.

        Args:
            frame_bgr: Camera frame (BGR).
            now: Monotonic timestamp of the frame in seconds.
        """
        settings = self._settings
        hands_status = self._run_hands(frame_bgr, now)

        objects_on = settings.objects.enabled and self._yolo is not None
        if not objects_on:
            error = None if not settings.objects.enabled else "Object recognition is unavailable."
            status = RecognitionStatus(objects_enabled=False, hands=hands_status, error=error)
            self._last_status = status
            return status

        batch = self._yolo.detect(frame_bgr)  # type: ignore[union-attr]
        fresh = batch.seq != self._last_seq and batch.seq > 0
        if fresh:
            self._last_seq = batch.seq
            observations = self._observe(batch, hands_status.hands)
            confirmed, pending = self._tracker.update(observations)
        else:
            confirmed, pending = self._tracker.snapshot()

        sure = settings.objects.sure_confidence
        confirmed = [dataclasses.replace(o, uncertain=o.confidence < sure) for o in confirmed]
        pending = [dataclasses.replace(o, uncertain=o.confidence < sure) for o in pending]
        status = RecognitionStatus(
            objects_enabled=True,
            hands=hands_status,
            objects=tuple(confirmed),
            candidates=tuple(pending),
            primary=confirmed[0] if confirmed else None,
            inference_ran=fresh,
        )
        self._last_status = status
        return status

    # ------------------------------------------------------------------ #
    def _run_hands(self, frame_bgr: np.ndarray, now: float) -> HandsStatus:
        cfg = self._settings.hands
        if not cfg.enabled or self._hands_failed:
            return HandsStatus(enabled=False, error=self._hands_error)
        if self._hands is None:  # safety net: normally loaded at start-up
            self.load()
            if self._hands is None:
                return HandsStatus(enabled=False, error=self._hands_error)

        self._frame_counter += 1
        if (self._frame_counter - 1) % cfg.frame_interval == 0:
            try:
                self._last_hands = self._hands.detect(frame_bgr, now)
            except Exception as exc:  # a hand-model crash must never take the whole app down
                logger.exception("Hand tracking failed")
                self._disable_hands(exc)
                return HandsStatus(enabled=False, error=self._hands_error)
        return HandsStatus(enabled=True, hands=self._last_hands)

    def _observe(self, batch: DetectionBatch, hands: Sequence[HandLandmarks]) -> list[Observation]:
        """Turn raw YOLO boxes into observations: choose a name (or "Unknown Object") and associate hands."""
        objects_cfg = self._settings.objects
        phone_cfg = self._settings.phone
        observations: list[Observation] = []
        for box in batch.boxes:
            if box.class_name not in self._selected:
                continue
            # If the phone detector would flag this box, the recogniser names it too (one rule, not two).
            known = objects_cfg.known_confidence
            if box.class_name == PHONE_CLASS_NAME and phone_cfg.enabled:
                known = min(known, phone_cfg.confidence)
            association = best_association(
                hands,
                box,
                held_min_fingertips=objects_cfg.held_min_fingertips,
                near_margin=objects_cfg.hand_margin,
            )
            if box.confidence >= known:
                label = box.class_name
            elif box.confidence >= objects_cfg.candidate_confidence and association.level is not Association.NONE:
                label = UNKNOWN_LABEL  # unsure what it is, but something is in/near the hand
            else:
                continue
            observations.append(
                Observation(label, box.confidence, (box.x1, box.y1, box.x2, box.y2), association)
            )
        return observations

    def _disable_hands(self, error: Exception) -> None:
        self._hands_failed = True
        self._hands_error = str(error)
        logger.error("Hand tracking disabled: %s", error)

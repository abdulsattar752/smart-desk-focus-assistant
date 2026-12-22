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

A second, slower tier names things YOLO does not know (see ``detection/openvocab*.py``)::

    hands present --> crop around the hand --> model process (low priority, seconds per picture)
                          |  newest result: select_hits (margin, hand/face dropped) --> association with the
                          |  hands *at request time* --> second ObjectTracker (needs several results in a row)
                          v
                      merged with the YOLO objects: a sure YOLO name wins, an unsure one can be replaced by a
                      clearly better open-vocabulary name, "unknown" YOLO boxes get a name when it is clear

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
from src.detection.openvocab import hand_region, hit_to_frame_box, select_hits
from src.detection.openvocab_client import STATE_READY, OpenVocabClient, OpenVocabInfo
from src.detection.phone_detection import PHONE_CLASS_NAME
from src.detection.yolo_backend import DetectionBatch, ObjectBox, YoloDetector
from src.utils.config import Settings

logger = logging.getLogger(__name__)


HANDS_GONE_SECONDS = 2.0  # open-vocabulary results are forgotten this long after the last hand disappeared


def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int], threshold: float = 0.3) -> bool:
    """True if two boxes describe (mostly) the same thing: IoU above ``threshold`` or one's centre inside the other."""
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a, area_b = max(1, (a[2] - a[0]) * (a[3] - a[1])), max(1, (b[2] - b[0]) * (b[3] - b[1]))
    if inter / (area_a + area_b - inter) >= threshold:
        return True

    def centre_inside(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> bool:
        cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
        return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]

    return centre_inside(a, b) or centre_inside(b, a)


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
        openvocab: State of the open-vocabulary model process (off / loading / ready / error).
    """

    objects_enabled: bool = False
    hands: HandsStatus = field(default_factory=HandsStatus)
    objects: tuple[RecognizedObject, ...] = ()
    candidates: tuple[RecognizedObject, ...] = ()
    primary: RecognizedObject | None = None
    error: str | None = None
    inference_ran: bool = False
    openvocab: OpenVocabInfo = field(default_factory=OpenVocabInfo)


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
    ambiguous: bool = False  # a near-identical rival name exists (open-vocabulary only)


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

    def __init__(self, confirm: int, clear: int, source: str = "yolo") -> None:
        self._confirm = max(1, confirm)
        self._clear = max(1, clear)
        self._source = source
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
                source=self._source,
                uncertain=track.last.ambiguous,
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
        openvocab: Optional pre-built open-vocabulary client (tests); otherwise one is created from
            ``settings.openvocab`` when :meth:`load` runs.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        hand_tracker: HandTracker | None = None,
        openvocab: OpenVocabClient | None = None,
    ) -> None:
        self._settings = settings
        self._hands: HandTracker | None = hand_tracker
        self._ov: OpenVocabClient | None = openvocab
        ov_cfg = settings.openvocab
        self._ov_tracker = ObjectTracker(ov_cfg.confirm_results, ov_cfg.clear_results, source="openvocab")
        self._ov_last_submit = float("-inf")
        self._ov_last_result = float("-inf")
        self._ov_hands_seen = float("-inf")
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
        self._ensure_openvocab()
        return warnings

    def _openvocab_wanted(self) -> bool:
        """The model is only useful (and only worth ~1 GB of memory) while hands *and* objects are being tracked."""
        s = self._settings
        return s.openvocab.enabled and s.objects.enabled and s.hands.enabled and not self._hands_failed

    def _ensure_openvocab(self) -> None:
        """Start the model process (in the background) if open-vocabulary recognition can be used."""
        if not self._openvocab_wanted():
            return
        if self._ov is None:
            self._ov = OpenVocabClient(self._settings.openvocab)
        self._ov.start()  # returns at once; the process loads (and the first time downloads) on its own

    def close(self) -> None:
        """Release the hand model and stop the model process.  Safe to call more than once."""
        tracker, self._hands = self._hands, None
        if tracker is not None:
            tracker.close()
        ov, self._ov = self._ov, None
        if ov is not None:
            ov.close()

    def reset(self) -> None:
        """Forget everything seen so far (new session)."""
        self._tracker.reset()
        self._ov_tracker.reset()
        self._ov_last_submit = self._ov_last_result = self._ov_hands_seen = float("-inf")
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
            self._ov_tracker.reset()
        ov = settings.openvocab
        self._ov_tracker.update_config(ov.confirm_results, ov.clear_results)
        if not self._openvocab_wanted():
            self._ov_tracker.reset()
            client, self._ov = self._ov, None
            if client is not None:
                client.close()  # frees the model's memory; switching the features back on starts it again
        elif self._ov is not None:
            self._ov.apply_config(ov)
        else:
            self._ensure_openvocab()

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
        confirmed = [dataclasses.replace(o, uncertain=o.uncertain or o.confidence < sure) for o in confirmed]
        pending = [dataclasses.replace(o, uncertain=o.uncertain or o.confidence < sure) for o in pending]

        ov_info = OpenVocabInfo()
        if settings.openvocab.enabled and self._ov is not None:
            ov_confirmed, ov_pending, ov_info = self._run_openvocab(frame_bgr, hands_status.hands, now, confirmed)
            confirmed = self._merge(confirmed, ov_confirmed)
            pending = pending + ov_pending
        status = RecognitionStatus(
            objects_enabled=True,
            hands=hands_status,
            objects=tuple(confirmed),
            candidates=tuple(pending),
            primary=confirmed[0] if confirmed else None,
            inference_ran=fresh,
            openvocab=ov_info,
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

    # ------------------------------------------------------------------ #
    # Open-vocabulary tier
    # ------------------------------------------------------------------ #
    def _run_openvocab(
        self,
        frame_bgr: np.ndarray,
        hands: Sequence[HandLandmarks],
        now: float,
        yolo_confirmed: Sequence[RecognizedObject],
    ) -> tuple[list[RecognizedObject], list[RecognizedObject], OpenVocabInfo]:
        """Collect the newest model result, ask for the next one, and return the tracked objects.

        Never waits: the model process answers seconds later and the result is picked up by a later frame.
        """
        assert self._ov is not None
        cfg = self._settings.openvocab
        info = self._ov.info
        if hands:
            self._ov_hands_seen = now

        result = self._ov.poll()
        if result is not None:
            self._ov_last_result = now
            observations = self._observe_openvocab(result)
            confirmed, pending = self._ov_tracker.update(observations)
        else:
            confirmed, pending = self._ov_tracker.snapshot()

        # No hand for a moment, or no fresh result for a long time: what was seen is no longer evidence.
        if now - self._ov_hands_seen > HANDS_GONE_SECONDS or now - self._ov_last_result > cfg.max_age_seconds:
            if confirmed or pending:
                self._ov_tracker.reset()
            confirmed, pending = [], []

        if hands and info.state == STATE_READY and not info.busy and now - self._ov_last_submit >= cfg.interval_seconds:
            sure_yolo = any(
                o.association is Association.HELD and not o.is_unknown and not o.uncertain for o in yolo_confirmed
            )
            if not (cfg.skip_when_sure and sure_yolo):
                height, width = frame_bgr.shape[:2]
                region = hand_region(hands, width, height, cfg.crop_padding)
                if region is not None:
                    left, top, right, bottom = region
                    if self._ov.submit(frame_bgr[top:bottom, left:right], (region, tuple(hands))):
                        self._ov_last_submit = now

        sure = cfg.sure_confidence
        confirmed = [dataclasses.replace(o, uncertain=o.uncertain or o.confidence < sure) for o in confirmed]
        pending = [dataclasses.replace(o, uncertain=o.uncertain or o.confidence < sure) for o in pending]
        return confirmed, pending, self._ov.info

    def _observe_openvocab(self, result) -> list[Observation]:  # noqa: ANN001 - OpenVocabResult
        """Turn one model result into observations: a name, "Unknown Object", or nothing.

        Only objects **in or near the hand** are kept (the picture is a crop around the hand, so everything
        else is background), and the association uses the hands as they were when the picture was taken.
        """
        assert self._ov is not None
        objects_cfg, cfg = self._settings.objects, self._settings.openvocab
        region, hands = result.meta
        hits = select_hits(
            result.logits,
            result.boxes,
            self._ov.labels,
            self._ov.negatives,
            candidate=cfg.candidate_confidence,
            margin=cfg.margin,
        )
        observations: list[Observation] = []
        for hit in hits:
            x1, y1, x2, y2 = hit_to_frame_box(hit, region)
            association = best_association(
                hands,
                ObjectBox(x1, y1, x2, y2, hit.score, -1, hit.label),
                held_min_fingertips=objects_cfg.held_min_fingertips,
                near_margin=objects_cfg.hand_margin,
            )
            if association.level is Association.NONE:
                continue  # background: the crop is centred on the hand, anything not touching it is not "in your hand"
            if hit.is_named(cfg.name_confidence, cfg.margin):
                label, ambiguous = hit.label, hit.ambiguous
            elif association.level is Association.HELD:
                label, ambiguous = UNKNOWN_LABEL, False  # something is in the hand but the name is not clear enough
            else:
                continue
            observations.append(Observation(label, hit.score, (x1, y1, x2, y2), association, ambiguous))
        return observations

    @staticmethod
    def _merge(yolo: list[RecognizedObject], openvocab: list[RecognizedObject]) -> list[RecognizedObject]:
        """Combine the two tiers' confirmed objects (best first).

        * A confident YOLO name always wins over an overlapping open-vocabulary one.
        * An unsure YOLO name (or an "Unknown Object") is replaced by an overlapping open-vocabulary name
          that is more confident; an open-vocabulary "Unknown Object" never replaces a YOLO name.
        * Open-vocabulary objects elsewhere are added.
        """
        merged = list(yolo)
        for extra in openvocab:
            rivals = [o for o in merged if _overlaps(o.box, extra.box)]
            if not rivals:
                merged.append(extra)
                continue
            if extra.is_unknown:
                continue
            replaceable = [o for o in rivals if o.is_unknown or (o.uncertain and extra.confidence > o.confidence)]
            if len(replaceable) == len(rivals):
                merged = [o for o in merged if o not in rivals] + [extra]
        order = lambda o: (-rank(o.association), o.is_unknown, o.uncertain, -o.confidence)  # noqa: E731
        return sorted(merged, key=order)

    def _disable_hands(self, error: Exception) -> None:
        self._hands_failed = True
        self._hands_error = str(error)
        logger.error("Hand tracking disabled: %s", error)

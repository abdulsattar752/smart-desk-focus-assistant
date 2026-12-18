"""The focus engine: combines every detector into one decision per frame.

Data flow for one frame (``FocusEngine.process``)::

    frame --> FaceTracker.detect ---------> FaceLandmarks | None
                 |-> compute_ear ---------> EarReading --> EyeClosureDetector --> EyeStatus
                 |-> HeadPoseEstimator ---> HeadPose  --> AttentionTracker   --> AttentionStatus
    frame --> PhoneMonitor.process -------> PhoneStatus
                                   all three --> resolve_state --> FocusState
    frame --> RecognitionEngine.process --> RecognitionStatus   (hands + objects; does not affect the
                                                                 focus state, it is carried alongside)

Phone detection and object recognition share ONE YOLO model (``YoloDetector``): the engine
creates it, tells it which classes and confidence the two consumers need, and attaches it to both.

The engine knows nothing about Streamlit, OpenCV windows or voice: it takes a
frame and a timestamp and returns an immutable :class:`FocusSnapshot`.  That
keeps detection logic separate from the dashboard and easy to test.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from src.alerts.voice_alert import AlertType
from src.detection.attention import AttentionState, AttentionStatus, AttentionTracker, HeadPoseEstimator
from src.detection.eye_tracking import EyeClosureDetector, EyeStatus, compute_ear
from src.detection.face_tracking import FaceLandmarks, FaceTracker
from src.core.recognition import RecognitionEngine, RecognitionStatus
from src.detection.phone_detection import PHONE_CLASS_NAME, PhoneModelError, PhoneMonitor, PhoneStatus
from src.detection.yolo_backend import YoloDetector
from src.utils.config import AlertConfig, Settings

logger = logging.getLogger(__name__)


class FocusState(str, Enum):
    """The single overall state shown to the user."""

    FOCUSED = "FOCUSED"
    DISTRACTED = "DISTRACTED"
    DROWSY = "DROWSY"
    PHONE_DETECTED = "PHONE DETECTED"
    NO_FACE = "NO FACE"


def resolve_state(eyes: EyeStatus, attention: AttentionStatus, phone: PhoneStatus) -> FocusState:
    """Combine the detector outputs into one :class:`FocusState`.

    Priority (highest first) -- the most specific / most actionable cause wins:

    1. ``PHONE_DETECTED`` -- a phone was confirmed over several detections.
    2. ``DROWSY``         -- eyes closed longer than the prolonged-closure limit.
    3. ``NO_FACE``        -- the face has been missing longer than the grace period.
    4. ``DISTRACTED``     -- head turned away longer than the look-away limit.
    5. ``FOCUSED``        -- none of the above.
    """
    if phone.confirmed:
        return FocusState.PHONE_DETECTED
    if eyes.prolonged_closure:
        return FocusState.DROWSY
    if attention.state is AttentionState.NO_FACE:
        return FocusState.NO_FACE
    if attention.state is AttentionState.LOOKING_AWAY:
        return FocusState.DISTRACTED
    return FocusState.FOCUSED


def alert_for_state(state: FocusState, state_duration_s: float, config: AlertConfig) -> AlertType | None:
    """Choose which voice alert (if any) matches the current state.

    ``FOCUSED`` and ``NO_FACE`` are silent: speaking to an empty chair is pointless.
    Being distracted for a long time escalates from "You are looking away" to the
    firmer "Please focus on your work".
    """
    if state is FocusState.PHONE_DETECTED:
        return AlertType.PHONE
    if state is FocusState.DROWSY:
        return AlertType.EYES_CLOSED
    if state is FocusState.DISTRACTED:
        if state_duration_s >= config.escalate_after_seconds:
            return AlertType.FOCUS_REMINDER
        return AlertType.LOOKING_AWAY
    return None


@dataclass(frozen=True)
class FocusSnapshot:
    """Everything the engine knows about one processed frame.

    Attributes:
        timestamp: Monotonic time the frame was processed.
        state: Overall focus state.
        state_duration_s: How long the engine has been in ``state``.
        face_present: True if a face was found in this frame.
        eyes: Eye status (EAR, closed, blink count ...).
        attention: Head-direction status (yaw, pitch, state ...).
        phone: Phone-detection status.
        landmarks: Face landmarks for drawing (``None`` if no face).
        phone_error: Why phone detection is unavailable, if it failed to load.
        processing_ms: Time spent in :meth:`FocusEngine.process`.
        recognition: Hands and recognised objects (does not influence ``state``).
    """

    timestamp: float
    state: FocusState
    state_duration_s: float
    face_present: bool
    eyes: EyeStatus
    attention: AttentionStatus
    phone: PhoneStatus
    landmarks: FaceLandmarks | None = field(default=None, repr=False)
    phone_error: str | None = None
    processing_ms: float = 0.0
    recognition: RecognitionStatus = field(default_factory=RecognitionStatus, repr=False)


class FocusEngine:
    """Runs all detectors on a frame and returns a :class:`FocusSnapshot`.

    Collaborators can be injected (used by the tests); by default they are built
    from ``settings``.

    Args:
        settings: Application settings.
        face_tracker: Optional pre-built face tracker.
        phone_monitor: Optional pre-built phone monitor.
        eye_detector: Optional pre-built eye-closure detector.
        attention_tracker: Optional pre-built attention tracker.
        pose_estimator: Optional pre-built head-pose estimator.
        recognition: Optional pre-built hand / object recognition stage.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        face_tracker: FaceTracker | None = None,
        phone_monitor: PhoneMonitor | None = None,
        eye_detector: EyeClosureDetector | None = None,
        attention_tracker: AttentionTracker | None = None,
        pose_estimator: HeadPoseEstimator | None = None,
        recognition: RecognitionEngine | None = None,
    ) -> None:
        self._settings = settings
        self._face_tracker = face_tracker
        self._phone = phone_monitor or PhoneMonitor(settings.phone)
        self._eyes = eye_detector or EyeClosureDetector(settings.eyes)
        self._attention = attention_tracker or AttentionTracker(settings.attention)
        self._pose = pose_estimator or HeadPoseEstimator()
        self._recognition = recognition or RecognitionEngine(settings)
        self._yolo: YoloDetector | None = None  # the ONE YOLO model, shared by phone + object recognition

        self._state = FocusState.NO_FACE
        self._state_since: float | None = None
        self._phone_error: str | None = None
        self._phone_failed = False
        self._objects_error: str | None = None
        self._objects_failed = False

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    @property
    def settings(self) -> Settings:
        """The settings currently in effect."""
        return self._settings

    @property
    def phone_error(self) -> str | None:
        """Why phone detection is unavailable (``None`` if it is fine or disabled)."""
        return self._phone_error

    @property
    def objects_error(self) -> str | None:
        """Why object recognition is unavailable (``None`` if it is fine or disabled)."""
        return self._objects_error

    def load(self) -> list[str]:
        """Load the models.  Call once before :meth:`process`.

        Returns:
            Human-readable warnings for *non-fatal* problems (e.g. phone detection or the
            hand model could not be loaded; the rest of the app still works).

        Raises:
            FaceModelError: if the face model cannot be loaded (fatal).
        """
        warnings: list[str] = []
        if self._face_tracker is None:
            self._face_tracker = FaceTracker(self._settings.face)

        warnings.extend(self._load_shared_yolo())
        if self._settings.phone.enabled and not self._phone_failed:
            try:
                self._phone.load()
            except PhoneModelError as exc:
                self._disable_phone(exc)
                warnings.append(f"Phone detection is disabled: {exc}")
        warnings.extend(self._recognition.load())  # the hand model (non-fatal)
        self._configure_yolo()
        return warnings

    def close(self) -> None:
        """Release model resources.  Safe to call more than once."""
        if self._face_tracker is not None:
            self._face_tracker.close()
            self._face_tracker = None
        self._recognition.close()

    def start_session(self) -> None:
        """Reset all temporal state and begin attention calibration (new session)."""
        self._eyes.reset()
        self._attention.reset()
        self._attention.start_calibration()
        self._pose.reset()
        self._phone.reset()
        self._recognition.reset()
        if self._yolo is not None:
            self._yolo.reset()
        self._state = FocusState.NO_FACE
        self._state_since = None

    def recalibrate(self) -> None:
        """Re-learn the "looking at the screen" reference pose (user is looking at the screen)."""
        self._attention.start_calibration(strict=False)  # explicit user request: accept any pose

    def apply_settings(self, settings: Settings) -> None:
        """Apply new thresholds to a running engine without restarting it."""
        previous = self._settings
        self._settings = settings
        self._eyes.update_config(settings.eyes)
        self._attention.update_config(settings.attention)
        self._phone.update_config(settings.phone)
        if settings.phone.enabled and not previous.phone.enabled:
            self._phone_failed, self._phone_error = False, None  # allow a retry after a toggle
        if settings.objects.enabled and not previous.objects.enabled:
            self._objects_failed, self._objects_error = False, None
        self._recognition.apply_settings(settings)
        self._load_shared_yolo()  # a feature switched on at run time may need the model for the first time
        self._configure_yolo()

    # ------------------------------------------------------------------ #
    # Per-frame processing
    # ------------------------------------------------------------------ #
    def process(self, frame_bgr: np.ndarray, now: float) -> FocusSnapshot:
        """Analyse one frame.

        Args:
            frame_bgr: Camera frame (BGR).
            now: Monotonic timestamp of the frame in seconds.
        """
        if self._face_tracker is None:
            raise RuntimeError("FocusEngine.load() must be called before process().")
        started = time.perf_counter()

        face = self._face_tracker.detect(frame_bgr, now)

        reading = None
        pose = None
        if face is not None:
            try:
                reading = compute_ear(face)
            except ValueError as exc:  # degenerate landmarks: treat as "eyes unknown"
                logger.debug("EAR skipped: %s", exc)
            pose = self._pose.estimate(face)
        else:
            self._pose.reset()

        eyes = self._eyes.update(reading, now)
        attention = self._attention.update(pose if face is not None else None, now)
        phone = self._run_phone_detection(frame_bgr, now)
        recognition = self._run_recognition(frame_bgr, now)

        state = resolve_state(eyes, attention, phone)
        if state is not self._state or self._state_since is None:
            self._state, self._state_since = state, now

        return FocusSnapshot(
            timestamp=now,
            state=state,
            state_duration_s=now - self._state_since,
            face_present=face is not None,
            eyes=eyes,
            attention=attention,
            phone=phone,
            landmarks=face,
            phone_error=self._phone_error,
            processing_ms=(time.perf_counter() - started) * 1000.0,
            recognition=recognition,
        )

    # ------------------------------------------------------------------ #
    # Shared YOLO model
    # ------------------------------------------------------------------ #
    def _load_shared_yolo(self) -> list[str]:
        """Create the one YOLO model if a feature that needs it is on (and it does not exist yet).

        Phone detection only joins the shared model when the phone monitor supports it
        (``attach_yolo``); a monitor without it (a test double) manages its own model.
        """
        settings = self._settings
        phone_shares = settings.phone.enabled and not self._phone_failed and hasattr(self._phone, "attach_yolo")
        objects_on = settings.objects.enabled and not self._objects_failed
        if self._yolo is not None or not (phone_shares or objects_on):
            return []
        try:
            self._yolo = YoloDetector(settings.phone)
        except PhoneModelError as exc:  # the YOLO model is missing or broken: the rest of the app still works
            warnings = []
            if settings.phone.enabled:
                self._disable_phone(exc)
                warnings.append(f"Phone detection is disabled: {exc}")
            if settings.objects.enabled:
                self._disable_objects(exc)
                warnings.append(f"Object recognition is disabled: {exc}")
            return warnings

        if hasattr(self._phone, "attach_yolo"):
            self._phone.attach_yolo(self._yolo)
        return self._recognition.attach_yolo(self._yolo)

    def _configure_yolo(self) -> None:
        """Tell the shared model what the two consumers need: the union of classes, the lowest
        confidence, and (when objects are on) a throttle at the faster consumer's interval."""
        if self._yolo is None:
            return
        settings = self._settings
        classes: set[str] = set()
        confidences: list[float] = []
        intervals: list[float] = []
        phone_on = settings.phone.enabled and not self._phone_failed
        objects_on = settings.objects.enabled and not self._objects_failed
        if phone_on:
            classes.add(PHONE_CLASS_NAME)
            confidences.append(settings.phone.confidence)
            intervals.append(settings.phone.inference_interval_seconds)
        if objects_on:
            classes |= self._recognition.selected_classes
            confidences.append(settings.objects.candidate_confidence)
            intervals.append(settings.objects.inference_interval_seconds)
        # Object recognition asks for a result on every frame, so the model must throttle itself; when
        # only the phone monitor uses it, that monitor already schedules its own calls.
        throttle = min(intervals) if objects_on else 0.0
        self._yolo.update_config(settings.phone)
        self._yolo.configure(classes, min(confidences) if confidences else settings.phone.confidence, throttle)

    def _run_recognition(self, frame_bgr: np.ndarray, now: float) -> RecognitionStatus:
        if self._objects_failed:
            return RecognitionStatus(error=self._objects_error)
        try:
            return self._recognition.process(frame_bgr, now)
        except Exception as exc:  # recognition problems must never take the focus monitoring down
            logger.exception("Hand / object recognition failed")
            self._disable_objects(exc)
            return RecognitionStatus(error=self._objects_error)

    def _disable_objects(self, error: Exception) -> None:
        self._objects_failed = True
        self._objects_error = str(error)
        logger.error("Object recognition disabled: %s", error)

    # ------------------------------------------------------------------ #
    def _run_phone_detection(self, frame_bgr: np.ndarray, now: float) -> PhoneStatus:
        if not self._settings.phone.enabled or self._phone_failed:
            return PhoneStatus()
        try:
            return self._phone.process(frame_bgr, now)
        except PhoneModelError as exc:
            self._disable_phone(exc)
            return PhoneStatus()
        except Exception as exc:  # inference errors must never take the whole app down
            logger.exception("Phone detection failed")
            self._disable_phone(exc)
            return PhoneStatus()

    def _disable_phone(self, error: Exception) -> None:
        self._phone_failed = True
        self._phone_error = str(error)
        logger.error("Phone detection disabled: %s", error)

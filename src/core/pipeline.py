"""The monitoring pipeline: camera -> focus engine -> session -> voice -> overlay.

One ``Camera`` feeds everything: face, hands, objects and phone all read the same frame,
so there is never a second webcam instance.

This is the single place that knows the order of operations and the start/stop
sequence.  Both front ends reuse it unchanged:

* ``main.py`` calls :meth:`MonitoringPipeline.step` in a loop and shows an OpenCV window.
* ``VisionWorker`` (used by the Streamlit dashboard) calls it from a background thread.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

import numpy as np

from src.alerts.announcer import AnnouncementRecord, ObjectAnnouncer, sentence_for, voice_test_sentence, welcome_sentence
from src.alerts.voice_alert import AlertRecord, VoiceAlertManager
from src.core.activity import ActivityRecord, ActivityRecorder
from src.core.focus_engine import FocusEngine, FocusSnapshot, alert_for_state
from src.core.session_manager import SessionManager, SessionStats
from src.utils.camera import Camera
from src.utils.config import Settings
from src.utils.drawing import draw_overlay
from src.utils.picture import PictureAdjustment, PictureEnhancer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FrameResult:
    """Everything produced by one :meth:`MonitoringPipeline.step`.

    Attributes:
        frame: BGR frame with the overlay already drawn (never modified afterwards).
        snapshot: Detector results and the overall focus state.
        stats: Session numbers at this moment.
        fps: Smoothed processing rate.
        last_alert: The most recent voice alert that was queued, if any.
        voice_available: Whether the speech engine is running.
        last_announcement: The most recent object announcement that was queued, if any.
        last_capture: The most recent detection snapshot saved to the gallery, if any.
        picture: What the automatic brightness / colour clean-up did to this frame (``None`` if unknown).
    """

    frame: np.ndarray
    snapshot: FocusSnapshot
    stats: SessionStats
    fps: float
    last_alert: AlertRecord | None
    voice_available: bool
    last_announcement: AnnouncementRecord | None = None
    last_capture: ActivityRecord | None = None
    picture: PictureAdjustment | None = None


class MonitoringPipeline:
    """Owns the camera, engine, session tracker and voice manager for one session.

    Args:
        settings: Application settings.
        camera: Optional pre-built camera (tests / alternative sources).
        engine: Optional pre-built focus engine.
        session: Optional pre-built session manager.
        voice: Optional pre-built voice alert manager.
        picture: Optional pre-built picture enhancer.
        clock: Monotonic time source.
        wall_clock: Local date and time (decides "Good morning" / "Good afternoon" / "Good evening" in the welcome).
    """

    def __init__(
        self,
        settings: Settings,
        *,
        camera: Camera | None = None,
        engine: FocusEngine | None = None,
        session: SessionManager | None = None,
        voice: VoiceAlertManager | None = None,
        announcer: ObjectAnnouncer | None = None,
        activity: ActivityRecorder | None = None,
        picture: PictureEnhancer | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        self._settings = settings
        self._clock = clock
        self._wall_clock = wall_clock
        self._welcome_pending = False
        self._camera = camera or Camera(settings.camera)
        self._engine = engine or FocusEngine(settings)
        self._session = session or SessionManager(settings.session)
        self._voice = voice or VoiceAlertManager(settings.alerts)
        self._announcer = announcer or ObjectAnnouncer(settings.assistant)
        self._activity = activity or ActivityRecorder(settings.activity)
        self._picture = picture or PictureEnhancer(settings.picture)
        self._voice_test_pending = False
        self._voice_hold = False
        self._running = False
        self._fps = 0.0
        self._last_step_end: float | None = None
        self._next_slot: float | None = None

    @property
    def running(self) -> bool:
        """True between a successful :meth:`start` and :meth:`stop`."""
        return self._running

    @property
    def settings(self) -> Settings:
        """The settings currently in effect."""
        return self._settings

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def start(self) -> list[str]:
        """Load models, start voice, open the camera and begin a session.

        Models load *before* the camera opens, so a model problem fails fast
        without ever switching the camera on.

        Returns:
            Non-fatal warnings (e.g. phone detection or voice unavailable).

        Raises:
            FaceModelError: the face model could not be loaded.
            CameraError: the webcam could not be opened.
        """
        warnings: list[str] = []
        try:
            warnings.extend(self._engine.load())
            if not self._voice.start():
                warnings.append(self._voice.last_error or "Voice alerts are unavailable.")
            self._camera.open()
        except Exception:
            self.stop()  # release whatever was already acquired
            raise

        self._engine.start_session()
        self._picture.update_config(self._settings.picture)
        self._picture.reset()
        self._voice.reset()
        self._announcer.reset()
        assistant = self._settings.assistant
        self._welcome_pending = assistant.voice_enabled and assistant.welcome_enabled
        self._activity.reset()
        self._session.start(self._clock())
        self._voice.set_enabled(self._settings.alerts.enabled)
        self._running = True
        self._fps = 0.0
        self._last_step_end = None
        self._next_slot = None
        logger.info("Pipeline started (camera via %s)", self._camera.backend_name)
        return warnings

    def stop(self) -> SessionStats:
        """Release the camera, voice engine and models; return the final session stats.

        Safe to call more than once and from any state.
        """
        stats = SessionStats()
        try:
            if self._session.active:
                stats = self._session.stop(self._clock())
        finally:
            try:
                self._voice.stop()
            finally:
                try:
                    self._engine.close()
                finally:
                    self._camera.release()
                    self._running = False
        return stats

    # ------------------------------------------------------------------ #
    # Runtime
    # ------------------------------------------------------------------ #
    def apply_settings(self, settings: Settings) -> None:
        """Apply new thresholds to the running pipeline."""
        self._settings = settings
        self._engine.apply_settings(settings)
        self._voice.update_config(settings.alerts)
        self._voice.set_enabled(settings.alerts.enabled)
        self._announcer.update_config(settings.assistant)
        self._activity.update_config(settings.activity)
        self._picture.update_config(settings.picture)

    def recalibrate(self) -> None:
        """Re-learn the "looking at the screen" head pose."""
        self._engine.recalibrate()

    def request_voice_test(self) -> None:
        """Say a short test sentence as soon as the speech thread is free (the dashboard's test button)."""
        self._voice_test_pending = True

    def set_voice_hold(self, hold: bool) -> None:
        """Keep every spoken alert and announcement back while ``hold`` is true (a conversation is going on).

        Nothing is lost: an alert or announcement that was held back is simply decided again once the hold ends,
        so the microphone never hears the app talk over the user and the app never talks over the answer.
        """
        self._voice_hold = hold

    def step(self) -> FrameResult:
        """Process one frame: read, analyse, track the session, speak if needed, annotate.

        Blocks briefly to hold the loop at ``camera.target_fps``.

        Raises:
            CameraError: if the camera stops delivering frames.
        """
        self._wait_for_slot()
        frame = self._picture.apply(self._camera.read())  # brightness / colour first, so everything below sees the same picture
        now = self._clock()

        snapshot = self._engine.process(frame, now)
        self._session.update(snapshot.state, now)
        if not self._voice_hold:
            self._voice.notify(alert_for_state(snapshot.state, snapshot.state_duration_s, self._settings.alerts))
            self._announce(snapshot, now)
        self._capture(frame, snapshot, now)  # before the overlay is drawn: the saved picture starts from the clean frame

        self._update_fps(now)
        annotated = draw_overlay(
            frame,
            snapshot,
            self._fps,
            self._settings.face.draw_landmarks,
            show_hands=self._settings.hands.draw_landmarks,
        )
        return FrameResult(
            frame=annotated,
            snapshot=snapshot,
            stats=self._session.stats(now),
            fps=self._fps,
            last_alert=self._voice.last_alert,
            voice_available=self._voice.available,
            last_announcement=self._announcer.last_record,
            last_capture=self._activity.last_record,
            picture=self._picture.adjustment,
        )

    # ------------------------------------------------------------------ #
    def _announce(self, snapshot: FocusSnapshot, now: float) -> None:
        """Speak about the recognised object, if the announcer says it is time.

        The cooldown only starts once the speech thread accepted the sentence, so an
        announcement is never lost just because the engine was busy with another one.
        """
        if self._voice_test_pending:
            # Works even when the assistant is switched off: it tests the speakers, not the rules.
            if self._voice.say(voice_test_sentence(self._settings.assistant.user_name)) or not self._voice.available:
                self._voice_test_pending = False
            return
        if self._welcome_pending and self._welcome():
            return  # the welcome goes first; objects are announced once it has been said
        announcement = self._announcer.propose(snapshot.recognition, now)
        if announcement is not None and self._voice.say(announcement.text):
            self._announcer.commit(announcement, now)

    def _welcome(self) -> bool:
        """Say the start-of-session welcome.  Returns True while the caller should wait (the speech engine is busy).

        It is dropped, not retried, when the voice assistant or the welcome was switched off meanwhile or there is
        no speech engine, and it is said at most once per session.
        """
        assistant = self._settings.assistant
        if not (assistant.voice_enabled and assistant.welcome_enabled) or not self._voice.available:
            self._welcome_pending = False
            return False
        hands, objects = self._settings.hands, self._settings.objects
        text = welcome_sentence(assistant.user_name, self._wall_clock().hour, names_objects=hands.enabled and objects.enabled)
        if not self._voice.say(text):
            return True
        self._welcome_pending = False
        self._announcer.mark_greeted()  # the first object sentence must not say "Hello <name>" a second time
        return False

    def _capture(self, frame: np.ndarray, snapshot: FocusSnapshot, now: float) -> None:
        """Save a gallery snapshot when a new object appears in the hand (a no-op when capture is off)."""
        primary = snapshot.recognition.primary
        sentence = sentence_for(primary, self._settings.assistant.user_name) if primary is not None else ""
        self._activity.consider(frame, snapshot.recognition, now, sentence)

    # ------------------------------------------------------------------ #
    def _wait_for_slot(self) -> None:
        """Sleep so frames are processed no faster than ``target_fps`` (saves CPU)."""
        interval = 1.0 / self._settings.camera.target_fps
        now = self._clock()
        if self._next_slot is not None and now < self._next_slot:
            time.sleep(self._next_slot - now)
            now = self._next_slot
        # Never try to "catch up" after a slow frame; just schedule the next slot.
        self._next_slot = now + interval

    def _update_fps(self, now: float) -> None:
        if self._last_step_end is not None and now > self._last_step_end:
            instantaneous = 1.0 / (now - self._last_step_end)
            self._fps = instantaneous if self._fps == 0.0 else 0.9 * self._fps + 0.1 * instantaneous
        self._last_step_end = now

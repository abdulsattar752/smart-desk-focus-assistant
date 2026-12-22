"""Offline voice alerts (pyttsx3) that never block the vision loop.

Design
------
``pyttsx3.Engine.runAndWait()`` blocks until the sentence has been spoken
(1-3 seconds).  Calling it from the frame loop would freeze the video, so:

* :class:`VoiceAlertManager.notify` is **non-blocking**: it applies the cooldown
  rules and puts the message into a one-slot queue.
* **One** worker thread owns the speech engine and speaks queued messages.
  Windows SAPI uses COM, which is per-thread, so the engine is created *inside*
  that thread and only ever used there.
* :class:`AlertCooldown` (pure logic, injectable clock) stops the same message
  from being repeated every frame.
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Protocol

from src.utils.config import AlertConfig

logger = logging.getLogger(__name__)


class AlertType(str, Enum):
    """The kinds of spoken alert."""

    FOCUS_REMINDER = "focus_reminder"
    LOOKING_AWAY = "looking_away"
    PHONE = "phone"
    EYES_CLOSED = "eyes_closed"


ALERT_MESSAGES: dict[AlertType, str] = {
    AlertType.FOCUS_REMINDER: "Please focus on your work.",
    AlertType.LOOKING_AWAY: "You are looking away.",
    AlertType.PHONE: "Please put your phone away.",
    AlertType.EYES_CLOSED: "Please keep your eyes open.",
}


# --------------------------------------------------------------------------- #
# Cooldown (pure logic)
# --------------------------------------------------------------------------- #
class AlertCooldown:
    """Decides whether an alert may fire *now*.

    Two rules, both configurable:

    * **Per-alert cooldown** -- the same alert type cannot repeat within
      ``cooldown_seconds``.
    * **Global minimum gap** -- no alert of any type within ``min_gap_seconds`` of
      the previous one, so different alerts never talk over each other.

    The current time is passed in, which keeps the class deterministic for tests.
    """

    def __init__(self, cooldown_seconds: float, min_gap_seconds: float) -> None:
        self._cooldown = cooldown_seconds
        self._min_gap = min_gap_seconds
        self._last_by_type: dict[AlertType, float] = {}
        self._last_any: float | None = None
        self._lock = threading.Lock()

    def update(self, cooldown_seconds: float, min_gap_seconds: float) -> None:
        """Change the durations without forgetting when alerts last fired."""
        with self._lock:
            self._cooldown = cooldown_seconds
            self._min_gap = min_gap_seconds

    def reset(self) -> None:
        """Forget all history (e.g. when a new session starts)."""
        with self._lock:
            self._last_by_type.clear()
            self._last_any = None

    def can_fire(self, alert: AlertType, now: float) -> bool:
        """Check the rules without recording anything."""
        with self._lock:
            return self._allowed(alert, now)

    def try_acquire(self, alert: AlertType, now: float) -> bool:
        """Check the rules and, if allowed, record that ``alert`` fired at ``now``."""
        with self._lock:
            if not self._allowed(alert, now):
                return False
            self._last_by_type[alert] = now
            self._last_any = now
            return True

    def _allowed(self, alert: AlertType, now: float) -> bool:
        if self._last_any is not None and now - self._last_any < self._min_gap:
            return False
        last = self._last_by_type.get(alert)
        return last is None or now - last >= self._cooldown


# --------------------------------------------------------------------------- #
# Speech back-ends
# --------------------------------------------------------------------------- #
class Speaker(Protocol):
    """Anything that can speak a sentence out loud (real engine or test double)."""

    def speak(self, text: str, rate: int, volume: float) -> None: ...

    def close(self) -> None: ...


class Pyttsx3Speaker:
    """Offline text-to-speech through pyttsx3 (SAPI5 on Windows, NSSpeech on macOS, eSpeak on Linux).

    Must be created and used from a single thread.

    Raises:
        RuntimeError: if the speech engine cannot be initialised.
    """

    def __init__(self) -> None:
        self._com_initialised = False
        if sys.platform.startswith("win"):
            try:
                import comtypes

                comtypes.CoInitialize()  # COM is per-thread; harmless if already initialised
                self._com_initialised = True
            except Exception as exc:  # pragma: no cover - depends on the local install
                logger.debug("COM initialisation skipped: %s", exc)
        try:
            import pyttsx3

            self._engine = pyttsx3.init()
        except Exception as exc:
            raise RuntimeError(f"Could not start the pyttsx3 speech engine: {exc}") from exc

    def speak(self, text: str, rate: int, volume: float) -> None:
        """Speak ``text`` and block until it has been said."""
        self._engine.setProperty("rate", rate)
        self._engine.setProperty("volume", volume)
        self._engine.say(text)
        self._engine.runAndWait()

    def close(self) -> None:
        """Stop the engine and release COM."""
        try:
            self._engine.stop()
        except Exception:  # pragma: no cover - best effort during shutdown
            pass
        if self._com_initialised:
            try:
                import comtypes

                comtypes.CoUninitialize()
            except Exception:  # pragma: no cover
                pass


# --------------------------------------------------------------------------- #
# Manager
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AlertRecord:
    """The most recent alert that was spoken (for the dashboard)."""

    alert: AlertType
    message: str
    at: float  # clock time when it was queued


_STOP = object()


class VoiceAlertManager:
    """Speaks alerts on a background thread, with cooldowns.

    Args:
        config: Enable flag, cooldowns, speech rate and volume.
        speaker_factory: Creates the :class:`Speaker`.  It is called *inside* the
            worker thread.  Defaults to :class:`Pyttsx3Speaker`; tests inject a fake.
        clock: Monotonic time source (injectable for tests).
    """

    def __init__(
        self,
        config: AlertConfig,
        speaker_factory: Callable[[], Speaker] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._speaker_factory = speaker_factory or Pyttsx3Speaker
        self._clock = clock
        self._cooldown = AlertCooldown(config.cooldown_seconds, config.min_gap_seconds)
        self._queue: queue.Queue[object] = queue.Queue(maxsize=1)
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._speaking = threading.Event()
        self._available = False
        self._enabled = config.enabled
        self._last_record: AlertRecord | None = None
        self.last_error: str | None = None

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def start(self, wait_seconds: float = 5.0) -> bool:
        """Start the worker thread and wait for the speech engine to initialise.

        Returns:
            ``True`` if voice is available.  On failure the app keeps running
            silently and :attr:`last_error` explains why.
        """
        if self._thread is None or not self._thread.is_alive():
            self._ready.clear()
            self._thread = threading.Thread(target=self._run, name="voice-alerts", daemon=True)
            self._thread.start()
        self._ready.wait(timeout=wait_seconds)
        return self._available

    def stop(self, timeout: float = 3.0) -> None:
        """Stop the worker thread (safe to call repeatedly)."""
        thread = self._thread
        if thread is None:
            return
        try:
            self._queue.put_nowait(_STOP)
        except queue.Full:
            try:
                self._queue.get_nowait()  # drop the pending sentence, we are shutting down
                self._queue.put_nowait(_STOP)
            except (queue.Empty, queue.Full):
                pass
        thread.join(timeout=timeout)
        self._thread = None
        self._available = False

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    @property
    def available(self) -> bool:
        """True while the speech engine is running."""
        return self._available

    @property
    def enabled(self) -> bool:
        """True if alerts are switched on."""
        return self._enabled

    @property
    def last_alert(self) -> AlertRecord | None:
        """The most recent alert that was queued, or ``None``."""
        return self._last_record

    def set_enabled(self, enabled: bool) -> None:
        """Switch voice alerts on or off (the dashboard toggle)."""
        self._enabled = enabled

    def update_config(self, config: AlertConfig) -> None:
        """Apply new cooldowns / speech settings at runtime."""
        self._config = config
        self._cooldown.update(config.cooldown_seconds, config.min_gap_seconds)

    def reset(self) -> None:
        """Forget cooldown history (new session)."""
        self._cooldown.reset()
        self._last_record = None

    def notify(self, alert: AlertType | None) -> bool:
        """Request an alert.  Never blocks.

        Returns:
            ``True`` if the alert was queued; ``False`` if it was suppressed
            (``None``, disabled, voice unavailable, still speaking, or in cooldown).
        """
        if alert is None or not self._enabled or not self._available:
            return False
        if self._speaking.is_set() or self._queue.full():
            return False  # do not talk over ourselves
        now = self._clock()
        if not self._cooldown.try_acquire(alert, now):
            return False

        message = ALERT_MESSAGES[alert]
        try:
            self._queue.put_nowait(message)
        except queue.Full:  # lost a race with the worker; nothing to do
            return False
        self._last_record = AlertRecord(alert=alert, message=message, at=now)
        logger.info("Voice alert queued: %s", message)
        return True

    def say(self, text: str) -> bool:
        """Speak a free-form sentence (the voice assistant).  Never blocks.

        It shares the speech thread with :meth:`notify`, so the two can never talk over each
        other.  Unlike :meth:`notify` it applies **no** cooldown and ignores the focus-alert
        on/off switch: the caller (``ObjectAnnouncer``) owns those rules.

        Returns:
            ``True`` if the sentence was queued; ``False`` if voice is unavailable or the
            engine is busy speaking (the caller may simply try again on the next frame).
        """
        if not text or not self._available:
            return False
        if self._speaking.is_set() or self._queue.full():
            return False
        try:
            self._queue.put_nowait(text)
        except queue.Full:  # lost a race with the worker; nothing to do
            return False
        logger.info("Voice announcement queued: %s", text)
        return True

    def wait_until_done(self, timeout: float = 15.0) -> bool:
        """Block until everything queued has been spoken (or ``timeout`` seconds passed).

        Only for short-lived managers such as the "Test voice" button; the live video loop
        never waits for speech.

        Returns:
            ``True`` if the queue is empty and nothing is being spoken any more.
        """
        deadline = time.monotonic() + timeout
        quiet_checks = 0
        while time.monotonic() < deadline:
            if self._queue.empty() and not self._speaking.is_set():
                quiet_checks += 1  # three quiet checks in a row: not just the gap between "dequeued" and "speaking"
                if quiet_checks >= 3:
                    return True
            else:
                quiet_checks = 0
            time.sleep(0.05)
        return False

    # ------------------------------------------------------------------ #
    # Worker thread
    # ------------------------------------------------------------------ #
    def _run(self) -> None:
        try:
            speaker = self._speaker_factory()
        except Exception as exc:
            self.last_error = f"Voice alerts unavailable: {exc}"
            logger.error(self.last_error)
            self._available = False
            self._ready.set()
            return

        self._available = True
        self.last_error = None
        self._ready.set()
        try:
            while True:
                item = self._queue.get()
                if item is _STOP:
                    break
                self._speaking.set()
                try:
                    cfg = self._config
                    speaker.speak(str(item), cfg.speech_rate, cfg.volume)
                except Exception as exc:  # a failed sentence must not kill the thread
                    self.last_error = f"Speech failed: {exc}"
                    logger.exception("Speech failed")
                finally:
                    self._speaking.clear()
        finally:
            try:
                speaker.close()
            finally:
                self._available = False


def speak_test(
    config: AlertConfig,
    text: str,
    speaker_factory: Callable[[], Speaker] | None = None,
    timeout: float = 15.0,
) -> tuple[bool, str]:
    """Say ``text`` once with the configured speed and volume (the "Test voice" button when idle).

    A private, short-lived speech thread is used, so this never touches the live monitoring.

    Returns:
        ``(ok, message)``: ``message`` explains a failure, or confirms the sentence was spoken.
    """
    manager = VoiceAlertManager(config, speaker_factory)
    try:
        if not manager.start():
            return False, manager.last_error or "The speech engine could not be started."
        if not manager.say(text):
            return False, "The speech engine is busy."
        manager.wait_until_done(timeout)
        return True, manager.last_error or "Voice test finished."
    finally:
        manager.stop()

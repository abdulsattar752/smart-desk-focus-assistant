"""Background vision worker for the Streamlit dashboard.

Why a thread?
    Streamlit re-runs the whole script whenever a widget changes.  If the camera
    loop lived *inside* the script, every slider move would interrupt it and the
    webcam would have to be reopened.  Instead one worker thread owns the camera
    and runs the pipeline at its own pace; the UI only *reads* the latest result.

Thread safety
    * The worker is the only writer of :class:`WorkerState`; the UI is the only reader.
      Both go through ``_lock`` and the state object is immutable.
    * Settings and commands travel UI -> worker through lock-protected
      "mailboxes" that the worker drains at the top of each loop iteration.
    * No Streamlit calls ever happen in this thread.

Safety net
    If the UI stops polling (browser tab closed, server killed) the worker stops
    itself after ``heartbeat_timeout_s`` and releases the camera.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, replace
from typing import Callable

from src.core.pipeline import FrameResult, MonitoringPipeline
from src.core.session_manager import SessionStats
from src.detection.face_tracking import FaceModelError
from src.utils.camera import CameraError
from src.utils.config import Settings

logger = logging.getLogger(__name__)

STATUS_IDLE = "idle"
STATUS_STARTING = "starting"
STATUS_RUNNING = "running"
STATUS_ERROR = "error"


@dataclass(frozen=True)
class WorkerState:
    """Immutable snapshot of the worker, safe to read from the UI thread.

    Attributes:
        status: ``idle``, ``starting``, ``running`` or ``error``.
        result: Latest frame result (``None`` until the first frame).
        frame_id: Incremented for every published frame (lets the UI skip duplicates).
        warnings: Non-fatal start-up warnings.
        error: Message if the last run ended with an error.
        final_stats: Stats of the last finished session.
    """

    status: str = STATUS_IDLE
    result: FrameResult | None = None
    frame_id: int = 0
    warnings: tuple[str, ...] = ()
    error: str | None = None
    final_stats: SessionStats | None = None


class VisionWorker:
    """Runs a :class:`MonitoringPipeline` on a background thread.

    Args:
        settings: Initial settings.
        heartbeat_timeout_s: Stop automatically if :meth:`read` is not called for this long.
        pipeline_factory: Builds the pipeline *inside the worker thread* (tests inject a fake).
    """

    def __init__(
        self,
        settings: Settings,
        heartbeat_timeout_s: float = 60.0,
        pipeline_factory: Callable[[Settings], MonitoringPipeline] = MonitoringPipeline,
    ) -> None:
        self._settings = settings
        self._heartbeat_timeout_s = heartbeat_timeout_s
        self._pipeline_factory = pipeline_factory

        self._lock = threading.Lock()
        self._state = WorkerState()
        self._pending_settings: Settings | None = None
        self._recalibrate_requested = False
        self._voice_test_requested = False
        self._voice_hold = False
        self._applied_voice_hold = False  # what the pipeline was last told (worker thread only)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_heartbeat = time.monotonic()

    # ------------------------------------------------------------------ #
    # UI-side API
    # ------------------------------------------------------------------ #
    @property
    def is_active(self) -> bool:
        """True while the worker thread is alive (starting or running)."""
        return self._thread is not None and self._thread.is_alive()

    def start(self, settings: Settings | None = None) -> bool:
        """Start a session.  Returns ``False`` if one is already running."""
        with self._lock:
            if self.is_active:
                return False
            if settings is not None:
                self._settings = settings
            self._state = WorkerState(status=STATUS_STARTING)
            self._pending_settings = None
            self._recalibrate_requested = False
            self._voice_test_requested = False
            self._stop_event.clear()
            self._last_heartbeat = time.monotonic()
            self._thread = threading.Thread(target=self._run, name="vision-worker", daemon=True)
            self._thread.start()
        return True

    def stop(self, timeout: float = 10.0) -> None:
        """Ask the worker to stop and wait until the camera has been released."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
            if thread.is_alive():
                logger.warning("Vision worker did not stop within %.0fs", timeout)

    def read(self) -> WorkerState:
        """Return the latest state and record that the UI is still watching."""
        with self._lock:
            self._last_heartbeat = time.monotonic()
            return self._state

    def update_settings(self, settings: Settings) -> None:
        """Queue new settings; the worker applies them before its next frame."""
        with self._lock:
            self._settings = settings
            self._pending_settings = settings

    def request_recalibration(self) -> None:
        """Ask the worker to re-learn the "looking at the screen" pose."""
        with self._lock:
            self._recalibrate_requested = True

    def request_voice_test(self) -> None:
        """Ask the running session to say a short test sentence (picked up before the next frame)."""
        with self._lock:
            self._voice_test_requested = True

    def set_voice_hold(self, hold: bool) -> None:
        """Keep the camera pipeline's own spoken alerts quiet while ``hold`` is true (a voice conversation is running)."""
        with self._lock:
            self._voice_hold = bool(hold)

    # ------------------------------------------------------------------ #
    # Worker thread
    # ------------------------------------------------------------------ #
    def _publish(self, **changes: object) -> None:
        with self._lock:
            self._state = replace(self._state, **changes)

    def _run(self) -> None:
        pipeline: MonitoringPipeline | None = None
        error: str | None = None
        try:
            pipeline = self._pipeline_factory(self._settings)
            self._applied_voice_hold = False
            warnings = pipeline.start()
            self._publish(status=STATUS_RUNNING, warnings=tuple(warnings))

            while not self._stop_event.is_set():
                if self._ui_is_gone():
                    logger.warning("Dashboard stopped polling; ending the session and releasing the camera.")
                    break
                self._apply_mailboxes(pipeline)
                result = pipeline.step()
                with self._lock:
                    self._state = replace(self._state, result=result, frame_id=self._state.frame_id + 1)
        except (CameraError, FaceModelError) as exc:
            error = str(exc)
            logger.error("Vision worker stopped: %s", exc)
        except Exception as exc:  # last line of defence: report it in the UI instead of dying silently
            error = f"Unexpected error: {exc}"
            logger.exception("Vision worker crashed")
        finally:
            final = None
            if pipeline is not None:
                try:
                    final = pipeline.stop()
                except Exception:
                    logger.exception("Error while stopping the pipeline")
            self._publish(
                status=STATUS_ERROR if error else STATUS_IDLE,
                error=error,
                final_stats=final,
                result=None if error is None else self._state.result,
            )

    def _ui_is_gone(self) -> bool:
        with self._lock:
            return time.monotonic() - self._last_heartbeat > self._heartbeat_timeout_s

    def _apply_mailboxes(self, pipeline: MonitoringPipeline) -> None:
        with self._lock:
            settings, self._pending_settings = self._pending_settings, None
            recalibrate, self._recalibrate_requested = self._recalibrate_requested, False
            voice_test, self._voice_test_requested = self._voice_test_requested, False
            hold = self._voice_hold
        if hold != self._applied_voice_hold:
            pipeline.set_voice_hold(hold)
            self._applied_voice_hold = hold
        if settings is not None:
            pipeline.apply_settings(settings)
        if recalibrate:
            pipeline.recalibrate()
        if voice_test:
            pipeline.request_voice_test()

"""Test doubles for the dashboard tests: a recording worker and builders for frame results.

These only stand in for the *camera-owning thread* so the Streamlit page can be rendered in
a test without a webcam.  The rendering code under test receives the same dataclasses
(``WorkerState``, ``FrameResult``, ``FocusSnapshot`` ...) that the real worker produces.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.alerts.announcer import AnnouncementRecord
from src.alerts.voice_alert import AlertRecord, AlertType
from src.chat.llm import LlmStatus
from src.chat.service import ChatState
from src.core.focus_engine import FocusSnapshot, FocusState
from src.core.pipeline import FrameResult
from src.core.recognition import RecognitionStatus
from src.core.session_manager import SessionEvent, SessionStats
from src.core.worker import STATUS_IDLE, WorkerState
from src.detection.attention import AttentionState, AttentionStatus
from src.detection.eye_tracking import EyeStatus
from src.detection.phone_detection import PhoneBox, PhoneStatus
from src.utils.config import Settings, load_settings


def make_snapshot(
    state: FocusState = FocusState.FOCUSED,
    *,
    face_present: bool = True,
    eyes: EyeStatus | None = None,
    attention: AttentionStatus | None = None,
    phone: PhoneStatus | None = None,
    phone_error: str | None = None,
    recognition: RecognitionStatus | None = None,
) -> FocusSnapshot:
    """A snapshot whose detector fields are consistent with ``state`` unless overridden."""
    if eyes is None:
        drowsy = state is FocusState.DROWSY
        eyes = EyeStatus(
            ear=0.12 if drowsy else 0.29,
            eyes_closed=drowsy,
            closed_duration_s=2.0 if drowsy else 0.0,
            prolonged_closure=drowsy,
        )
    if attention is None:
        away = state is FocusState.DISTRACTED
        attention = AttentionStatus(
            state=AttentionState.LOOKING_AWAY if away else AttentionState.FOCUSED,
            yaw=40.0 if away else -2.0,
            pitch=1.0,
            facing_screen=not away,
            away_duration_s=3.0 if away else 0.0,
        )
    if phone is None:
        confirmed = state is FocusState.PHONE_DETECTED
        phone = PhoneStatus(
            confirmed=confirmed,
            boxes=(PhoneBox(1, 2, 30, 60, 0.8),) if confirmed else (),
            confidence=0.8 if confirmed else 0.0,
        )
    return FocusSnapshot(
        timestamp=10.0,
        state=state,
        state_duration_s=3.0,
        face_present=face_present,
        eyes=eyes,
        attention=attention,
        phone=phone,
        phone_error=phone_error,
        processing_ms=20.0,
        recognition=recognition or RecognitionStatus(),
    )


def make_stats(*, active: bool = True) -> SessionStats:
    return SessionStats(
        active=active,
        duration_s=125.0,
        focused_s=90.0,
        tracked_s=120.0,
        focus_percent=75.0,
        distraction_events=2,
        events_by_state={"DISTRACTED": 1, "PHONE DETECTED": 1},
        time_by_state={"FOCUSED": 90.0, "DISTRACTED": 20.0, "PHONE DETECTED": 10.0},
        recent_events=(
            SessionEvent(30.0, "distraction", "DISTRACTED"),
            SessionEvent(50.0, "recovered", "FOCUSED", "after 20s"),
            SessionEvent(100.0, "distraction", "PHONE DETECTED"),
        ),
    )


def make_result(
    snapshot: FocusSnapshot | None = None,
    *,
    last_alert: AlertRecord | None = None,
    last_announcement: AnnouncementRecord | None = None,
    voice_available: bool = True,
) -> FrameResult:
    snapshot = snapshot or make_snapshot()
    return FrameResult(
        frame=np.full((48, 64, 3), 90, dtype=np.uint8),
        snapshot=snapshot,
        stats=make_stats(),
        fps=14.0,
        last_alert=last_alert,
        voice_available=voice_available,
        last_announcement=last_announcement,
    )


def make_alert() -> AlertRecord:
    return AlertRecord(AlertType.PHONE, "Please put your phone away.", 0.0)


class FakeWorker:
    """Records what the dashboard asks of the worker and serves a scripted :class:`WorkerState`."""

    def __init__(self) -> None:
        self.active = False
        self.state = WorkerState(status=STATUS_IDLE)
        self.started_with: list[Settings] = []
        self.updated_with: list[Settings] = []
        self.stops = 0
        self.recalibrations = 0
        self.voice_tests = 0
        self.holds: list[bool] = []
        self.reads = 0

    @property
    def is_active(self) -> bool:
        return self.active

    def start(self, settings: Settings | None = None) -> bool:
        self.started_with.append(settings)  # type: ignore[arg-type]
        self.active = True
        return True

    def stop(self, timeout: float = 10.0) -> None:
        self.stops += 1
        self.active = False

    def read(self) -> WorkerState:
        self.reads += 1
        return self.state

    def update_settings(self, settings: Settings) -> None:
        self.updated_with.append(settings)

    def request_recalibration(self) -> None:
        self.recalibrations += 1

    def set_voice_hold(self, hold: bool) -> None:
        self.holds.append(hold)

    def request_voice_test(self) -> None:
        self.voice_tests += 1


class FakeChat:
    """Stands in for ChatService: serves a scripted :class:`ChatState` and records what the page asks of it."""

    def __init__(self) -> None:
        self.chat_state = ChatState()
        self.llm = LlmStatus("ready", "Ollama is running with llama3.2.")
        self.voice_asks = 0
        self.typed: list[str] = []
        self.cancels = 0
        self.clears = 0
        self.configs: list[object] = []
        self.voices: list[object] = []
        self.user_name = ""

    def state(self) -> ChatState:
        return self.chat_state

    def ask_by_voice(self) -> bool:
        self.voice_asks += 1
        return True

    def ask_text(self, text: str) -> bool:
        self.typed.append(text)
        return bool(text.strip())

    def cancel(self) -> None:
        self.cancels += 1

    def clear(self) -> None:
        self.clears += 1
        self.chat_state = replace(self.chat_state, turns=())

    def update_config(self, config: object) -> None:
        self.configs.append(config)

    def update_voice(self, alerts: object) -> None:
        self.voices.append(alerts)

    def llm_status(self) -> LlmStatus:
        return self.llm


WORKER = FakeWorker()  # the dashboard script imports this module, so the test and the page share it
CHAT = FakeChat()

# The dashboard reads its base settings and its once-per-server flags through these two holders
# (the test script swaps ``get_base_settings`` / ``get_runtime_flags`` for lambdas that return them).
FLAGS: dict[str, bool] = {"auto_started": False}
BASE: dict[str, Settings] = {}


def base_settings(**environ: str) -> Settings:
    """Settings from defaults only (no ``.env`` file, no real environment)."""
    return load_settings(env_file=None, environ=environ)


def reset_dashboard_state(auto_start: bool = False) -> None:
    """Fresh worker, flags and base settings.  Most tests want the idle page, so auto-start is off."""
    WORKER.__init__()
    CHAT.__init__()
    FLAGS["auto_started"] = False
    BASE["settings"] = base_settings(CAMERA_AUTO_START="true" if auto_start else "false")

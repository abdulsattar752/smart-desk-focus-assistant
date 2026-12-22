"""The facts a reply may use, copied out of the live worker state so another thread can hold them safely."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime

from src.alerts.announcer import sentence_for
from src.core.worker import STATUS_RUNNING, WorkerState


@dataclass(frozen=True)
class ChatContext:
    """What the assistant knows at the moment a question is asked.

    Attributes:
        now: The local date and time.
        user_name: Who it talks to (empty = no name).
        camera_on: True while monitoring is running and a frame has been analysed.
        state: The focus state's name (``"FOCUSED"``, ``"DISTRACTED"``, ``"DROWSY"``, ``"PHONE DETECTED"``,
            ``"NO FACE"``), or ``None`` when the camera is off.
        state_seconds: How long that state has lasted.
        face_present: A face is in view.
        holding: A true sentence about the main object ("You are holding a book."), or ``""``.
        other_objects: Names of other confirmed objects in view.
        session_active / session_seconds / focused_seconds / focus_percent: The running session's numbers.
        distraction_events / events_by_state: How often focus was lost, and what ended it.
    """

    now: datetime
    user_name: str = ""
    camera_on: bool = False
    state: str | None = None
    state_seconds: float = 0.0
    face_present: bool = False
    holding: str = ""
    other_objects: tuple[str, ...] = ()
    session_active: bool = False
    session_seconds: float = 0.0
    focused_seconds: float = 0.0
    focus_percent: float = 0.0
    distraction_events: int = 0
    events_by_state: Mapping[str, int] = field(default_factory=dict)


def context_from_state(state: WorkerState | None, user_name: str, now: datetime) -> ChatContext:
    """Build a :class:`ChatContext` from the worker's latest state (``None`` or an idle worker = camera off)."""
    if state is None or state.status != STATUS_RUNNING or state.result is None:
        return ChatContext(now=now, user_name=user_name)
    result = state.result
    snapshot, stats = result.snapshot, result.stats
    recognition = snapshot.recognition
    primary = recognition.primary
    others = tuple(
        obj.spoken_name for obj in recognition.objects if obj is not primary and not obj.is_unknown
    )
    return ChatContext(
        now=now,
        user_name=user_name,
        camera_on=True,
        state=snapshot.state.value,
        state_seconds=snapshot.state_duration_s,
        face_present=snapshot.face_present,
        holding=sentence_for(primary) if primary is not None else "",
        other_objects=others,
        session_active=stats.active,
        session_seconds=stats.duration_s,
        focused_seconds=stats.focused_s,
        focus_percent=stats.focus_percent,
        distraction_events=stats.distraction_events,
        events_by_state=dict(stats.events_by_state),
    )

"""Focus-session bookkeeping: duration, focus percentage and distraction events.

Only numbers and short text labels are recorded -- never frames, images or video.
When a session ends a one-line JSON summary is appended to ``logs/sessions.jsonl``.
"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Callable

from src.core.focus_engine import FocusState
from src.utils.config import SessionConfig, resolve_path

logger = logging.getLogger(__name__)

# If two updates are further apart than this (e.g. the machine slept or the loop
# stalled) the gap is not credited to any state, so it cannot distort the statistics.
MAX_CREDITED_GAP_S = 1.0


@dataclass(frozen=True)
class SessionEvent:
    """One entry of the recent-events list."""

    offset_s: float  # seconds since the session started
    kind: str  # "distraction" or "recovered"
    state: str  # the FocusState label involved
    detail: str = ""


@dataclass(frozen=True)
class SessionStats:
    """A read-only view of the session, safe to hand to another thread.

    Attributes:
        active: True while a session is running.
        duration_s: Wall-clock seconds since the session started.
        focused_s: Seconds spent in the FOCUSED state.
        tracked_s: Seconds credited to any state (focus % denominator).
        focus_percent: ``focused_s / tracked_s * 100`` (0 when nothing is tracked yet).
        distraction_events: Number of times focus was lost (FOCUSED -> anything else).
        events_by_state: Distraction events grouped by the state that ended the focus.
        time_by_state: Seconds spent in each state.
        recent_events: Newest-last list of the latest events.
    """

    active: bool = False
    duration_s: float = 0.0
    focused_s: float = 0.0
    tracked_s: float = 0.0
    focus_percent: float = 0.0
    distraction_events: int = 0
    events_by_state: dict[str, int] = field(default_factory=dict)
    time_by_state: dict[str, float] = field(default_factory=dict)
    recent_events: tuple[SessionEvent, ...] = ()


class SessionManager:
    """Tracks one focus session at a time.

    Counting rules (documented so the numbers are explainable):

    * **Time** before the user is first seen *focused* is not counted -- camera
      start-up and the initial face search should not lower the score.
    * Each interval between two updates is credited to the state that was active
      during it (capped by :data:`MAX_CREDITED_GAP_S`).
    * A **distraction event** is one continuous episode: it starts when the state
      leaves FOCUSED, and further changes between non-focused states (e.g.
      DISTRACTED then PHONE DETECTED) belong to the same episode.

    Args:
        config: Logging options.
        clock: Monotonic time source (injectable for tests).
        wall_clock: Calendar time source used only for the log timestamps.
    """

    def __init__(
        self,
        config: SessionConfig,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._config = config
        self._clock = clock
        self._wall_clock = wall_clock
        self._reset_state()

    def _reset_state(self) -> None:
        self._active = False
        self._started_at: float | None = None
        self._started_wall: float | None = None
        self._last_update: float | None = None
        self._current: FocusState | None = None
        self._armed = False  # becomes True the first time we see FOCUSED
        self._time_by_state: dict[str, float] = {s.value: 0.0 for s in FocusState}
        self._events_by_state: dict[str, int] = {}
        self._events = 0
        self._recent: deque[SessionEvent] = deque(maxlen=self._config.max_recent_events)
        self._distraction_started: float | None = None

    # ------------------------------------------------------------------ #
    @property
    def active(self) -> bool:
        """True while a session is running."""
        return self._active

    def start(self, now: float | None = None) -> None:
        """Begin a new session (discarding any previous one)."""
        self._reset_state()
        self._active = True
        self._started_at = self._clock() if now is None else now
        self._started_wall = self._wall_clock()
        logger.info("Session started")

    def update(self, state: FocusState, now: float | None = None) -> None:
        """Record the state observed at time ``now``."""
        if not self._active:
            return
        now = self._clock() if now is None else now

        if self._last_update is not None and self._current is not None and self._armed:
            gap = now - self._last_update
            if 0 < gap <= MAX_CREDITED_GAP_S:
                self._time_by_state[self._current.value] += gap

        if not self._armed:
            if state is FocusState.FOCUSED:
                self._armed = True
            self._current, self._last_update = state, now
            return

        if state is not self._current:
            self._on_transition(self._current, state, now)
        self._current, self._last_update = state, now

    def _on_transition(self, previous: FocusState | None, new: FocusState, now: float) -> None:
        offset = now - (self._started_at or now)
        if previous is FocusState.FOCUSED and new is not FocusState.FOCUSED:
            self._events += 1
            self._events_by_state[new.value] = self._events_by_state.get(new.value, 0) + 1
            self._distraction_started = now
            self._recent.append(SessionEvent(offset, "distraction", new.value))
            logger.info("Distraction #%d: %s", self._events, new.value)
        elif new is FocusState.FOCUSED and previous is not FocusState.FOCUSED:
            lasted = now - self._distraction_started if self._distraction_started is not None else 0.0
            self._recent.append(SessionEvent(offset, "recovered", new.value, f"after {lasted:.0f}s"))
            self._distraction_started = None

    def stats(self, now: float | None = None) -> SessionStats:
        """Snapshot of the current numbers (works before, during and after a session)."""
        if self._started_at is None:
            return SessionStats()
        now = self._clock() if now is None else now
        focused = self._time_by_state[FocusState.FOCUSED.value]
        tracked = sum(self._time_by_state.values())
        return SessionStats(
            active=self._active,
            duration_s=max(0.0, now - self._started_at),
            focused_s=focused,
            tracked_s=tracked,
            focus_percent=(100.0 * focused / tracked) if tracked > 0 else 0.0,
            distraction_events=self._events,
            events_by_state=dict(self._events_by_state),
            time_by_state=dict(self._time_by_state),
            recent_events=tuple(self._recent),
        )

    def stop(self, now: float | None = None) -> SessionStats:
        """End the session, write the summary log line and return the final stats."""
        if not self._active:
            return self.stats(now)
        now = self._clock() if now is None else now
        self._active = False
        final = replace(self.stats(now), active=False)
        logger.info(
            "Session ended: %.0fs, focus %.1f%%, %d distraction event(s)",
            final.duration_s,
            final.focus_percent,
            final.distraction_events,
        )
        if self._config.save_summaries:
            self._write_summary(final)
        return final

    def _write_summary(self, stats: SessionStats) -> None:
        """Append one JSON line (numbers only) to ``logs/sessions.jsonl``."""
        try:
            log_dir = resolve_path(self._config.log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            started = datetime.fromtimestamp(self._started_wall or self._wall_clock())
            record = {
                "started": started.isoformat(timespec="seconds"),
                "duration_s": round(stats.duration_s, 1),
                "focus_percent": round(stats.focus_percent, 1),
                "distraction_events": stats.distraction_events,
                "events_by_state": stats.events_by_state,
                "time_by_state_s": {k: round(v, 1) for k, v in stats.time_by_state.items()},
            }
            with Path(log_dir / "sessions.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        except OSError as exc:
            logger.warning("Could not write the session summary: %s", exc)

"""Unit tests for session statistics (fake clock, temp log directory)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.core.focus_engine import FocusState
from src.core.session_manager import MAX_CREDITED_GAP_S, SessionManager
from src.utils.config import SessionConfig

F, D, P, N, Z = FocusState.FOCUSED, FocusState.DISTRACTED, FocusState.PHONE_DETECTED, FocusState.NO_FACE, FocusState.DROWSY


def make_session(tmp_path: Path, **overrides: object) -> SessionManager:
    return SessionManager(SessionConfig(log_dir=str(tmp_path), **overrides), wall_clock=lambda: 1_700_000_000.0)


def run(session: SessionManager, timeline: list[tuple[FocusState, float]], start: float = 0.0, dt: float = 0.1) -> float:
    """Feed (state, seconds) segments at ``dt`` resolution; return the time after the last update."""
    t = start
    for state, seconds in timeline:
        for _ in range(round(seconds / dt)):
            session.update(state, t)
            t += dt
    return t


class TestFocusAccounting:
    def test_focus_percentage(self, tmp_path: Path) -> None:
        session = make_session(tmp_path)
        session.start(0.0)
        end = run(session, [(F, 6.0), (D, 2.0), (F, 2.0)])
        stats = session.stats(end)
        assert stats.focus_percent == pytest.approx(80.0, abs=2.0)
        assert stats.time_by_state[F.value] == pytest.approx(8.0, abs=0.3)
        assert stats.time_by_state[D.value] == pytest.approx(2.0, abs=0.3)

    def test_time_before_first_focus_is_not_counted(self, tmp_path: Path) -> None:
        # Camera warm-up / the face search at start-up must not lower the score.
        session = make_session(tmp_path)
        session.start(0.0)
        end = run(session, [(N, 3.0), (F, 5.0)])
        stats = session.stats(end)
        assert stats.focus_percent == pytest.approx(100.0)
        assert stats.distraction_events == 0
        assert stats.duration_s == pytest.approx(end)  # wall duration still counts from the start

    def test_empty_session_has_zero_percent_not_a_crash(self, tmp_path: Path) -> None:
        session = make_session(tmp_path)
        assert session.stats().focus_percent == 0.0
        session.start(0.0)
        assert session.stats(0.0).focus_percent == 0.0

    def test_long_gaps_are_not_credited(self, tmp_path: Path) -> None:
        session = make_session(tmp_path)
        session.start(0.0)
        session.update(F, 0.0)
        session.update(F, 0.5)
        session.update(F, 60.0)  # the laptop slept for a minute
        assert session.stats(60.0).focused_s == pytest.approx(0.5)
        assert MAX_CREDITED_GAP_S < 60


class TestDistractionEvents:
    def test_counts_one_event_per_episode(self, tmp_path: Path) -> None:
        session = make_session(tmp_path)
        session.start(0.0)
        end = run(session, [(F, 2.0), (D, 2.0), (F, 2.0), (P, 1.0), (F, 1.0)])
        stats = session.stats(end)
        assert stats.distraction_events == 2
        assert stats.events_by_state == {D.value: 1, P.value: 1}

    def test_changing_between_non_focused_states_is_the_same_episode(self, tmp_path: Path) -> None:
        session = make_session(tmp_path)
        session.start(0.0)
        end = run(session, [(F, 2.0), (D, 1.0), (P, 1.0), (Z, 1.0), (N, 1.0)])
        stats = session.stats(end)
        assert stats.distraction_events == 1
        assert stats.events_by_state == {D.value: 1}  # attributed to the state that ended the focus
        assert all(stats.time_by_state[s.value] > 0 for s in (D, P, Z))  # but time is tracked per state

    def test_recovery_is_logged_with_its_duration(self, tmp_path: Path) -> None:
        session = make_session(tmp_path)
        session.start(0.0)
        end = run(session, [(F, 1.0), (D, 3.0), (F, 1.0)])
        kinds = [(e.kind, e.state) for e in session.stats(end).recent_events]
        assert kinds == [("distraction", D.value), ("recovered", F.value)]
        assert session.stats(end).recent_events[-1].detail == "after 3s"

    def test_recent_event_list_is_bounded(self, tmp_path: Path) -> None:
        session = make_session(tmp_path, max_recent_events=4)
        session.start(0.0)
        run(session, [(F, 0.2), (D, 0.2)] * 10)
        assert len(session.stats(5.0).recent_events) == 4


class TestLifecycleAndLogging:
    def test_updates_before_start_are_ignored(self, tmp_path: Path) -> None:
        session = make_session(tmp_path)
        session.update(F, 0.0)
        assert session.stats().duration_s == 0.0 and not session.active

    def test_start_discards_the_previous_session(self, tmp_path: Path) -> None:
        session = make_session(tmp_path)
        session.start(0.0)
        run(session, [(F, 1.0), (D, 1.0)])
        session.start(100.0)
        stats = session.stats(100.0)
        assert stats.distraction_events == 0 and stats.focused_s == 0.0

    def test_stop_writes_one_json_line_with_numbers_only(self, tmp_path: Path) -> None:
        session = make_session(tmp_path)
        session.start(0.0)
        end = run(session, [(F, 4.0), (D, 1.0)])
        final = session.stop(end)
        assert final.active is False
        lines = (tmp_path / "sessions.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert set(record) == {"started", "duration_s", "focus_percent", "distraction_events", "events_by_state", "time_by_state_s"}
        assert record["distraction_events"] == 1
        assert record["started"].startswith("2023-11-1")  # from the injected wall clock

    def test_stop_twice_writes_only_once(self, tmp_path: Path) -> None:
        session = make_session(tmp_path)
        session.start(0.0)
        run(session, [(F, 1.0)])
        session.stop(1.0)
        session.stop(2.0)
        assert len((tmp_path / "sessions.jsonl").read_text().splitlines()) == 1

    def test_summary_logging_can_be_disabled(self, tmp_path: Path) -> None:
        session = make_session(tmp_path, save_summaries=False)
        session.start(0.0)
        session.stop(1.0)
        assert not (tmp_path / "sessions.jsonl").exists()

    def test_unwritable_log_dir_does_not_crash(self, tmp_path: Path) -> None:
        blocker = tmp_path / "file_not_dir"
        blocker.write_text("x")
        session = SessionManager(SessionConfig(log_dir=str(blocker / "sub")))
        session.start(0.0)
        session.stop(1.0)  # must only log a warning

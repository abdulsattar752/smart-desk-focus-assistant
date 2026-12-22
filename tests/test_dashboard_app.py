"""Wiring tests for the Streamlit dashboard, run with Streamlit's in-process ``AppTest``.

The page is rendered against a :class:`FakeWorker`, so no webcam, model or browser is involved.
What is checked here is the dashboard's own behaviour: which widgets appear in which state,
what it asks the worker to do, and that every focus state renders without errors.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.view_models import controls_from_settings
from src.alerts.announcer import AnnouncementRecord
from src.alerts.voice_alert import AlertRecord, AlertType
from src.core.focus_engine import FocusState
from src.core.recognition import RecognitionStatus
from src.core.worker import STATUS_ERROR, STATUS_IDLE, STATUS_RUNNING, STATUS_STARTING, WorkerState
from src.detection.attention import AttentionState, AttentionStatus
from src.detection.hand_object import Association
from src.utils.config import load_settings
from tests import dashboard_fakes as fakes
from tests.helpers import held_status, make_hand

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
import app.dashboard as dash
from tests import dashboard_fakes as fakes

dash.get_worker = lambda: fakes.WORKER
dash.get_chat_service = lambda: fakes.CHAT
dash.get_base_settings = lambda: fakes.BASE["settings"]
dash.get_runtime_flags = lambda: fakes.FLAGS
dash.main()
"""


@pytest.fixture(autouse=True)
def worker(monkeypatch: pytest.MonkeyPatch) -> fakes.FakeWorker:
    """A fresh fake worker per test; logging setup is skipped so no log file is created.

    Auto-start is OFF in the default test settings (the idle page is what most tests inspect);
    ``TestAutoStart`` switches it on explicitly.
    """
    monkeypatch.setattr("src.utils.logger._configured", True)
    fakes.reset_dashboard_state(auto_start=False)
    return fakes.WORKER


def running(state: FocusState = FocusState.FOCUSED, recognition=None, last_announcement=None, **kwargs) -> WorkerState:
    snapshot = fakes.make_snapshot(state, recognition=recognition)
    result = fakes.make_result(snapshot, last_announcement=last_announcement)
    return WorkerState(status=STATUS_RUNNING, result=result, **kwargs)


def run_app() -> AppTest:
    return AppTest.from_string(SCRIPT, default_timeout=30).run()


def markdown_text(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


class TestIdle:
    def test_page_renders_with_start_available(self, worker: fakes.FakeWorker) -> None:
        at = run_app()
        assert not at.exception
        assert at.title[0].value == "Smart Desk Focus Assistant"
        labels = [b.label for b in at.button]
        assert "Start monitoring" in labels
        assert "Stop monitoring" not in labels
        assert "Camera is off" in markdown_text(at)
        assert at.button(key="recalibrate_btn").disabled
        assert worker.started_with == [], "rendering the page must never start the camera"

    def test_the_idle_screen_shows_three_getting_started_steps(self) -> None:
        text = markdown_text(run_app())
        for step in ("1. Start monitoring", "2. Look at the screen", "3. Hold an object"):
            assert step in text

    def test_has_the_required_controls(self) -> None:
        at = run_app()
        assert sorted(t.label for t in at.toggle) == sorted(
            [
                "Voice assistant",
                "Voice alerts",
                "Automatic capture",
                "Only objects in or near a hand",
                "Phone detection",
                "Hand tracking",
                "Object recognition",
                "Open vocabulary (other objects)",
                "Improve picture",
                "Spoken welcome",
                "Speak the answers",
                "Animated effects",
                "Reduce a colour cast",
            ]
        )
        assert len(at.slider) == 18
        assert at.number_input(key="camera_index").disabled is False

    def test_the_voice_assistant_has_its_own_switch_separate_from_focus_alerts(self) -> None:
        at = run_app()
        assert at.toggle(key="voice_enabled").value is True
        assert at.toggle(key="assistant_voice_enabled").value is True
        at.toggle(key="assistant_voice_enabled").set_value(False).run()
        assert at.toggle(key="voice_enabled").value is True

    def test_the_idle_page_points_to_the_recognition_section(self) -> None:
        assert any("Hand" in c.value and "object" in c.value.lower() for c in run_app().caption)

    def test_privacy_and_honesty_notes_are_visible(self) -> None:
        at = run_app()
        captions = " ".join(c.value for c in at.caption)
        assert "never recorded or uploaded" in captions
        assert "not true eye-gaze tracking" in captions

    def test_start_passes_the_current_controls_to_the_worker(self, worker: fakes.FakeWorker) -> None:
        at = run_app()
        at.toggle(key="phone_enabled").set_value(False)
        at.number_input(key="camera_index").set_value(1)
        at.slider(key="ear_threshold").set_value(0.18)
        at.button(key="start_btn").click().run()

        assert not at.exception
        assert len(worker.started_with) == 1
        settings = worker.started_with[0]
        assert settings.phone.enabled is False
        assert settings.camera.index == 1
        assert settings.eyes.ear_threshold == pytest.approx(0.18)
        assert settings.alerts.enabled == load_settings().alerts.enabled  # untouched control

    def test_reset_restores_the_default_thresholds(self) -> None:
        defaults = controls_from_settings(load_settings())
        at = run_app()
        at.slider(key="ear_threshold").set_value(0.15)
        at.slider(key="look_away_s").set_value(7.0).run()
        assert at.session_state["ear_threshold"] == pytest.approx(0.15)

        at.button(key="reset_btn").click().run()
        assert at.session_state["ear_threshold"] == pytest.approx(defaults["ear_threshold"])
        assert at.session_state["look_away_s"] == pytest.approx(defaults["look_away_s"])


class TestRunning:
    @pytest.fixture(autouse=True)
    def active(self, worker: fakes.FakeWorker) -> None:
        worker.active = True

    @pytest.mark.parametrize("state", list(FocusState))
    def test_every_focus_state_renders(self, worker: fakes.FakeWorker, state: FocusState) -> None:
        worker.state = running(state)
        at = run_app()
        assert not at.exception
        assert state.value in markdown_text(at)
        assert [b.label for b in at.button if b.label in ("Start monitoring", "Stop monitoring")] == ["Stop monitoring"]
        assert at.button(key="recalibrate_btn").disabled is False

    def test_shows_four_status_tiles_and_session_numbers(self, worker: fakes.FakeWorker) -> None:
        worker.state = running()
        at = run_app()
        text = markdown_text(at)
        for expected in ("Detected", "Open", "None"):
            assert expected in text
        metrics = {m.label: m.value for m in at.metric}
        assert metrics["Focus score"] == "75%"
        assert metrics["Distraction events"] == "2"
        assert metrics["Session time"] == "02:05"
        assert [s.value for s in at.subheader] == ["Current session"]

    def test_camera_choice_is_locked_while_running(self, worker: fakes.FakeWorker) -> None:
        worker.state = running()
        assert run_app().number_input(key="camera_index").disabled is True

    def test_last_voice_alert_is_reported(self, worker: fakes.FakeWorker) -> None:
        result = fakes.make_result(fakes.make_snapshot(), last_alert=AlertRecord(AlertType.PHONE, "Please put your phone away.", 0.0))
        worker.state = WorkerState(status=STATUS_RUNNING, result=result)
        at = run_app()
        assert any("Please put your phone away." in c.value for c in at.caption)

    def test_startup_warnings_are_shown(self, worker: fakes.FakeWorker) -> None:
        worker.state = running(warnings=("Phone detection is disabled: model missing",))
        at = run_app()
        assert any("Phone detection is disabled" in w.value for w in at.warning)

    def test_calibration_notice_and_failure_warning(self, worker: fakes.FakeWorker) -> None:
        calibrating = fakes.make_snapshot(attention=AttentionStatus(state=AttentionState.FOCUSED, yaw=1.0, pitch=1.0, calibrating=True))
        worker.state = WorkerState(status=STATUS_RUNNING, result=fakes.make_result(calibrating))
        at = run_app()
        assert any("Calibrating" in i.value for i in at.info)

        failed = fakes.make_snapshot(attention=AttentionStatus(state=AttentionState.FOCUSED, yaw=1.0, pitch=1.0, facing_screen=True, calibration_failed=True))
        worker.state = WorkerState(status=STATUS_RUNNING, result=fakes.make_result(failed))
        at = run_app()
        assert any("Calibration was skipped" in w.value for w in at.warning)

    def test_running_without_a_first_frame_shows_the_starting_card(self, worker: fakes.FakeWorker) -> None:
        worker.state = WorkerState(status=STATUS_RUNNING, result=None)
        at = run_app()
        assert not at.exception
        assert "Starting" in markdown_text(at)

    def test_stop_button_stops_the_worker(self, worker: fakes.FakeWorker) -> None:
        worker.state = running()
        at = run_app()
        at.button(key="stop_btn").click().run()
        assert worker.stops == 1
        assert [b.label for b in at.button if b.label in ("Start monitoring", "Stop monitoring")] == ["Start monitoring"]

    def test_recalibrate_button_asks_the_worker(self, worker: fakes.FakeWorker) -> None:
        worker.state = running()
        at = run_app()
        at.button(key="recalibrate_btn").click().run()
        assert worker.recalibrations == 1

    def test_changed_thresholds_are_pushed_once(self, worker: fakes.FakeWorker) -> None:
        worker.state = running()
        at = run_app()
        assert worker.updated_with == [], "a fresh session must not overwrite the running thresholds"

        at.slider(key="ear_threshold").set_value(0.17).run()
        assert len(worker.updated_with) == 1
        assert worker.updated_with[0].eyes.ear_threshold == pytest.approx(0.17)

        at.run()  # nothing changed
        assert len(worker.updated_with) == 1

    def test_voice_toggle_reaches_the_worker(self, worker: fakes.FakeWorker) -> None:
        worker.state = running()
        at = run_app()
        at.toggle(key="voice_enabled").set_value(False).run()
        assert worker.updated_with[-1].alerts.enabled is False

    def test_recognition_switches_reach_the_worker_and_leave_the_focus_alerts_alone(self, worker: fakes.FakeWorker) -> None:
        worker.state = running()
        at = run_app()
        at.toggle(key="assistant_voice_enabled").set_value(False).run()
        assert worker.updated_with[-1].assistant.voice_enabled is False
        assert worker.updated_with[-1].alerts.enabled is True  # the focus reminders were not touched
        at.toggle(key="hands_enabled").set_value(False).run()
        assert worker.updated_with[-1].hands.enabled is False
        at.toggle(key="objects_enabled").set_value(False).run()
        assert worker.updated_with[-1].objects.enabled is False
        assert not at.exception

    def test_the_announcement_cooldown_slider_reaches_the_worker(self, worker: fakes.FakeWorker) -> None:
        worker.state = running()
        at = run_app()
        assert at.slider(key="assistant_cooldown_s").value == 5.0  # the 5 s default
        at.slider(key="assistant_cooldown_s").set_value(12.0).run()
        assert worker.updated_with[-1].assistant.cooldown_seconds == 12.0


class TestRecognitionSection:
    """The "Hand & Object Recognition" section shown below the camera while monitoring."""

    @pytest.fixture(autouse=True)
    def active(self, worker: fakes.FakeWorker) -> None:
        worker.active = True

    TILE_LABELS = ["Hand detection", "Hands detected", "Detected object", "Object confidence", "Hand-object link", "Voice assistant"]

    def test_the_section_shows_all_six_values_even_with_nothing_in_view(self, worker: fakes.FakeWorker) -> None:
        worker.state = running()
        at = run_app()
        assert not at.exception
        assert any("Hand & Object Recognition" in h.value for h in at.header)
        captions = [c.value for c in at.caption]
        for label in self.TILE_LABELS:
            assert label in captions, label
        assert any("Nothing announced yet" in c for c in captions)

    def test_a_held_phone_is_shown_with_its_confidence_and_the_link_to_the_hand(self, worker: fakes.FakeWorker) -> None:
        worker.state = running(recognition=held_status("cell phone", confidence=0.87, hands=(make_hand(),)))
        at = run_app()
        text = markdown_text(at)
        assert "Mobile Phone" in text and "87%" in text and "Holding" in text and "Hand detected" in text
        assert any("model certainty" in c.value for c in at.caption)

    def test_the_last_announcement_is_shown(self, worker: fakes.FakeWorker) -> None:
        record = AnnouncementRecord("You are holding a bottle.", "bottle", Association.HELD, time.monotonic() - 3)
        worker.state = running(recognition=held_status("bottle"), last_announcement=record)
        at = run_app()
        assert any("Last announcement" in c.value and "You are holding a bottle." in c.value for c in at.caption)

    def test_the_voice_assistant_off_state_is_visible(self, worker: fakes.FakeWorker) -> None:
        worker.state = running()
        at = run_app()
        at.toggle(key="assistant_voice_enabled").set_value(False).run()
        assert "OFF" in markdown_text(at)
        assert any("Voice assistant is off" in c.value for c in at.caption)

    def test_the_honesty_note_says_what_cannot_be_recognised(self, worker: fakes.FakeWorker) -> None:
        worker.state = running()
        notes = " ".join(c.value for c in run_app().caption)
        assert "80 COCO classes" in notes and "Unknown Object" in notes and "not measured" in notes

    def test_a_failed_recognition_stage_is_explained_and_the_rest_of_the_page_still_works(self, worker: fakes.FakeWorker) -> None:
        worker.state = running(recognition=RecognitionStatus(error="YOLO model missing"), warnings=("Object recognition is disabled: YOLO model missing",))
        at = run_app()
        assert not at.exception
        assert "Unavailable" in markdown_text(at) and any("YOLO model missing" in w.value for w in at.warning)
        assert "Current session" in [s.value for s in at.subheader]

    def test_hand_and_object_features_switched_off_show_off(self, worker: fakes.FakeWorker) -> None:
        worker.state = running()
        at = run_app()
        at.toggle(key="hands_enabled").set_value(False)
        at.toggle(key="objects_enabled").set_value(False).run()
        text = markdown_text(at)
        assert not at.exception and text.count("Off") >= 2


class TestAutoStart:
    """``CAMERA_AUTO_START``: the camera switches on by itself, once per server process."""

    @staticmethod
    def enable(**environ: str) -> None:
        fakes.BASE["settings"] = fakes.base_settings(CAMERA_AUTO_START="true", **environ)

    def test_the_camera_starts_by_itself_when_the_page_first_opens(self, worker: fakes.FakeWorker) -> None:
        self.enable()
        at = run_app()
        assert not at.exception
        assert len(worker.started_with) == 1 and worker.active
        assert worker.started_with[0].camera.index == 0
        assert fakes.FLAGS["auto_started"] is True
        assert any("switches on automatically" in c.value for c in at.caption)

    def test_it_starts_with_the_configured_settings(self, worker: fakes.FakeWorker) -> None:
        self.enable(PHONE_ENABLED="false", ASSISTANT_COOLDOWN_SECONDS="9")
        run_app()
        started = worker.started_with[0]
        assert started.phone.enabled is False and started.assistant.cooldown_seconds == 9.0

    def test_it_is_not_started_again_on_later_reruns(self, worker: fakes.FakeWorker) -> None:
        self.enable()
        at = run_app()
        at.run()
        at.run()
        assert len(worker.started_with) == 1

    def test_after_stop_a_reload_or_a_new_tab_does_not_switch_the_camera_back_on(self, worker: fakes.FakeWorker) -> None:
        self.enable()
        at = run_app()
        at.button(key="stop_btn").click().run()
        assert worker.stops == 1 and not worker.active
        assert [b.label for b in at.button if b.label in ("Start monitoring", "Stop monitoring")] == ["Start monitoring"]
        run_app()  # a brand-new browser session of the same server process
        assert len(worker.started_with) == 1, "the user pressed Stop: the camera must stay off"

    def test_a_second_tab_never_starts_a_worker_that_is_already_running(self, worker: fakes.FakeWorker) -> None:
        self.enable()
        worker.active = True
        worker.state = running()
        run_app()
        assert worker.started_with == []

    def test_a_failed_start_is_not_retried_on_every_rerun(self, worker: fakes.FakeWorker) -> None:
        self.enable()
        worker.state = WorkerState(status=STATUS_ERROR, error="Could not open camera 0.")
        at = run_app()
        at.run()
        assert worker.started_with == []  # an error is shown; the user decides when to try again
        assert at.error[0].value == "Could not open camera 0."
        assert "Start monitoring" in [b.label for b in at.button]

    def test_switched_off_the_camera_waits_for_the_start_button(self, worker: fakes.FakeWorker) -> None:
        at = run_app()  # the default test settings have CAMERA_AUTO_START=false
        assert worker.started_with == [] and not worker.active
        assert not any("switches on automatically" in c.value for c in at.caption)
        at.button(key="start_btn").click().run()
        assert len(worker.started_with) == 1

    def test_the_default_setting_is_on(self) -> None:
        assert fakes.base_settings().camera.auto_start is True


class TestOtherStates:
    def test_starting_state_shows_progress_card(self, worker: fakes.FakeWorker) -> None:
        worker.active = True
        worker.state = WorkerState(status=STATUS_STARTING)
        at = run_app()
        assert not at.exception
        assert "Starting" in markdown_text(at)

    def test_error_is_shown_prominently_with_troubleshooting(self, worker: fakes.FakeWorker) -> None:
        worker.state = WorkerState(status=STATUS_ERROR, error="Could not open camera 0.")
        at = run_app()
        assert not at.exception
        assert at.error[0].value == "Could not open camera 0."
        assert "Troubleshooting" in [e.label for e in at.expander]
        assert "Start monitoring" in [b.label for b in at.button]

    def test_finished_session_summary_is_labelled_last_session(self, worker: fakes.FakeWorker) -> None:
        worker.state = WorkerState(status=STATUS_IDLE, final_stats=fakes.make_stats(active=False))
        at = run_app()
        assert at.subheader[0].value == "Last session"
        assert {m.label: m.value for m in at.metric}["Focus score"] == "75%"

    def test_empty_final_stats_are_not_shown(self, worker: fakes.FakeWorker) -> None:
        from src.core.session_manager import SessionStats

        worker.state = WorkerState(status=STATUS_IDLE, final_stats=SessionStats())
        at = run_app()
        assert not at.metric
        assert any("appear here once monitoring" in c.value for c in at.caption)


def html_blocks(at: AppTest) -> list[str]:
    return [element.proto.body for element in at.get("html")]


class TestHackerBranding:
    """The brand is added around the page without changing what the page does."""

    def test_the_page_carries_the_stylesheet_and_the_ticker_on_every_state(self, worker: fakes.FakeWorker) -> None:
        for state in (WorkerState(status=STATUS_IDLE), running(), WorkerState(status=STATUS_STARTING)):
            worker.state = state
            at = run_app()
            assert not at.exception
            blocks = html_blocks(at)
            assert any(block.lstrip().startswith("<style>") and ".st-key-hx_hero" in block for block in blocks)
            assert any('class="hx-ticker"' in block for block in blocks)

    def test_animations_are_on_by_default_and_the_switch_removes_only_the_motion(self) -> None:
        at = run_app()
        assert at.toggle(key="ui_motion").value is True
        assert any("@keyframes" in block for block in html_blocks(at))

        at.toggle(key="ui_motion").set_value(False).run()
        assert not at.exception
        blocks = html_blocks(at)
        assert not any("@keyframes" in block for block in blocks)
        assert any(".st-key-hx_hero" in block for block in blocks), "the still look stays when motion is off"

    def test_the_switch_is_a_sidebar_control_with_an_explanation(self) -> None:
        at = run_app()
        switch = at.sidebar.toggle(key="ui_motion")
        assert switch.label == "Animated effects"
        assert "reduce motion" in switch.help

    def test_the_motion_choice_does_not_touch_the_detection_settings_or_the_worker(self, worker: fakes.FakeWorker) -> None:
        at = run_app()
        before = at.toggle(key="voice_enabled").value
        at.toggle(key="ui_motion").set_value(False).run()
        assert at.toggle(key="voice_enabled").value == before
        assert worker.started_with == [] and worker.updated_with == []

    def test_the_page_title_and_its_greeting_text_are_unchanged_by_the_decoration(self) -> None:
        at = run_app()
        assert at.title[0].value == "Smart Desk Focus Assistant"  # the glitch, caret and prompts are CSS only
        headings = [header.value for header in at.header]
        assert "Live AI Vision" in " ".join(headings)
        assert not any(">" in heading for heading in headings), "the '>' prompt is drawn by CSS, never put into the text"


class TestPreviewPicture:
    """The picture on the page is the sharpened preview; the controls for it are in the Picture quality panel."""

    @staticmethod
    def spy(monkeypatch: pytest.MonkeyPatch) -> list[float]:
        import app.dashboard as dashboard

        calls: list[float] = []
        real = dashboard.prepare_preview

        def spy(frame, sharpen=0.0, **kwargs):
            calls.append(sharpen)
            return real(frame, sharpen=sharpen, **kwargs)

        monkeypatch.setattr(dashboard, "prepare_preview", spy)
        return calls

    def test_the_live_picture_is_prepared_with_the_configured_sharpness(
        self, worker: fakes.FakeWorker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = self.spy(monkeypatch)
        worker.state = running()
        at = run_app()
        assert not at.exception
        assert calls and calls[-1] == pytest.approx(0.5)

    def test_turning_the_slider_changes_what_is_used(self, worker: fakes.FakeWorker, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = self.spy(monkeypatch)
        worker.state = running()
        at = run_app()
        at.slider(key="picture_sharpen").set_value(1.0).run()
        assert not at.exception
        assert calls[-1] == pytest.approx(1.0)

    def test_with_improve_picture_off_the_camera_picture_is_shown_as_captured(
        self, worker: fakes.FakeWorker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = self.spy(monkeypatch)
        worker.state = running()
        at = run_app()
        at.toggle(key="picture_enabled").set_value(False).run()
        assert not at.exception
        assert calls[-1] == 0.0

    def test_the_picture_quality_panel_has_all_four_sliders(self) -> None:
        at = run_app()
        labels = [s.label for s in at.slider]
        for expected in ("Picture brightness", "Colour strength", "Grain reduction", "Sharpness (preview only)"):
            assert expected in labels
        assert at.slider(key="picture_denoise").value == pytest.approx(0.6)
        assert at.slider(key="picture_sharpen").value == pytest.approx(0.5)

    def test_the_grain_slider_reaches_the_worker_settings(self, worker: fakes.FakeWorker) -> None:
        worker.state = running()
        worker.active = True  # settings are only pushed to a worker that is running
        at = run_app()
        at.slider(key="picture_denoise").set_value(0.3).run()
        assert not at.exception
        assert worker.updated_with and worker.updated_with[-1].picture.denoise == pytest.approx(0.3)

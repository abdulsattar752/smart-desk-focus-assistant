"""The dashboard's nine sections: welcome, voice controls, talking, recording, history, gallery and settings.

Rendered with Streamlit's in-process ``AppTest`` against a fake worker (no webcam, no browser).
The screen recorder is a browser component, so only its presence and the Python side around it
are checked here; its JavaScript has its own tests (``tests/js``).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from app.view_models import SECTIONS
from src.core.activity import shared_store
from src.core.focus_engine import FocusState
from src.core.recognition import RecognitionStatus, RecognizedObject
from src.core.worker import STATUS_RUNNING, WorkerState
from src.detection.hand_object import Association
from src.detection.object_catalog import UNKNOWN_LABEL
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
    monkeypatch.setattr("src.utils.logger._configured", True)
    fakes.reset_dashboard_state(auto_start=False)
    return fakes.WORKER


def run_app() -> AppTest:
    return AppTest.from_string(SCRIPT, default_timeout=30).run()


def running(recognition: RecognitionStatus | None = None, **kwargs) -> WorkerState:
    result = fakes.make_result(fakes.make_snapshot(FocusState.FOCUSED, recognition=recognition))
    return WorkerState(status=STATUS_RUNNING, result=result, **kwargs)


def markdown_text(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def caption_text(at: AppTest) -> str:
    return "\n".join(c.value for c in at.caption)


def download_labels(at: AppTest) -> list[str]:
    return [b.label for b in at.get("download_button")]


def add_picture(label: str = "cell phone", confidence: float = 0.87, association: Association = Association.HELD) -> str:
    """Save one snapshot into the (sandboxed) gallery and return its record id."""
    store = shared_store(fakes.BASE["settings"].activity)
    frame = np.full((240, 320, 3), 120, dtype=np.uint8)
    obj = RecognizedObject(label, confidence, (100, 80, 200, 200), association, "", confirmed=True)
    record = store.save(frame, obj, (), "Abdul Sattar, you are holding a mobile phone.")
    assert record is not None
    return record.id


class TestStructure:
    def test_the_page_has_the_nine_sections_in_order(self) -> None:
        at = run_app()
        assert not at.exception
        assert len(at.header) == 9
        for header, section in zip(at.header, SECTIONS):
            assert header.value.endswith(section.title), (header.value, section.title)
        assert [s.title for s in SECTIONS] == [
            "Live AI Vision",
            "Hand & Object Recognition",
            "Focus Monitoring",
            "Voice Assistant",
            "Talk to the Assistant",
            "Screen Recording",
            "Detection History",
            "Captured Images Gallery",
            "Settings",
        ]

    def test_every_section_has_a_unique_anchor_the_sidebar_links_to(self) -> None:
        anchors = [s.anchor for s in SECTIONS]
        assert len(set(anchors)) == 9
        sidebar = "\n".join(m.value for m in run_app().sidebar.markdown)
        for section in SECTIONS:
            assert f"[{section.title}](#{section.anchor})" in sidebar

    @pytest.mark.parametrize(
        ("hour", "greeting"),
        [(8, "Good morning"), (13, "Good afternoon"), (19, "Good evening"), (23, "Hello")],
    )
    def test_the_user_is_greeted_by_name_for_the_time_of_day(self, monkeypatch: pytest.MonkeyPatch, hour: int, greeting: str) -> None:
        monkeypatch.setattr("app.dashboard.get_now", lambda: datetime(2026, 12, 22, hour, 5))
        text = markdown_text(run_app())
        assert f"{greeting}, Abdul Sattar" in text

    def test_the_header_says_welcome_with_the_date_and_time(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.dashboard.get_now", lambda: datetime(2026, 12, 22, 16, 25))
        text = "\n".join(c.value for c in run_app().caption)
        assert "Welcome \u00b7 Tuesday, 22 December 2026 \u00b7 16:25" in text

    def test_a_late_night_visit_gets_a_gentle_reminder_to_rest(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.dashboard.get_now", lambda: datetime(2026, 12, 22, 23, 30))
        assert "Take a break if your eyes feel tired" in "\n".join(c.value for c in run_app().caption)
        monkeypatch.setattr("app.dashboard.get_now", lambda: datetime(2026, 12, 22, 10, 0))
        assert "Take a break if your eyes feel tired" not in "\n".join(c.value for c in run_app().caption)

    def test_the_greeting_follows_the_configured_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.dashboard.get_now", lambda: datetime(2026, 12, 22, 9, 0))
        fakes.BASE["settings"] = fakes.base_settings(CAMERA_AUTO_START="false", ASSISTANT_USER_NAME="Sam Lee")
        text = markdown_text(run_app())
        assert "Good morning, Sam Lee" in text and "Good morning, Abdul Sattar" not in text

    def test_editing_the_name_changes_the_greeting_immediately(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.dashboard.get_now", lambda: datetime(2026, 12, 22, 9, 0))
        at = run_app()
        at.text_input(key="user_name").set_value("Sara").run()
        assert "Good morning, Sara" in markdown_text(at) and not at.exception

    def test_the_author_credit_is_in_the_hero_the_sidebar_and_the_footer(self) -> None:
        at = run_app()
        credit = "Prepared by Abdul Sattar \u00b7 AI Full-Stack Engineer \u2192 Applied AI / LLM Engineer"
        assert any(credit in c.value for c in at.sidebar.caption)
        assert sum(credit in c.value for c in at.main.caption) == 1  # the footer line
        text = markdown_text(at)
        assert "#### Abdul Sattar" in text
        assert any("AI Full-Stack Engineer \u2192 Applied AI / LLM Engineer" == c.value for c in at.caption)

    def test_the_author_credit_does_not_depend_on_the_configured_name(self) -> None:
        fakes.BASE["settings"] = fakes.base_settings(CAMERA_AUTO_START="false", ASSISTANT_USER_NAME="Sam Lee")
        assert "#### Abdul Sattar" in markdown_text(run_app())

    def test_sections_with_a_description_show_it_under_the_heading(self) -> None:
        captions = "\n".join(c.value for c in run_app().caption)
        for section in SECTIONS:
            if section.blurb:
                assert section.blurb in captions

    def test_the_preview_says_when_the_picture_was_auto_adjusted(self, worker: fakes.FakeWorker) -> None:
        import dataclasses

        from src.utils.picture import PictureAdjustment

        worker.active = True
        state = running()
        worker.state = dataclasses.replace(state, result=dataclasses.replace(state.result, picture=PictureAdjustment(0.2, 0.6, (1.0, 1.0, 1.0))))
        assert "Picture auto-adjusted: brightened by about" in "\n".join(c.value for c in run_app().caption)
        worker.state = running()  # no adjustment reported: nothing is claimed
        assert "Picture auto-adjusted" not in "\n".join(c.value for c in run_app().caption)

    def test_the_hero_shows_the_camera_state_chips(self, worker: fakes.FakeWorker) -> None:
        assert "Camera off" in markdown_text(run_app())
        worker.active = True
        worker.state = running()
        assert "Camera on" in markdown_text(run_app())

    def test_an_invalid_name_is_reported_and_the_previous_settings_are_kept(self) -> None:
        at = run_app()
        at.text_input(key="user_name").set_value("bad\x07name").run()
        assert any("ASSISTANT_USER_NAME" in e.value for e in at.sidebar.error)
        assert not at.exception


class TestRecognitionBadges:
    @pytest.fixture(autouse=True)
    def active(self, worker: fakes.FakeWorker) -> None:
        worker.active = True

    def test_a_held_object_shows_hand_detected_object_detected_and_object_in_hand(self, worker: fakes.FakeWorker) -> None:
        worker.state = running(held_status("cell phone", confidence=0.87, hands=(make_hand(),)))
        text = markdown_text(run_app())
        for badge in ("HAND DETECTED", "OBJECT DETECTED", "OBJECT IN HAND"):
            assert badge in text, badge
        assert "UNKNOWN OBJECT" not in text and "NOT ASSOCIATED" not in text

    def test_an_object_away_from_the_hand_is_reported_as_not_associated(self, worker: fakes.FakeWorker) -> None:
        worker.state = running(held_status("cup", association=Association.NONE, hands=(make_hand(),)))
        text = markdown_text(run_app())
        assert "OBJECT NOT ASSOCIATED WITH HAND" in text and "OBJECT IN HAND" not in text

    def test_an_unconfident_object_is_an_unknown_object_never_a_guessed_name(self, worker: fakes.FakeWorker) -> None:
        worker.state = running(held_status(UNKNOWN_LABEL, confidence=0.3, hands=(make_hand(),)))
        text = markdown_text(run_app())
        assert "UNKNOWN OBJECT" in text and "OBJECT DETECTED" not in text

    def test_an_empty_scene_shows_no_badges(self, worker: fakes.FakeWorker) -> None:
        worker.state = running()
        text = markdown_text(run_app())
        assert not any(b in text for b in ("HAND DETECTED", "OBJECT DETECTED", "OBJECT IN HAND", "UNKNOWN OBJECT"))

    def test_ai_status_activity_and_the_last_picture_are_shown_next_to_the_camera(self, worker: fakes.FakeWorker) -> None:
        worker.state = running(held_status("book", hands=(make_hand(),)))
        at = run_app()
        text = markdown_text(at)
        assert "AI status" in text and "Hands: ready" in text and "Objects: ready" in text
        captions = caption_text(at)
        assert "Detection activity: 1 hand, 1 object (1 held)" in captions
        assert "No picture saved yet" in captions


class TestVoiceSection:
    def test_the_voice_controls_exist_with_the_requested_defaults(self) -> None:
        at = run_app()
        assert at.text_input(key="user_name").value == "Abdul Sattar"
        assert at.slider(key="speech_rate").value == 170
        assert at.slider(key="speech_volume").value == 1.0
        assert at.slider(key="assistant_cooldown_s").value == 5.0
        assert at.toggle(key="assistant_voice_enabled").value is True
        assert "Test voice" in [b.label for b in at.button]

    def test_rate_volume_and_name_reach_a_running_worker(self, worker: fakes.FakeWorker) -> None:
        worker.active, worker.state = True, running()
        at = run_app()
        at.slider(key="speech_rate").set_value(210).run()
        assert worker.updated_with[-1].alerts.speech_rate == 210
        at.slider(key="speech_volume").set_value(0.4).run()
        assert worker.updated_with[-1].alerts.volume == pytest.approx(0.4)
        at.text_input(key="user_name").set_value("Sara").run()
        assert worker.updated_with[-1].assistant.user_name == "Sara"

    def test_test_voice_asks_the_running_session_to_speak(self, worker: fakes.FakeWorker, monkeypatch: pytest.MonkeyPatch) -> None:
        worker.active, worker.state = True, running()
        called: list = []
        monkeypatch.setattr("app.dashboard.speak_test", lambda *a, **k: called.append(a) or (True, "x"))
        at = run_app()
        at.button(key="test_voice_btn").click().run()
        assert worker.voice_tests == 1
        assert called == [], "with the camera on the running speaker is used, not a second one"
        assert not at.exception

    def test_test_voice_works_with_the_camera_off_using_the_configured_name_and_voice(
        self, worker: fakes.FakeWorker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple] = []
        monkeypatch.setattr("app.dashboard.speak_test", lambda config, text, *a, **k: calls.append((config, text)) or (True, "Voice test finished."))
        at = run_app()
        at.slider(key="speech_rate").set_value(150).run()
        at.button(key="test_voice_btn").click().run()
        assert worker.voice_tests == 0
        assert len(calls) == 1
        config, sentence = calls[0]
        assert config.speech_rate == 150
        assert "Abdul Sattar" in sentence and "voice test" in sentence

    def test_a_missing_speech_engine_is_explained(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.dashboard.speak_test", lambda *a, **k: (False, "No speech engine was found on this computer."))
        at = run_app()
        at.button(key="test_voice_btn").click().run()
        assert any("No speech engine" in e.value for e in at.error)

    def test_the_last_announcement_is_shown_in_the_voice_section(self, worker: fakes.FakeWorker) -> None:
        worker.active, worker.state = True, running()
        assert "Nothing announced yet" in caption_text(run_app())


class TestRecordingSection:
    def test_the_recorder_component_is_on_the_page_and_the_guidance_is_complete(self) -> None:
        at = run_app()
        assert not at.exception
        assert [c.key for c in at.get("bidi_component")] == ["screen_recorder"]
        labels = [e.label for e in at.expander]
        assert any("About recordings" in label for label in labels)
        assert any("shareable MP4" in label for label in labels)
        assert any("OBS" in label for label in labels)

    def test_the_guidance_is_honest_about_audio(self) -> None:
        text = markdown_text(run_app())
        assert "Also share system audio" in text
        assert "never claims audio that is not there" in text

    def test_the_camera_snapshot_button_needs_a_running_camera(self, worker: fakes.FakeWorker) -> None:
        idle = {b.label: b for b in run_app().get("download_button")}
        assert idle["Download camera snapshot (PNG)"].proto.disabled
        worker.active, worker.state = True, running()
        live = {b.label: b for b in run_app().get("download_button")}
        assert not live["Download camera snapshot (PNG)"].proto.disabled

    def test_without_ffmpeg_the_conversion_explains_how_to_get_it_or_use_obs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.dashboard.find_ffmpeg", lambda: None)
        at = run_app()
        assert any("FFmpeg is not installed" in i.value and "OBS" in i.value and "requirements.txt" in i.value for i in at.info)
        assert at.get("file_uploader")[0].proto.disabled
        assert at.radio(key="convert_preset").disabled

    def test_with_ffmpeg_the_uploader_is_enabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.dashboard.find_ffmpeg", lambda: "ffmpeg")
        at = run_app()
        assert not at.get("file_uploader")[0].proto.disabled
        assert not at.radio(key="convert_preset").disabled
        assert not any("FFmpeg is not installed" in i.value for i in at.info)

    def test_the_shareable_mp4_panel_is_open_and_comes_before_the_notes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.dashboard.find_ffmpeg", lambda: "ffmpeg")
        at = run_app()
        labels = [e.label for e in at.expander]
        panel = next(e for e in at.expander if e.label.startswith("Make a shareable MP4"))
        assert panel.proto.expanded, "people should not have to hunt for it"
        assert labels.index(panel.label) < next(i for i, label in enumerate(labels) if label.startswith("About recordings"))
        for place in ("WhatsApp", "Google Drive", "Instagram", "YouTube"):
            assert place in panel.label or place in caption_text(at)
        assert "not uploaded anywhere" in caption_text(at)

    def test_the_converter_takes_what_the_recorder_makes_and_offers_two_sizes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.dashboard.find_ffmpeg", lambda: "ffmpeg")
        at = run_app()
        accepted = {t.lstrip(".") for t in at.get("file_uploader")[0].proto.type}
        assert {"webm", "mp4"} <= accepted
        radio = at.radio(key="convert_preset")
        assert radio.value == "standard"
        assert [o.split(" (")[0] for o in radio.options] == ["Standard", "Small file"]

    def test_the_upload_limit_is_larger_than_a_long_recording(self) -> None:
        import tomllib

        config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
        # 30 minutes at the recorder's 2.5 Mbit/s is about 560 MB; Streamlit's own default (200 MB) would refuse it
        assert config["server"]["maxUploadSize"] >= 600

    def test_the_recorder_is_not_inside_an_auto_refreshing_fragment(self) -> None:
        """A fragment that reruns five times a second would reset a recording in progress."""
        source = (ROOT / "app" / "dashboard.py").read_text(encoding="utf-8")
        body = source.split("def render_recording")[1].split("def render_conversion")[0]
        assert "screen_recorder(" in body and "st.fragment" not in body


class TestHistoryAndGallery:
    def test_an_empty_gallery_explains_when_pictures_are_saved(self) -> None:
        at = run_app()
        text = caption_text(at)
        assert "The gallery is empty" in text and "No detections yet" in text
        assert "0 pictures" in text
        zip_button = [b for b in at.get("download_button") if b.label == "Download all (ZIP)"][0]
        assert zip_button.proto.disabled

    def test_a_saved_picture_appears_with_name_time_confidence_status_and_buttons(self) -> None:
        record_id = add_picture("mobile phone", 0.87, Association.HELD)
        at = run_app()
        text = markdown_text(at)
        assert "Mobile Phone" in text and "87%" in text and "Confirmed" in text and "Held in hand" in text
        assert any(b.key == f"del_{record_id}" for b in at.button)
        assert "Download" in download_labels(at)
        assert "1 picture " in caption_text(at)

    def test_the_history_table_lists_every_detection_newest_first(self) -> None:
        add_picture("book", 0.7, Association.NEAR)
        add_picture("mobile phone", 0.87, Association.HELD)
        frame = run_app().dataframe[0].value
        assert list(frame["Object"]) == ["Mobile Phone", "Book"]
        assert list(frame["Hand"]) == ["Held in hand", "Near the hand"]
        assert list(frame.columns) == ["Date", "Time", "Object", "Confidence", "Status", "Hand", "Recognised by"]

    def test_download_all_and_the_csv_are_offered_when_there_are_pictures(self) -> None:
        add_picture()
        at = run_app()
        labels = download_labels(at)
        assert "Download all (ZIP)" in labels and "Download history (CSV)" in labels
        assert not [b for b in at.get("download_button") if b.label == "Download all (ZIP)"][0].proto.disabled

    def test_deleting_one_picture_removes_it_from_disk_and_the_page(self) -> None:
        keep, remove = add_picture("book"), add_picture("cup")
        at = run_app()
        at.button(key=f"del_{remove}").click().run()
        store = shared_store(fakes.BASE["settings"].activity)
        assert [r.id for r in store.records()] == [keep]
        assert not any(b.key == f"del_{remove}" for b in at.button)
        assert any(b.key == f"del_{keep}" for b in at.button)

    def test_delete_all_asks_first_and_cancel_keeps_everything(self) -> None:
        add_picture(), add_picture("book")
        at = run_app()
        at.button(key="delete_all_btn").click().run()
        assert any("Permanently delete all 2" in w.value for w in at.warning)
        store = shared_store(fakes.BASE["settings"].activity)
        assert store.count() == 2, "nothing is deleted until it is confirmed"
        at.button(key="cancel_delete_btn").click().run()
        assert store.count() == 2 and not at.warning

    def test_confirming_delete_all_empties_the_gallery_and_the_folder(self) -> None:
        add_picture(), add_picture("book")
        at = run_app()
        at.button(key="delete_all_btn").click().run()
        at.button(key="confirm_delete_btn").click().run()
        store = shared_store(fakes.BASE["settings"].activity)
        assert store.count() == 0 and not list((store.root / "images").glob("*.jpg"))
        assert "The gallery is empty" in caption_text(at)

    def test_only_the_newest_pictures_are_shown_until_show_more_is_pressed(self) -> None:
        for number in range(14):
            add_picture(f"object {number}")
        at = run_app()
        assert len([b for b in at.button if b.key.startswith("del_")]) == 12
        at.button(key="show_more_btn").click().run()
        assert len([b for b in at.button if b.key.startswith("del_")]) == 14

    def test_the_capture_switch_reaches_the_running_worker(self, worker: fakes.FakeWorker) -> None:
        worker.active, worker.state = True, running()
        at = run_app()
        assert at.toggle(key="activity_enabled").value is True
        at.toggle(key="activity_enabled").set_value(False).run()
        assert worker.updated_with[-1].activity.enabled is False
        assert "Automatic picture capture is off" in caption_text(at)

    def test_with_capture_off_the_empty_history_says_why(self) -> None:
        at = run_app()
        at.toggle(key="activity_enabled").set_value(False).run()
        assert "Automatic capture is off" in caption_text(at)

    def test_the_privacy_note_says_pictures_are_crops_kept_locally(self) -> None:
        text = caption_text(run_app())
        assert "crop around your hand and the object" in text and "local `activity/` folder" in text

    def test_the_dashboard_uses_the_same_store_object_as_the_worker(self) -> None:
        import app.dashboard as dash
        from src.core.activity import ActivityRecorder

        settings = fakes.BASE["settings"]
        assert dash.get_store(settings) is ActivityRecorder(settings.activity).store


class TestSettingsSection:
    def test_the_detector_switches_and_thresholds_live_in_the_settings_section(self) -> None:
        at = run_app()
        assert at.toggle(key="phone_enabled").value is True
        assert at.slider(key="ear_threshold").value == pytest.approx(fakes.BASE["settings"].eyes.ear_threshold)
        assert "Reset to defaults" in [b.label for b in at.button]

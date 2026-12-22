"""How the dashboard reports the optional open-vocabulary ("any object") model.

The view-model functions are pure, so most of these tests call them directly; two run the real page.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from streamlit.testing.v1 import AppTest

from app.view_models import (
    CONTROL_FIELDS,
    ai_status_items,
    build_recognition_tiles,
    controls_from_settings,
    openvocab_status,
    recognition_note,
    settings_from_controls,
)
from src.core.recognition import HandsStatus, RecognitionStatus, RecognizedObject
from src.detection.hand_object import Association
from src.detection.openvocab_client import (
    STATE_DOWNLOADING,
    STATE_ERROR,
    STATE_LOADING,
    STATE_OFF,
    STATE_READY,
    STATE_STARTING,
    OpenVocabInfo,
)
from tests import dashboard_fakes as fakes
from tests.test_dashboard_sections import markdown_text, running, run_app, worker  # noqa: F401  (fixture re-used)


def snapshot(state: str = STATE_READY, detail: str = "", primary: RecognizedObject | None = None):
    recognition = RecognitionStatus(
        objects_enabled=True,
        hands=HandsStatus(enabled=True),
        objects=(primary,) if primary else (),
        primary=primary,
        openvocab=OpenVocabInfo(state=state, detail=detail),
    )
    return fakes.make_snapshot(recognition=recognition)


def with_openvocab(settings, **changes):
    return replace(settings, openvocab=replace(settings.openvocab, **changes))


@pytest.fixture
def settings():
    return fakes.base_settings()


class TestOpenVocabStatusBadge:
    @pytest.mark.parametrize(
        ("state", "word", "color"),
        [
            (STATE_READY, "ready", "green"),
            (STATE_DOWNLOADING, "downloading", "orange"),
            (STATE_LOADING, "loading", "orange"),
            (STATE_STARTING, "loading", "orange"),
            (STATE_ERROR, "unavailable", "red"),
            (STATE_OFF, "waiting", "gray"),
        ],
    )
    def test_each_model_state_has_its_own_word_and_colour(self, settings, state: str, word: str, color: str) -> None:
        item = openvocab_status(snapshot(state, "why"), settings)
        assert (item.name, item.state, item.color) == ("Open vocabulary", word, color)

    def test_the_reason_for_an_error_is_carried_along(self, settings) -> None:
        item = openvocab_status(snapshot(STATE_ERROR, "The model is not on this computer"), settings)
        assert "not on this computer" in item.detail

    def test_it_is_off_when_the_setting_is_off(self, settings) -> None:
        item = openvocab_status(snapshot(STATE_READY), with_openvocab(settings, enabled=False))
        assert (item.state, item.color) == ("off", "gray")

    @pytest.mark.parametrize("section", ["hands", "objects"])
    def test_it_is_off_while_it_cannot_be_used(self, settings, section: str) -> None:
        disabled = replace(settings, **{section: replace(getattr(settings, section), enabled=False)})
        item = openvocab_status(snapshot(STATE_READY), disabled)
        assert item.state == "off" and "hand tracking" in item.detail.lower()

    def test_it_appears_between_objects_and_voice_in_the_status_list(self, settings) -> None:
        names = [i.name for i in ai_status_items(snapshot(), settings, voice_available=True)]
        assert names == ["Face & focus", "Hands", "Objects", "Open vocabulary", "Voice"]


class TestRecognitionNote:
    @pytest.mark.parametrize("state", [STATE_READY, STATE_DOWNLOADING, STATE_LOADING, STATE_ERROR, STATE_OFF])
    def test_every_version_keeps_the_honest_core(self, settings, state: str) -> None:
        note = recognition_note(snapshot(state), settings)
        assert "80 COCO classes" in note and "Unknown Object" in note and "not measured" in note

    def test_when_ready_it_says_guesses_carry_a_question_mark(self, settings) -> None:
        note = recognition_note(snapshot(STATE_READY), settings)
        assert "\u201c?\u201d" in note and "guess" in note

    def test_while_downloading_it_says_only_the_80_classes_can_be_named(self, settings) -> None:
        note = recognition_note(snapshot(STATE_DOWNLOADING), settings)
        assert "downloading" in note and "only those 80 classes" in note

    def test_when_off_it_says_the_second_model_is_not_running(self, settings) -> None:
        note = recognition_note(snapshot(STATE_READY), with_openvocab(settings, enabled=False))
        assert "not running" in note and "\u201c?\u201d" not in note


class TestObjectTile:
    def _detail(self, settings, obj: RecognizedObject) -> str:
        tiles = build_recognition_tiles(snapshot(STATE_READY, primary=obj), settings, voice_available=True)
        return next(t for t in tiles if t.label == "Detected object").detail

    def test_a_yolo_name_is_labelled_as_a_coco_class(self, settings) -> None:
        obj = RecognizedObject("cup", 0.9, (1, 2, 30, 60), Association.HELD, confirmed=True)
        assert "COCO class: cup" in self._detail(settings, obj)

    def test_an_open_vocabulary_name_is_labelled_as_such(self, settings) -> None:
        obj = RecognizedObject("wallet", 0.7, (1, 2, 30, 60), Association.HELD, confirmed=True, source="openvocab")
        detail = self._detail(settings, obj)
        assert "Open-vocabulary name" in detail and "COCO" not in detail

    def test_an_uncertain_open_vocabulary_name_is_called_a_guess(self, settings) -> None:
        obj = RecognizedObject("wallet", 0.5, (1, 2, 30, 60), Association.HELD, confirmed=True, source="openvocab", uncertain=True)
        assert "guess" in self._detail(settings, obj)


class TestToggle:
    def test_the_control_is_mapped_onto_the_openvocab_setting(self, settings) -> None:
        assert CONTROL_FIELDS["openvocab_enabled"] == ("openvocab", "enabled")
        controls = controls_from_settings(settings)
        assert controls["openvocab_enabled"] is settings.openvocab.enabled
        flipped = settings_from_controls(settings, {**controls, "openvocab_enabled": not settings.openvocab.enabled})
        assert flipped.openvocab.enabled is (not settings.openvocab.enabled)

    def test_the_page_offers_the_toggle_and_it_changes_the_settings_sent_to_the_worker(self, worker) -> None:  # noqa: F811
        worker.active = True
        worker.state = running()
        at: AppTest = run_app()
        toggle = at.toggle(key="openvocab_enabled")
        assert toggle.value is True
        toggle.set_value(False).run()
        assert not at.exception
        assert worker.updated_with and worker.updated_with[-1].openvocab.enabled is False

    def test_the_badge_is_on_the_page(self, worker) -> None:  # noqa: F811
        worker.active = True
        worker.state = running(recognition=snapshot(STATE_DOWNLOADING).recognition)
        assert "Open vocabulary: downloading" in markdown_text(run_app())

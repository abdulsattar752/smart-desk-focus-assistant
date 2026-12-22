"""Unit tests for the dashboard's presentation logic (no Streamlit, no camera)."""

from __future__ import annotations

from datetime import datetime

import pytest

from app.view_models import (
    AUTHOR_NAME,
    AUTHOR_ROLE,
    CONTROL_FIELDS,
    SECTIONS,
    SLIDERS,
    STATE_ORDER,
    STATE_STYLES,
    announcement_line,
    build_recognition_tiles,
    build_status_tiles,
    author_credit,
    controls_from_settings,
    date_line,
    distraction_breakdown,
    event_line,
    format_duration,
    greeting_title,
    hero_chips,
    picture_note,
    recent_event_lines,
    record_caption,
    settings_from_controls,
    time_by_state_rows,
    time_greeting,
)
from src.alerts.announcer import AnnouncementRecord
from src.core.focus_engine import FocusState
from src.core.recognition import HandsStatus, RecognitionStatus, RecognizedObject
from src.core.session_manager import SessionEvent, SessionStats
from src.core.worker import STATUS_ERROR, STATUS_IDLE, STATUS_RUNNING, STATUS_STARTING
from src.detection.attention import AttentionState, AttentionStatus
from src.detection.eye_tracking import EyeStatus
from src.detection.hand_object import Association
from src.detection.object_catalog import UNKNOWN_LABEL
from src.detection.phone_detection import PhoneBox, PhoneStatus
from src.utils.config import ConfigError, Settings
from tests.dashboard_fakes import make_snapshot, make_stats
from tests.helpers import make_hand


def at_hour(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 22, hour, minute)


class TestTimeGreeting:
    @pytest.mark.parametrize(
        ("hour", "minute", "expected"),
        [
            (5, 0, "Good morning"),
            (11, 59, "Good morning"),
            (12, 0, "Good afternoon"),
            (16, 59, "Good afternoon"),
            (17, 0, "Good evening"),
            (21, 59, "Good evening"),
            (22, 0, "Hello"),
            (0, 0, "Hello"),
            (4, 59, "Hello"),
        ],
    )
    def test_the_words_follow_the_hour(self, hour: int, minute: int, expected: str) -> None:
        assert time_greeting(at_hour(hour, minute)).text == expected

    def test_every_hour_of_the_day_has_a_greeting_with_an_icon(self) -> None:
        for hour in range(24):
            greeting = time_greeting(at_hour(hour))
            assert greeting.text and greeting.icon.startswith(":material/") and greeting.icon.endswith(":")

    def test_only_the_late_night_greeting_carries_a_rest_reminder(self) -> None:
        notes = {hour: time_greeting(at_hour(hour)).note for hour in range(24)}
        assert all(notes[hour] == "" for hour in range(5, 22))
        assert all("break" in notes[hour] for hour in (22, 23, 0, 1, 2, 3, 4))

    def test_the_title_has_the_name(self) -> None:
        assert greeting_title("Abdul Sattar", at_hour(9)) == "Good morning, Abdul Sattar"
        assert greeting_title("Abdul Sattar", at_hour(14)) == "Good afternoon, Abdul Sattar"
        assert greeting_title("Abdul Sattar", at_hour(19)) == "Good evening, Abdul Sattar"

    def test_a_blank_name_gives_just_the_greeting(self) -> None:
        assert greeting_title("", at_hour(9)) == "Good morning"
        assert greeting_title("   ", at_hour(9)) == "Good morning"

    def test_the_name_is_trimmed(self) -> None:
        assert greeting_title("  Sam Lee ", at_hour(9)) == "Good morning, Sam Lee"


class TestDateLine:
    def test_weekday_day_month_year_and_time(self) -> None:
        assert date_line(datetime(2026, 12, 22, 16, 25)) == "Tuesday, 22 December 2026 \u00b7 16:25"

    def test_the_day_is_not_zero_padded(self) -> None:
        assert date_line(datetime(2026, 1, 5, 7, 3)) == "Monday, 5 January 2026 \u00b7 07:03"


class TestAuthorCredit:
    def test_names_the_author_and_the_role_in_one_line(self) -> None:
        credit = author_credit()
        assert credit == "Prepared by Abdul Sattar \u00b7 AI Full-Stack Engineer \u2192 Applied AI / LLM Engineer"
        assert "\n" not in credit

    def test_the_constants_match(self) -> None:
        assert AUTHOR_NAME == "Abdul Sattar"
        assert AUTHOR_ROLE == "AI Full-Stack Engineer \u2192 Applied AI / LLM Engineer"


class TestSectionBlurbs:
    def test_blurbs_are_single_sentences_without_markdown(self) -> None:
        for section in SECTIONS:
            assert "\n" not in section.blurb
            assert not any(mark in section.blurb for mark in ("*", "`", "["))

    def test_the_recorder_and_gallery_explain_themselves_so_they_have_no_blurb(self) -> None:
        by_anchor = {s.anchor: s for s in SECTIONS}
        assert by_anchor["screen-recording"].blurb == "" and by_anchor["captured-images-gallery"].blurb == ""
        assert all(s.blurb for s in SECTIONS if s.anchor not in ("screen-recording", "captured-images-gallery"))


class TestHeroChips:
    def settings(self, **environ: str) -> Settings:
        from tests.dashboard_fakes import base_settings

        return base_settings(**environ)

    @pytest.mark.parametrize(
        ("status", "text", "color"),
        [
            (STATUS_RUNNING, "Camera on", "green"),
            (STATUS_STARTING, "Camera starting", "orange"),
            (STATUS_ERROR, "Camera problem", "red"),
            (STATUS_IDLE, "Camera off", "gray"),
        ],
    )
    def test_the_first_chip_is_the_camera_state(self, status: str, text: str, color: str) -> None:
        chip = hero_chips(status, self.settings())[0]
        assert text in chip.text and chip.color == color

    def test_the_privacy_chip_is_always_there(self) -> None:
        for status in (STATUS_IDLE, STATUS_RUNNING):
            assert any("Runs on this computer" in chip.text for chip in hero_chips(status, self.settings()))

    def test_picture_saving_and_voice_chips_follow_the_settings(self) -> None:
        on = " | ".join(c.text for c in hero_chips(STATUS_IDLE, self.settings(ACTIVITY_ENABLED="true", ASSISTANT_VOICE_ENABLED="true")))
        off = " | ".join(c.text for c in hero_chips(STATUS_IDLE, self.settings(ACTIVITY_ENABLED="false", ASSISTANT_VOICE_ENABLED="false")))
        assert "Picture saving on" in on and "Voice on" in on
        assert "Picture saving off" in off and "Voice off" in off

    def test_every_chip_is_a_streamlit_badge(self) -> None:
        for chip in hero_chips(STATUS_RUNNING, self.settings()):
            assert chip.markdown.startswith(":") and chip.markdown.endswith("]") and "-badge[" in chip.markdown


class TestPictureNote:
    def test_nothing_is_said_when_the_picture_is_untouched(self) -> None:
        from src.utils.picture import PictureAdjustment

        assert picture_note(None) == ""
        assert picture_note(PictureAdjustment(0.5, 1.0, (1.0, 1.0, 1.0))) == ""
        assert picture_note(PictureAdjustment(0.5, 0.98, (1.0, 1.0, 1.0))) == ""  # a lift of under 5 % is not worth a line

    def test_a_lift_is_reported_in_percent(self) -> None:
        from src.utils.picture import PictureAdjustment

        note = picture_note(PictureAdjustment(0.28, 0.65, (1.0, 1.0, 1.0)))
        assert note.startswith("Picture auto-adjusted: brightened by about ") and note.endswith("%.")

    def test_a_colour_cast_correction_is_reported(self) -> None:
        from src.utils.picture import PictureAdjustment

        assert picture_note(PictureAdjustment(0.5, 1.0, (1.1, 1.0, 0.9))) == "Picture auto-adjusted: colour cast reduced."

    def test_both_are_listed(self) -> None:
        from src.utils.picture import PictureAdjustment

        note = picture_note(PictureAdjustment(0.28, 0.65, (1.1, 1.0, 0.9)))
        assert "brightened" in note and "colour cast reduced" in note


class TestPictureControls:
    def test_the_welcome_switch_maps_to_the_assistant_section(self) -> None:
        assert CONTROL_FIELDS["assistant_welcome_enabled"] == ("assistant", "welcome_enabled")
        assert controls_from_settings(Settings())["assistant_welcome_enabled"] is True
        values = controls_from_settings(Settings())
        values["assistant_welcome_enabled"] = False
        assert settings_from_controls(Settings(), values).assistant.welcome_enabled is False

    def test_the_controls_map_to_the_picture_section(self) -> None:
        for key, field in [("picture_enabled", "enabled"), ("picture_white_balance", "white_balance"), ("picture_brightness", "brightness"), ("picture_color", "color"), ("picture_denoise", "denoise"), ("picture_sharpen", "sharpen")]:
            assert CONTROL_FIELDS[key] == ("picture", field)

    def test_the_sliders_start_at_the_configured_values(self) -> None:
        values = controls_from_settings(Settings())
        assert values["picture_brightness"] == pytest.approx(0.44) and values["picture_color"] == pytest.approx(1.12)
        assert values["picture_denoise"] == pytest.approx(0.6) and values["picture_sharpen"] == pytest.approx(0.5)
        assert values["picture_enabled"] is True and values["picture_white_balance"] is True

    def test_slider_ranges_are_inside_what_the_config_accepts(self) -> None:
        from app.view_models import sliders_for

        for spec in sliders_for("picture"):
            low, high = spec.minimum, spec.maximum
            field = CONTROL_FIELDS[spec.key][1]
            for value in (low, high):
                Settings().updated("picture", **{field: value})  # must not raise

    def test_a_changed_control_reaches_the_settings(self) -> None:
        values = controls_from_settings(Settings())
        values.update(picture_enabled=False, picture_brightness=0.55)
        result = settings_from_controls(Settings(), values)
        assert result.picture.enabled is False and result.picture.brightness == 0.55


class TestRecordCaption:
    def record(self, **kwargs):
        from src.core.activity import ActivityRecord

        fields = dict(
            id="r1", captured_at="2026-12-22T15:30:12", label="mobile phone", confidence=0.87, association="held",
            in_hand=True, status="confirmed", source="yolo", sentence="", image="r1.jpg",
        )
        fields.update(kwargs)
        return ActivityRecord(**fields)

    def test_short_separate_lines_so_cards_keep_the_same_height(self) -> None:
        lines = record_caption(self.record()).split("\n\n")
        assert len(lines) == 4
        assert lines[0].startswith("**") and "87%" in lines[0]
        assert "2026-12-22 15:30:12" in lines[1]
        assert "-badge[" in lines[2]
        assert max(len(line) for line in lines) < 60

    def test_a_guess_gets_a_different_badge_colour_from_a_confirmed_name(self) -> None:
        confirmed = record_caption(self.record(status="confirmed"))
        guess = record_caption(self.record(status="uncertain"))
        assert confirmed.split("\n\n")[2] != guess.split("\n\n")[2]


class TestFormatDuration:
    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [(0, "00:00"), (5, "00:05"), (59.9, "00:59"), (61, "01:01"), (3599, "59:59"), (3600, "1:00:00"), (3725, "1:02:05")],
    )
    def test_formats(self, seconds: float, expected: str) -> None:
        assert format_duration(seconds) == expected

    def test_negative_is_clamped(self) -> None:
        assert format_duration(-5) == "00:00"


class TestStateStyles:
    def test_every_state_has_a_style_and_a_chart_slot(self) -> None:
        assert set(STATE_STYLES) == set(FocusState)
        assert sorted(s.value for s in STATE_ORDER) == sorted(s.value for s in FocusState)
        assert len(set(STATE_ORDER)) == len(STATE_ORDER)

    def test_only_focused_is_green(self) -> None:
        greens = [state for state, style in STATE_STYLES.items() if style.color == "green"]
        assert greens == [FocusState.FOCUSED]


def tiles_by_label(snapshot, phone_enabled: bool = True):
    return {tile.label: tile for tile in build_status_tiles(snapshot, phone_enabled)}


class TestStatusTiles:
    def test_always_four_tiles_in_a_fixed_order(self) -> None:
        tiles = build_status_tiles(make_snapshot(), True)
        assert [t.label for t in tiles] == ["Face", "Eyes", "Looking away", "Phone"]

    def test_focused_everything_ok(self) -> None:
        tiles = tiles_by_label(make_snapshot(FocusState.FOCUSED))
        assert (tiles["Face"].value, tiles["Eyes"].value, tiles["Looking away"].value, tiles["Phone"].value) == (
            "Detected",
            "Open",
            "No",
            "None",
        )
        assert {t.color for t in tiles.values()} == {"green"}

    def test_no_face_marks_face_missing_and_the_rest_unknown(self) -> None:
        snapshot = make_snapshot(
            FocusState.NO_FACE,
            face_present=False,
            eyes=EyeStatus(),
            attention=AttentionStatus(state=AttentionState.NO_FACE, face_missing_s=4.2),
        )
        tiles = tiles_by_label(snapshot)
        assert tiles["Face"].value == "Not found"
        assert "4 s" in tiles["Face"].detail
        assert tiles["Eyes"].value == "Unknown"
        assert tiles["Looking away"].value == "Unknown"

    def test_closed_eyes_blink_vs_prolonged(self) -> None:
        brief = make_snapshot(eyes=EyeStatus(ear=0.1, eyes_closed=True, closed_duration_s=0.3))
        long = make_snapshot(
            FocusState.DROWSY, eyes=EyeStatus(ear=0.1, eyes_closed=True, closed_duration_s=2.5, prolonged_closure=True)
        )
        assert tiles_by_label(brief)["Eyes"].value == "Closed"
        assert tiles_by_label(brief)["Eyes"].color == "orange"
        assert tiles_by_label(long)["Eyes"].value == "Closed too long"
        assert tiles_by_label(long)["Eyes"].color == "red"
        assert "2.5 s" in tiles_by_label(long)["Eyes"].detail

    def test_looking_away_shows_duration_and_angles(self) -> None:
        tile = tiles_by_label(make_snapshot(FocusState.DISTRACTED))["Looking away"]
        assert tile.value == "Yes"
        assert tile.color == "orange"
        assert "3.0 s" in tile.detail and "yaw +40" in tile.detail

    def test_calibrating_is_not_judged(self) -> None:
        snapshot = make_snapshot(
            attention=AttentionStatus(state=AttentionState.FOCUSED, yaw=50.0, pitch=0.0, facing_screen=False, calibrating=True)
        )
        tile = tiles_by_label(snapshot)["Looking away"]
        assert tile.value == "Calibrating"
        assert tile.color == "blue"

    def test_phone_tile_variants(self) -> None:
        confirmed = tiles_by_label(make_snapshot(FocusState.PHONE_DETECTED))["Phone"]
        candidate = tiles_by_label(
            make_snapshot(phone=PhoneStatus(boxes=(PhoneBox(0, 0, 5, 5, 0.5),), confidence=0.5, consecutive_hits=1))
        )["Phone"]
        off = tiles_by_label(make_snapshot(), phone_enabled=False)["Phone"]
        broken = tiles_by_label(make_snapshot(phone_error="model missing"))["Phone"]

        assert (confirmed.value, confirmed.color) == ("Detected", "red")
        assert "80%" in confirmed.detail
        assert (candidate.value, candidate.color) == ("Checking", "orange")
        assert (off.value, off.color) == ("Off", "gray")
        assert (broken.value, broken.color) == ("Unavailable", "gray")

    def test_phone_off_wins_over_a_stale_error(self) -> None:
        assert tiles_by_label(make_snapshot(phone_error="x"), phone_enabled=False)["Phone"].value == "Off"

    def test_every_value_is_text_so_colour_is_never_the_only_signal(self) -> None:
        for state in FocusState:
            for tile in build_status_tiles(make_snapshot(state), True):
                assert tile.value.strip() and tile.detail.strip()


def hands_status(count: int = 1, enabled: bool = True, error: str | None = None) -> HandsStatus:
    return HandsStatus(enabled=enabled, hands=tuple(make_hand(center=(150 + 300 * i, 240)) for i in range(count)), error=error)


def recognition_tiles(recognition: RecognitionStatus, settings: Settings | None = None, voice_available: bool = True):
    snapshot = make_snapshot(recognition=recognition)
    return {t.label: t for t in build_recognition_tiles(snapshot, settings or Settings(), voice_available)}


def object_status(label: str = "cell phone", assoc: Association = Association.HELD, conf: float = 0.85, hands: int = 1, **kw):
    obj = RecognizedObject(label, conf, (10, 10, 90, 90), assoc, kw.pop("evidence", "3 fingertips inside the object"), confirmed=True)
    return RecognitionStatus(objects_enabled=True, hands=hands_status(hands), objects=(obj, *kw.pop("others", ())), primary=obj, **kw)


class TestRecognitionTiles:
    LABELS = ["Hand detection", "Hands detected", "Detected object", "Object confidence", "Hand-object link", "Voice assistant"]

    def test_six_tiles_in_a_fixed_order_matching_the_section_spec(self) -> None:
        tiles = build_recognition_tiles(make_snapshot(), Settings(), True)
        assert [t.label for t in tiles] == self.LABELS

    def test_an_empty_hand_is_a_hand_and_no_object(self) -> None:
        tiles = recognition_tiles(RecognitionStatus(objects_enabled=True, hands=hands_status(1)))
        assert (tiles["Hand detection"].value, tiles["Hands detected"].value) == ("Hand detected", "1")
        assert (tiles["Detected object"].value, tiles["Object confidence"].value) == ("None", "n/a")
        assert tiles["Hand-object link"].value == "n/a"

    def test_no_hand_in_view(self) -> None:
        tiles = recognition_tiles(RecognitionStatus(objects_enabled=True, hands=hands_status(0)))
        assert (tiles["Hand detection"].value, tiles["Hands detected"].value) == ("No hand in view", "0")

    def test_two_hands(self) -> None:
        tiles = recognition_tiles(RecognitionStatus(objects_enabled=True, hands=hands_status(2)))
        assert tiles["Hands detected"].value == "2"

    def test_a_held_phone(self) -> None:
        tiles = recognition_tiles(object_status("cell phone", Association.HELD, 0.85))
        assert tiles["Detected object"].value == "Mobile Phone" and tiles["Detected object"].color == "green"
        assert tiles["Object confidence"].value == "85%"
        assert (tiles["Hand-object link"].value, tiles["Hand-object link"].color) == ("Holding", "green")
        assert "fingertips" in tiles["Hand-object link"].detail

    def test_the_other_association_levels_use_their_own_wording(self) -> None:
        near = recognition_tiles(object_status("cup", Association.NEAR))["Hand-object link"]
        alone = recognition_tiles(object_status("cup", Association.NONE))["Hand-object link"]
        assert (near.value, near.color) == ("Near your hand", "orange")
        assert (alone.value, alone.color) == ("Not near a hand", "blue")

    def test_an_unknown_object_never_shows_a_guessed_name(self) -> None:
        tile = recognition_tiles(object_status(UNKNOWN_LABEL, Association.HELD, 0.31))["Detected object"]
        assert tile.value == "Unknown Object" and tile.color == "orange"
        assert "name not shown" in tile.detail

    def test_a_low_confidence_value_is_orange_a_high_one_green(self) -> None:
        assert recognition_tiles(object_status(conf=0.50))["Object confidence"].color == "orange"
        assert recognition_tiles(object_status(conf=0.90))["Object confidence"].color == "green"

    def test_extra_objects_are_counted_not_listed(self) -> None:
        other = RecognizedObject("book", 0.7, (0, 0, 5, 5), Association.NONE, "", confirmed=True)
        assert "+1 more" in recognition_tiles(object_status(others=(other,)))["Detected object"].detail

    def test_an_object_that_is_still_being_confirmed_says_so(self) -> None:
        candidate = RecognizedObject("cup", 0.6, (0, 0, 5, 5), Association.NONE, "", confirmed=False)
        tile = recognition_tiles(RecognitionStatus(objects_enabled=True, hands=hands_status(1), candidates=(candidate,)))["Detected object"]
        assert tile.value == "Checking..." and "cup" in tile.detail

    def test_switched_off_features_are_reported_as_off(self) -> None:
        settings = Settings().updated("hands", enabled=False).updated("objects", enabled=False)
        tiles = recognition_tiles(RecognitionStatus(), settings)
        assert tiles["Hand detection"].value == "Off" and tiles["Hands detected"].value == "0"
        assert tiles["Detected object"].value == "Off" and tiles["Hand-object link"].value == "n/a"

    def test_a_failed_stage_shows_why(self) -> None:
        broken_hands = RecognitionStatus(objects_enabled=True, hands=hands_status(0, enabled=False, error="model missing"))
        assert recognition_tiles(broken_hands)["Hand detection"].value == "Unavailable"
        assert "model missing" in recognition_tiles(broken_hands)["Hand detection"].detail
        broken_objects = RecognitionStatus(error="YOLO crashed")
        tile = recognition_tiles(broken_objects)["Detected object"]
        assert tile.value == "Unavailable" and "YOLO crashed" in tile.detail

    @pytest.mark.parametrize(
        "voice_on, voice_available, value, color",
        [(True, True, "ON", "green"), (False, True, "OFF", "gray"), (True, False, "ON (no speech engine)", "orange"), (False, False, "OFF", "gray")],
    )
    def test_the_voice_assistant_tile(self, voice_on: bool, voice_available: bool, value: str, color: str) -> None:
        settings = Settings().updated("assistant", voice_enabled=voice_on)
        tile = recognition_tiles(RecognitionStatus(), settings, voice_available)["Voice assistant"]
        assert (tile.value, tile.color) == (value, color)

    def test_the_cooldown_is_shown(self) -> None:
        settings = Settings().updated("assistant", cooldown_seconds=8.0)
        assert "8 s cool-down" in recognition_tiles(RecognitionStatus(), settings)["Voice assistant"].detail

    def test_every_tile_has_text_so_colour_is_never_the_only_signal(self) -> None:
        for recognition in (RecognitionStatus(), object_status(), object_status(UNKNOWN_LABEL, conf=0.3), RecognitionStatus(error="x")):
            for tile in recognition_tiles(recognition).values():
                assert tile.value.strip() and tile.detail.strip(), tile


class TestAnnouncementLine:
    def record(self, at: float = 100.0) -> AnnouncementRecord:
        return AnnouncementRecord("You are holding a book.", "book", Association.HELD, at)

    def test_the_last_announcement_and_how_long_ago(self) -> None:
        line = announcement_line(self.record(100.0), Settings(), True, now=107.4)
        assert "You are holding a book." in line and "7 s ago" in line

    def test_never_negative_if_the_clocks_disagree(self) -> None:
        assert "0 s ago" in announcement_line(self.record(100.0), Settings(), True, now=90.0)

    def test_nothing_announced_yet(self) -> None:
        assert "Nothing announced yet" in announcement_line(None, Settings(), True, now=1.0)

    def test_the_reason_for_silence_is_given(self) -> None:
        off = Settings().updated("assistant", voice_enabled=False)
        assert "Voice assistant is off" in announcement_line(None, off, True, now=1.0)
        assert "No speech engine" in announcement_line(None, Settings(), False, now=1.0)


class TestSessionViews:
    def test_time_by_state_rows_follow_chart_order_and_fill_gaps(self) -> None:
        rows = time_by_state_rows(make_stats())
        assert [r["State"] for r in rows] == ["Focused", "Distracted", "Drowsy", "Phone Detected", "No Face"]
        assert [r["Seconds"] for r in rows] == [90, 20, 0, 10, 0]

    def test_time_by_state_rows_for_empty_stats(self) -> None:
        assert [r["Seconds"] for r in time_by_state_rows(SessionStats())] == [0, 0, 0, 0, 0]

    def test_event_lines_describe_both_kinds(self) -> None:
        lost = event_line(SessionEvent(75.0, "distraction", "PHONE DETECTED"))
        back = event_line(SessionEvent(95.0, "recovered", "FOCUSED", "after 20s"))
        assert "01:15" in lost and "focus lost" in lost and "Phone Detected" in lost
        assert "01:35" in back and "back to focused after 20s" in back

    def test_recent_events_are_newest_first_and_limited(self) -> None:
        lines = recent_event_lines(make_stats())
        assert "01:40" in lines[0] and "00:30" in lines[-1]
        assert len(recent_event_lines(make_stats(), limit=2)) == 2
        assert "01:40" in recent_event_lines(make_stats(), limit=1)[0]

    def test_breakdown_orders_by_count(self) -> None:
        stats = SessionStats(events_by_state={"DISTRACTED": 1, "DROWSY": 3})
        assert distraction_breakdown(stats) == "3 drowsy, 1 distracted"
        assert distraction_breakdown(SessionStats()) == ""


class TestControls:
    def test_defaults_round_trip_to_identical_settings(self) -> None:
        base = Settings()
        assert settings_from_controls(base, controls_from_settings(base)) == base

    def test_every_control_maps_to_a_real_settings_field(self) -> None:
        base = Settings()
        for key, (section, field_name) in CONTROL_FIELDS.items():
            assert hasattr(getattr(base, section), field_name), key

    def test_every_slider_is_a_control_and_defaults_are_inside_the_range(self) -> None:
        values = controls_from_settings(Settings())
        raw = {key: getattr(getattr(Settings(), s), f) for key, (s, f) in CONTROL_FIELDS.items()}
        for spec in SLIDERS:
            assert spec.key in CONTROL_FIELDS
            assert spec.minimum < spec.maximum and spec.step > 0
            assert spec.minimum <= raw[spec.key] <= spec.maximum, f"default of {spec.key} is outside its slider"
            assert values[spec.key] == raw[spec.key], f"{spec.key} was altered by clamping"

    def test_out_of_range_values_are_clamped_for_the_widgets(self) -> None:
        base = Settings().updated("eyes", ear_threshold=0.40).updated("attention", yaw_threshold_deg=80.0)
        values = controls_from_settings(base)
        assert values["ear_threshold"] == 0.35
        assert values["yaw_threshold_deg"] == 60.0

    def test_integer_slider_gets_an_int_and_float_sliders_get_floats(self) -> None:
        values = controls_from_settings(Settings())
        assert isinstance(values["phone_confirm"], int)
        for key in (
            "ear_threshold",
            "yaw_threshold_deg",
            "alert_cooldown_s",
            "look_away_s",
            "object_confidence",
            "object_interval_s",
            "assistant_cooldown_s",
        ):
            assert isinstance(values[key], float), key

    def test_the_recognition_controls_exist_and_land_in_their_sections(self) -> None:
        base = Settings()
        values = controls_from_settings(base)
        assert {"hands_enabled", "objects_enabled", "assistant_voice_enabled"} <= set(values)
        changed = settings_from_controls(
            base,
            values
            | {
                "hands_enabled": False,
                "objects_enabled": False,
                "assistant_voice_enabled": False,
                "object_confidence": 0.6,
                "object_interval_s": 0.8,
                "assistant_cooldown_s": 12.0,
            },
        )
        assert changed.hands.enabled is False and changed.objects.enabled is False
        assert changed.assistant.voice_enabled is False and changed.assistant.cooldown_seconds == 12.0
        assert changed.objects.known_confidence == 0.6 and changed.objects.inference_interval_seconds == 0.8
        assert changed.alerts == base.alerts, "the focus-alert settings are a separate switch"

    def test_the_default_cooldown_is_the_specified_five_seconds(self) -> None:
        assert controls_from_settings(Settings())["assistant_cooldown_s"] == 5.0

    def test_changes_land_in_the_right_sections(self) -> None:
        base = Settings()
        values = controls_from_settings(base) | {
            "ear_threshold": 0.18,
            "phone_enabled": False,
            "voice_enabled": False,
            "camera_index": 2,
            "look_away_s": 4.0,
            "phone_confidence": 0.6,
        }
        result = settings_from_controls(base, values)
        assert result.eyes.ear_threshold == 0.18
        assert result.phone.enabled is False and result.phone.confidence == 0.6
        assert result.alerts.enabled is False
        assert result.camera.index == 2
        assert result.attention.look_away_seconds == 4.0
        # untouched fields keep their values
        assert result.eyes.prolonged_closure_seconds == base.eyes.prolonged_closure_seconds
        assert result.face == base.face

    def test_invalid_combination_raises_config_error(self) -> None:
        base = Settings()
        values = controls_from_settings(base) | {"prolonged_closure_s": 0.2}  # shorter than a blink
        with pytest.raises(ConfigError):
            settings_from_controls(base, values)

    def test_base_settings_are_not_mutated(self) -> None:
        base = Settings()
        settings_from_controls(base, controls_from_settings(base) | {"ear_threshold": 0.15})
        assert base.eyes.ear_threshold == 0.21

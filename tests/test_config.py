"""Unit tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.utils.config import (
    ConfigError,
    Settings,
    load_settings,
    parse_env_file,
    resolve_path,
)


def test_defaults_are_valid() -> None:
    settings = Settings()
    assert 0 < settings.eyes.ear_threshold < 0.5
    assert settings.eyes.prolonged_closure_seconds > settings.eyes.blink_max_seconds
    assert settings.phone.model_name == "yolov8n.pt"


def test_environment_overrides_use_the_right_types() -> None:
    env = {
        "EYES_EAR_THRESHOLD": "0.19",  # float
        "CAMERA_INDEX": "2",  # int
        "ALERTS_ENABLED": "false",  # bool
        "PHONE_MODEL_NAME": "yolov8s.pt",  # str
    }
    settings = load_settings(env_file=None, environ=env)
    assert settings.eyes.ear_threshold == pytest.approx(0.19)
    assert settings.camera.index == 2 and isinstance(settings.camera.index, int)
    assert settings.alerts.enabled is False
    assert settings.phone.model_name == "yolov8s.pt"


@pytest.mark.parametrize("text, expected", [("1", True), ("YES", True), ("on", True), ("0", False), ("No", False), ("OFF", False)])
def test_boolean_spellings(text: str, expected: bool) -> None:
    assert load_settings(env_file=None, environ={"PHONE_ENABLED": text}).phone.enabled is expected


def test_garbage_values_raise_a_helpful_error() -> None:
    with pytest.raises(ConfigError, match="EYES_EAR_THRESHOLD"):
        load_settings(env_file=None, environ={"EYES_EAR_THRESHOLD": "banana"})
    with pytest.raises(ConfigError, match="PHONE_ENABLED"):
        load_settings(env_file=None, environ={"PHONE_ENABLED": "maybe"})


def test_out_of_range_values_are_rejected() -> None:
    with pytest.raises(ConfigError, match="EYES_EAR_THRESHOLD"):
        load_settings(env_file=None, environ={"EYES_EAR_THRESHOLD": "0.9"})
    with pytest.raises(ConfigError, match="ALERTS_VOLUME"):
        load_settings(env_file=None, environ={"ALERTS_VOLUME": "7"})


def test_cross_field_rule_prolonged_closure_must_exceed_blink() -> None:
    with pytest.raises(ConfigError, match="PROLONGED"):
        load_settings(env_file=None, environ={"EYES_BLINK_MAX_SECONDS": "2.0", "EYES_PROLONGED_CLOSURE_SECONDS": "1.0"})


def test_env_file_parsing(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# a comment\n\nEYES_EAR_THRESHOLD=0.18  # inline comment\nPHONE_MODEL_NAME=\"yolov8s.pt\"\nCAMERA_INDEX='1'\n",
        encoding="utf-8",
    )
    values = parse_env_file(env_file)
    assert values == {"EYES_EAR_THRESHOLD": "0.18", "PHONE_MODEL_NAME": "yolov8s.pt", "CAMERA_INDEX": "1"}
    settings = load_settings(env_file=env_file, environ={})
    assert settings.eyes.ear_threshold == pytest.approx(0.18)
    assert settings.camera.index == 1


def test_real_environment_beats_the_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("EYES_EAR_THRESHOLD=0.18\n", encoding="utf-8")
    settings = load_settings(env_file=env_file, environ={"EYES_EAR_THRESHOLD": "0.25"})
    assert settings.eyes.ear_threshold == pytest.approx(0.25)


def test_missing_env_file_is_fine(tmp_path: Path) -> None:
    assert load_settings(env_file=tmp_path / "nope.env", environ={}) == Settings()


def test_malformed_env_line_is_reported_with_its_line_number(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GOOD=1\nthis is not valid\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"\.env:2"):
        parse_env_file(env_file)


def test_updated_returns_a_validated_copy_and_leaves_the_original_alone() -> None:
    original = Settings()
    changed = original.updated("eyes", ear_threshold=0.18)
    assert changed.eyes.ear_threshold == pytest.approx(0.18)
    assert original.eyes.ear_threshold != pytest.approx(0.18)
    with pytest.raises(ConfigError):
        original.updated("eyes", ear_threshold=5.0)
    with pytest.raises(ConfigError, match="Unknown"):
        original.updated("nonsense", x=1)
    with pytest.raises(ConfigError, match="Invalid field"):
        original.updated("eyes", not_a_field=1)


def test_settings_are_immutable() -> None:
    settings = Settings()
    with pytest.raises(Exception):
        settings.eyes.ear_threshold = 0.1  # type: ignore[misc]


# --------------------------------------------------------------------------- #
# Hand & object recognition settings
# --------------------------------------------------------------------------- #
def test_recognition_defaults_match_the_spec() -> None:
    settings = Settings()
    assert settings.camera.auto_start is True  # "the camera starts automatically"
    assert settings.hands.enabled and settings.hands.max_hands == 2
    assert settings.hands.model_path.endswith("hand_landmarker.task")
    assert settings.objects.enabled and settings.objects.inference_interval_seconds > 0  # YOLO is not run on every frame
    assert settings.objects.candidate_confidence < settings.objects.known_confidence
    assert settings.assistant.voice_enabled and settings.assistant.cooldown_seconds == 5.0  # the 5 s cool-down
    assert settings.assistant.repeat_after_seconds == 0.0  # once per appearance, never continuously


def test_the_default_object_list_names_the_requested_objects() -> None:
    classes = {name.strip() for name in Settings().objects.classes.split(",")}
    assert {"cell phone", "bottle", "book", "cup", "laptop", "keyboard", "mouse", "remote"} <= classes
    assert "person" not in classes


def test_recognition_environment_overrides() -> None:
    env = {
        "CAMERA_AUTO_START": "false",
        "HANDS_MAX_HANDS": "1",
        "HANDS_FRAME_INTERVAL": "2",
        "OBJECTS_CLASSES": "cup, book",
        "OBJECTS_INFERENCE_INTERVAL_SECONDS": "0.5",
        "ASSISTANT_COOLDOWN_SECONDS": "12",
        "ASSISTANT_VOICE_ENABLED": "off",
    }
    settings = load_settings(env_file=None, environ=env)
    assert settings.camera.auto_start is False
    assert (settings.hands.max_hands, settings.hands.frame_interval) == (1, 2)
    assert settings.objects.classes == "cup, book" and settings.objects.inference_interval_seconds == 0.5
    assert settings.assistant.cooldown_seconds == 12.0 and settings.assistant.voice_enabled is False


@pytest.mark.parametrize(
    "env, name",
    [
        ({"HANDS_MAX_HANDS": "3"}, "HANDS_MAX_HANDS"),
        ({"HANDS_MAX_HANDS": "0"}, "HANDS_MAX_HANDS"),
        ({"HANDS_FRAME_INTERVAL": "0"}, "HANDS_FRAME_INTERVAL"),
        ({"HANDS_MIN_DETECTION_CONFIDENCE": "0"}, "HANDS_MIN_DETECTION_CONFIDENCE"),
        ({"OBJECTS_KNOWN_CONFIDENCE": "1.5"}, "OBJECTS_KNOWN_CONFIDENCE"),
        ({"OBJECTS_CANDIDATE_CONFIDENCE": "0.9"}, "OBJECTS_CANDIDATE_CONFIDENCE"),  # may not exceed the name threshold
        ({"OBJECTS_INFERENCE_INTERVAL_SECONDS": "-1"}, "OBJECTS_INFERENCE_INTERVAL_SECONDS"),
        ({"OBJECTS_CONFIRM_DETECTIONS": "0"}, "OBJECTS_CONFIRM_DETECTIONS"),
        ({"OBJECTS_HAND_MARGIN": "5"}, "OBJECTS_HAND_MARGIN"),
        ({"OBJECTS_HELD_MIN_FINGERTIPS": "6"}, "OBJECTS_HELD_MIN_FINGERTIPS"),
        ({"OBJECTS_CLASSES": "  "}, "OBJECTS_CLASSES"),
        ({"ASSISTANT_COOLDOWN_SECONDS": "-1"}, "ASSISTANT_COOLDOWN_SECONDS"),
        ({"ASSISTANT_MIN_GAP_SECONDS": "-1"}, "ASSISTANT_MIN_GAP_SECONDS"),
        ({"ASSISTANT_REPEAT_AFTER_SECONDS": "-1"}, "ASSISTANT_REPEAT_AFTER_SECONDS"),
        ({"ASSISTANT_USER_NAME": "x" * 61}, "ASSISTANT_USER_NAME"),
        ({"OBJECTS_SURE_CONFIDENCE": "0.3"}, "OBJECTS_SURE_CONFIDENCE"),  # may not be below the name threshold
        ({"ACTIVITY_JPEG_QUALITY": "5"}, "ACTIVITY_JPEG_QUALITY"),
        ({"ACTIVITY_MAX_IMAGES": "0"}, "ACTIVITY_MAX_IMAGES"),
        ({"ACTIVITY_CAPTURE_COOLDOWN_SECONDS": "-1"}, "ACTIVITY_CAPTURE_COOLDOWN_SECONDS"),
        ({"OPENVOCAB_MODEL": "  "}, "OPENVOCAB_MODEL"),
        ({"OPENVOCAB_INTERVAL_SECONDS": "-1"}, "OPENVOCAB_INTERVAL_SECONDS"),
        ({"OPENVOCAB_NAME_CONFIDENCE": "1.5"}, "OPENVOCAB_NAME_CONFIDENCE"),
        ({"OPENVOCAB_MARGIN": "-0.1"}, "OPENVOCAB_MARGIN"),
        ({"OPENVOCAB_CANDIDATE_CONFIDENCE": "0.9"}, "OPENVOCAB_CANDIDATE_CONFIDENCE"),  # may not exceed the name threshold
        ({"OPENVOCAB_SURE_CONFIDENCE": "0.3"}, "OPENVOCAB_SURE_CONFIDENCE"),  # may not be below the name threshold
        ({"OPENVOCAB_CONFIRM_RESULTS": "0"}, "OPENVOCAB_CONFIRM_RESULTS"),
        ({"OPENVOCAB_CLEAR_RESULTS": "0"}, "OPENVOCAB_CLEAR_RESULTS"),
        ({"OPENVOCAB_MAX_AGE_SECONDS": "0"}, "OPENVOCAB_MAX_AGE_SECONDS"),
        ({"OPENVOCAB_CROP_PADDING": "9"}, "OPENVOCAB_CROP_PADDING"),
        ({"OPENVOCAB_THREADS": "0"}, "OPENVOCAB_THREADS"),
    ],
)
def test_invalid_recognition_settings_are_rejected_with_the_setting_name(env: dict, name: str) -> None:
    with pytest.raises(ConfigError, match=name):
        load_settings(env_file=None, environ=env)


def test_a_zero_cooldown_is_allowed() -> None:
    assert Settings().updated("assistant", cooldown_seconds=0.0).assistant.cooldown_seconds == 0.0


def test_resolve_path_is_relative_to_the_project_root() -> None:
    assert resolve_path("models/x.pt").is_absolute()
    assert resolve_path("models/x.pt").parts[-2:] == ("models", "x.pt")
    absolute = Path.cwd().resolve()
    assert resolve_path(absolute) == absolute


def test_the_assistant_is_personal_and_the_gallery_is_private_by_default() -> None:
    s = Settings()
    assert s.assistant.user_name == "Abdul Sattar" and s.assistant.greet_first
    # Snapshots are a crop around hand and object, kept in a local folder; the whole frame is opt-in.
    assert s.activity.enabled and s.activity.only_in_hand and not s.activity.full_frame
    assert s.activity.folder == "activity"


def test_the_name_and_the_gallery_can_be_changed_from_the_environment() -> None:
    s = load_settings(
        env_file=None,
        environ={"ASSISTANT_USER_NAME": "Sam", "ACTIVITY_ENABLED": "false", "ACTIVITY_FULL_FRAME": "true", "ACTIVITY_MAX_IMAGES": "20"},
    )
    assert s.assistant.user_name == "Sam"
    assert not s.activity.enabled and s.activity.full_frame and s.activity.max_images == 20


def test_open_vocabulary_recognition_is_on_by_default_and_every_value_can_be_overridden() -> None:
    assert Settings().openvocab.enabled and Settings().openvocab.auto_download
    s = load_settings(
        env_file=None,
        environ={
            "OPENVOCAB_ENABLED": "false",
            "OPENVOCAB_MODEL": "C:/models/owlvit",
            "OPENVOCAB_AUTO_DOWNLOAD": "false",
            "OPENVOCAB_EXTRA_LABELS": "stapler, lanyard",
            "OPENVOCAB_THREADS": "3",
        },
    )
    assert not s.openvocab.enabled and not s.openvocab.auto_download
    assert s.openvocab.model == "C:/models/owlvit" and s.openvocab.threads == 3
    assert s.openvocab.extra_labels == "stapler, lanyard"


def test_an_empty_name_means_no_name() -> None:
    assert Settings().updated("assistant", user_name="").assistant.user_name == ""


def test_every_section_of_the_settings_is_read_from_the_environment() -> None:
    """A section added to ``Settings`` must be read from ``.env`` / the environment too (one was once forgotten).

    A deliberately invalid value for one number or switch of each section is rejected only if the section is read.
    """
    from dataclasses import fields

    from src.utils.config import ConfigError, Settings, load_settings

    defaults = Settings()
    for section in fields(defaults):
        current = getattr(defaults, section.name)
        typed = [f for f in fields(current) if isinstance(getattr(current, f.name), (bool, int, float))]
        assert typed, f"section {section.name!r} has no number or switch to check with"
        key = f"{section.name}_{typed[0].name}".upper()
        with pytest.raises(ConfigError, match=key):
            load_settings(env_file=None, environ={key: "not-a-valid-value"})

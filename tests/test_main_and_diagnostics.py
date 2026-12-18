"""Command-line flags, live-window keys and the ``--check`` hand step (no camera, no models)."""

from __future__ import annotations

import numpy as np
import pytest

import main
from src.utils import diagnostics
from src.utils.config import Settings
from src.detection.hand_tracking import HandModelError
from tests.helpers import make_hand


def overrides(*argv: str) -> Settings:
    return main.apply_cli_overrides(Settings(), main.parse_args(list(argv)))


class TestCommandLine:
    def test_defaults_change_nothing(self) -> None:
        assert overrides() == Settings()

    def test_no_hands_and_no_objects(self) -> None:
        s = overrides("--no-hands", "--no-objects")
        assert s.hands.enabled is False and s.objects.enabled is False
        assert s.phone.enabled is True and s.alerts.enabled is True  # the original features are untouched

    def test_no_voice_silences_both_the_focus_alerts_and_the_assistant(self) -> None:
        s = overrides("--no-voice")
        assert s.alerts.enabled is False and s.assistant.voice_enabled is False

    def test_the_other_flags_still_work(self) -> None:
        s = overrides("--camera", "2", "--no-phone", "--no-landmarks")
        assert (s.camera.index, s.phone.enabled, s.face.draw_landmarks) == (2, False, False)

    def test_check_flags(self) -> None:
        args = main.parse_args(["--check", "--quiet-check"])
        assert args.check and args.quiet_check


class TestLiveWindowKeys:
    @pytest.mark.parametrize(
        "key, section, field",
        [
            ("v", "alerts", "enabled"),
            ("a", "assistant", "voice_enabled"),
            ("h", "hands", "enabled"),
            ("o", "objects", "enabled"),
            ("p", "phone", "enabled"),
            ("l", "face", "draw_landmarks"),
        ],
    )
    def test_each_key_flips_exactly_its_own_setting_and_back(self, key: str, section: str, field: str) -> None:
        start = Settings()
        once = main.toggled(start, ord(key))
        assert once is not None and getattr(getattr(once, section), field) is (not getattr(getattr(start, section), field))
        others = [s for s in ("alerts", "assistant", "hands", "objects", "phone", "face") if s != section]
        assert all(getattr(once, s) == getattr(start, s) for s in others)
        assert main.toggled(once, ord(key)) == start

    def test_the_assistant_key_does_not_touch_the_focus_alerts(self) -> None:
        assert main.toggled(Settings(), ord("a")).alerts.enabled is True

    @pytest.mark.parametrize("key", [ord("x"), ord("q"), 27, 255, -1])
    def test_other_keys_switch_nothing(self, key: int) -> None:
        assert main.toggled(Settings(), key) is None

    def test_the_documented_keys_match_the_implementation(self) -> None:
        text = main.__doc__ or ""
        for key in "vahopl":
            assert ord(key) in main.TOGGLE_KEYS
            assert f"{key} = " in text


# --------------------------------------------------------------------------- #
# python main.py --check : the hand-model step
# --------------------------------------------------------------------------- #
class FakeTracker:
    found_every_frame = False
    fail: Exception | None = None
    closed = 0

    def __init__(self, config) -> None:
        if FakeTracker.fail:
            raise FakeTracker.fail
        FakeTracker.closed = 0

    def detect(self, frame, timestamp):
        return (make_hand(),) if FakeTracker.found_every_frame else ()

    def close(self) -> None:
        FakeTracker.closed += 1


@pytest.fixture
def fake_tracker(monkeypatch: pytest.MonkeyPatch):
    FakeTracker.found_every_frame, FakeTracker.fail = False, None
    monkeypatch.setattr("src.detection.hand_tracking.HandTracker", FakeTracker)
    return FakeTracker


class TestHandCheck:
    FRAMES = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(5)]

    def test_a_missing_model_is_a_clear_failure(self, fake_tracker) -> None:
        fake_tracker.fail = HandModelError("could not download the hand model (offline)")
        result = diagnostics._check_hands(Settings(), self.FRAMES)
        assert result.status == diagnostics.FAIL and "offline" in result.detail

    def test_it_reports_load_time_speed_and_how_many_frames_had_a_hand(self, fake_tracker) -> None:
        fake_tracker.found_every_frame = True
        result = diagnostics._check_hands(Settings(), self.FRAMES)
        assert result.status == diagnostics.PASS and result.name == "Hand model (MediaPipe)"
        assert "hand found in 5/5" in result.detail and "ms/frame" in result.detail
        assert fake_tracker.closed == 1, "the tracker must be released"

    def test_no_hand_in_front_of_the_camera_is_not_a_failure(self, fake_tracker) -> None:
        result = diagnostics._check_hands(Settings(), self.FRAMES)
        assert result.status == diagnostics.PASS and "hand found in 0/5" in result.detail

    def test_without_camera_frames_it_only_checks_loading(self, fake_tracker) -> None:
        result = diagnostics._check_hands(Settings(), [])
        assert result.status == diagnostics.PASS and "no camera frames" in result.detail

    def test_the_step_runs_between_the_face_and_phone_checks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        names = ("camera", "face", "hands", "phone")
        for name in names:
            monkeypatch.setattr(diagnostics, f"_check_{name}", lambda *a, _n=name: diagnostics.CheckResult(_n, diagnostics.PASS, ""))
        monkeypatch.setattr(diagnostics, "_check_voice", lambda *a: diagnostics.CheckResult("voice", diagnostics.PASS, ""))
        monkeypatch.setattr(diagnostics, "_check_environment", lambda: [])
        results = diagnostics.run_diagnostics(Settings(), speak=False)
        assert [r.name for r in results] == ["camera", "face", "hands", "phone", "voice"]

    def test_a_crashing_check_cannot_hide_the_others(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def boom(*_a):
            raise RuntimeError("driver crashed")

        monkeypatch.setattr(diagnostics, "_check_environment", lambda: [])
        monkeypatch.setattr(diagnostics, "_check_camera", boom)
        for name in ("face", "hands", "phone", "voice"):
            monkeypatch.setattr(diagnostics, f"_check_{name}", lambda *a, _n=name: diagnostics.CheckResult(_n, diagnostics.PASS, ""))
        results = diagnostics.run_diagnostics(Settings(), speak=False)
        assert [r.name for r in results] == ["Unexpected error", "face", "hands", "phone", "voice"]
        assert diagnostics.exit_code(results) == 1

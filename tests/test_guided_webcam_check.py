"""Logic tests for the guided webcam script itself: its pass/fail rules and its recording plumbing.

These do NOT replace running the script with a camera.  They check that the script judges
*observations* correctly (synthetic ones, built here) and that its loop attributes announcements to
the right phase, so that a real run reports what really happened.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from src.alerts.announcer import AnnouncementRecord
from src.core.recognition import RecognitionStatus, RecognizedObject
from src.detection.hand_object import Association
from src.utils.config import Settings
from tests.manual import guided_webcam_check as g

PHONE, BOTTLE, BOOK, CUP = "cell phone", "bottle", "book", "cup"


# --------------------------------------------------------------------------- #
# Builders for synthetic observations
# --------------------------------------------------------------------------- #
def frames(seconds: float, *, hands: int = 1, label: str | None = None, assoc: str | None = None, start: float = 0.0, dt: float = 0.1):
    return [g.Sample(start + i * dt, hands, label, assoc if label else None, 0.8 if label else 0.0) for i in range(round(seconds / dt))]


def phase(samples, *spoken: tuple[float, str], before: tuple[float, str] | None = None) -> g.PhaseResult:
    return g.PhaseResult(
        samples=list(samples),
        spoken=[g.Spoken(t, text) for t, text in spoken],
        spoken_before=[g.Spoken(*before)] if before else [],
    )


HOLD_PHONE = g.holding_sentence(PHONE)
HOLD_BOTTLE = g.holding_sentence(BOTTLE)


class TestSentences:
    def test_the_expected_sentences_use_the_spoken_names(self) -> None:
        assert HOLD_PHONE == "You are holding a mobile phone."
        assert g.holding_sentence(BOOK) == "You are holding a book."

    def test_friendly_names_map_to_coco_classes(self) -> None:
        assert g.coco_label("phone") == "cell phone" and g.coco_label(" Bottle ") == "bottle" and g.coco_label("scissors") == "scissors"


class TestEmptyHand:
    def test_pass(self) -> None:
        assert g.evaluate_empty_hand([phase(frames(8, hands=1))]).status == g.PASS

    def test_no_hand_means_the_setup_was_wrong_not_that_the_feature_failed(self) -> None:
        assert g.evaluate_empty_hand([phase(frames(8, hands=0))]).status == g.INCONCLUSIVE

    def test_speaking_over_an_empty_hand_fails(self) -> None:
        verdict = g.evaluate_empty_hand([phase(frames(8), (2.0, "I detected a cup."))])
        assert verdict.status == g.FAIL and "spoke" in verdict.summary

    def test_an_object_reported_in_an_empty_hand_fails(self) -> None:
        verdict = g.evaluate_empty_hand([phase(frames(8, label=CUP, assoc="near"))])
        assert verdict.status == g.FAIL and "empty" in verdict.summary

    def test_an_object_already_in_view_before_recording_is_inconclusive(self) -> None:
        verdict = g.evaluate_empty_hand([phase(frames(8), before=(-1.0, "I detected a cup."))])
        assert verdict.status == g.INCONCLUSIVE and "before recording" in verdict.summary


class TestHold:
    evaluate = staticmethod(g.evaluate_hold(PHONE))

    def test_pass(self) -> None:
        verdict = self.evaluate([phase(frames(8, label=PHONE, assoc="held"), (1.4, HOLD_PHONE))])
        assert verdict.status == g.PASS and "announced" in verdict.summary

    def test_a_near_then_held_upgrade_is_fine(self) -> None:
        verdict = self.evaluate([phase(frames(8, label=PHONE, assoc="held"), (0.9, "I detected a mobile phone near your hand."), (2.5, HOLD_PHONE))])
        assert verdict.status == g.PASS

    def test_not_recognised_at_all_fails_and_says_so(self) -> None:
        verdict = self.evaluate([phase(frames(8, label=None))])
        assert verdict.status == g.FAIL and "not recognised" in verdict.summary

    def test_recognised_but_only_near_fails_and_reports_the_numbers(self) -> None:
        verdict = self.evaluate([phase(frames(8, label=PHONE, assoc="near"), (1.0, "I detected a mobile phone near your hand."))])
        assert verdict.status == g.FAIL and "'held' in only 0%" in verdict.summary
        assert any("cell phone=near" in line for line in verdict.details)

    def test_held_but_the_sentence_never_spoken_fails(self) -> None:
        verdict = self.evaluate([phase(frames(8, label=PHONE, assoc="held"))])
        assert verdict.status == g.FAIL and "never spoken" in verdict.summary

    def test_speaking_over_and_over_fails(self) -> None:
        spoken = [(i * 1.5, HOLD_PHONE) for i in range(5)]
        assert self.evaluate([phase(frames(8, label=PHONE, assoc="held"), *spoken)]).status == g.FAIL

    def test_the_wrong_object_does_not_count(self) -> None:
        assert self.evaluate([phase(frames(8, label=CUP, assoc="held"), (1.0, g.holding_sentence(CUP)))]).status == g.FAIL

    def test_no_hand_is_inconclusive(self) -> None:
        assert self.evaluate([phase(frames(8, hands=0, label=PHONE, assoc="none"))]).status == g.INCONCLUSIVE

    def test_announced_before_recording_started_is_inconclusive(self) -> None:
        verdict = self.evaluate([phase(frames(8, label=PHONE, assoc="held"), before=(-2.0, HOLD_PHONE))])
        assert verdict.status == g.INCONCLUSIVE


class TestShowOnly:
    evaluate = staticmethod(g.evaluate_show_only(PHONE))

    def test_pass(self) -> None:
        verdict = self.evaluate([phase(frames(8, hands=0, label=PHONE, assoc="none"), (1.2, "I detected a mobile phone."))])
        assert verdict.status == g.PASS and "never called held" in verdict.summary

    def test_claiming_to_hold_an_untouched_object_fails(self) -> None:
        verdict = self.evaluate([phase(frames(8, label=PHONE, assoc="none"), (1.0, HOLD_PHONE))])
        assert verdict.status == g.FAIL and "claimed" in verdict.summary

    def test_judging_it_held_fails_even_if_silent(self) -> None:
        assert self.evaluate([phase(frames(8, label=PHONE, assoc="held"))]).status == g.FAIL

    def test_not_recognised_fails(self) -> None:
        assert self.evaluate([phase(frames(8, hands=0))]).status == g.FAIL

    def test_recognised_but_not_announced_fails(self) -> None:
        assert self.evaluate([phase(frames(8, hands=0, label=PHONE, assoc="none"))]).status == g.FAIL


class TestChange:
    evaluate = staticmethod(g.evaluate_change(PHONE, BOTTLE))

    def test_pass(self) -> None:
        a = phase(frames(7, label=PHONE, assoc="held"), (1.3, HOLD_PHONE))
        b = phase(frames(8, label=BOTTLE, assoc="held"), (1.8, HOLD_BOTTLE))
        verdict = self.evaluate([a, b])
        assert verdict.status == g.PASS and "1.8s" in verdict.summary

    def test_second_object_never_announced_fails(self) -> None:
        a = phase(frames(7, label=PHONE, assoc="held"), (1.3, HOLD_PHONE))
        assert self.evaluate([a, phase(frames(8, label=BOTTLE, assoc="held"))]).status == g.FAIL

    def test_a_late_announcement_fails(self) -> None:
        a = phase(frames(7, label=PHONE, assoc="held"), (1.3, HOLD_PHONE))
        b = phase(frames(8, label=BOTTLE, assoc="held"), (6.5, HOLD_BOTTLE))
        assert self.evaluate([a, b]).status == g.FAIL

    def test_first_object_not_announced_fails(self) -> None:
        b = phase(frames(8, label=BOTTLE, assoc="held"), (1.8, HOLD_BOTTLE))
        assert self.evaluate([phase(frames(7, label=PHONE, assoc="held")), b]).status == g.FAIL


def shows(*starts: float, length: float = 1.5, total: float = 16.0, label: str = PHONE):
    """Frames in which ``label`` is visible for ``length`` s from each start time and absent otherwise."""
    out = []
    for i in range(round(total / 0.1)):
        t = i * 0.1
        visible = any(s <= t < s + length for s in starts)
        out.append(g.Sample(t, 1, label if visible else None, "held" if visible else None, 0.8 if visible else 0.0))
    return out


class TestCooldown:
    evaluate = staticmethod(g.evaluate_cooldown(PHONE, 5.0))

    def test_pass_when_repeats_were_suppressed(self) -> None:
        verdict = self.evaluate([phase(shows(0, 3, 6, 9, 12), (0.8, HOLD_PHONE), (6.0, HOLD_PHONE), (12.0, HOLD_PHONE))])
        assert verdict.status == g.PASS and "shortest repeat gap 5.2s" in verdict.summary  # 0.8 s -> 6.0 s -> 12.0 s

    def test_repeating_inside_the_cooldown_fails(self) -> None:
        verdict = self.evaluate([phase(shows(0, 3, 6, 9), (0.8, HOLD_PHONE), (3.8, HOLD_PHONE))])
        assert verdict.status == g.FAIL and "3.0s" in verdict.summary

    def test_too_few_appearances_is_inconclusive(self) -> None:
        assert self.evaluate([phase(shows(0, 8), (0.8, HOLD_PHONE))]).status == g.INCONCLUSIVE

    def test_a_cooldown_that_was_never_put_to_the_test_is_inconclusive(self) -> None:
        # three appearances, each more than 5 s after the previous announcement: nothing had to be suppressed
        verdict = self.evaluate([phase(shows(0, 6, 12, total=16), (0.8, HOLD_PHONE), (6.8, HOLD_PHONE), (12.8, HOLD_PHONE))])
        assert verdict.status == g.INCONCLUSIVE and "not tested" in verdict.summary

    def test_never_announcing_fails(self) -> None:
        assert self.evaluate([phase(shows(0, 3, 6, 9))]).status == g.FAIL

    def test_appearance_counting(self) -> None:
        assert g.appearances(shows(0, 3, 6), PHONE) == pytest.approx([0.0, 3.0, 6.0])
        assert g.appearances(shows(0, 3, 6, label=CUP), PHONE) == []


class TestVoiceSwitch:
    evaluate = staticmethod(g.evaluate_voice_switch(PHONE, BOTTLE))

    def phases(self, off_spoken=(), back_spoken=((2.0, HOLD_BOTTLE),), off_label: str | None = BOTTLE):
        on = phase(frames(7, label=PHONE, assoc="held"), (1.3, HOLD_PHONE))
        off = phase(frames(8, label=off_label, assoc="held"), *off_spoken)
        back = phase(frames(8, label=BOTTLE, assoc="held"), *back_spoken)
        return [on, off, back]

    def test_pass(self) -> None:
        assert self.evaluate(self.phases()).status == g.PASS

    def test_speaking_while_off_fails(self) -> None:
        verdict = self.evaluate(self.phases(off_spoken=((2.0, HOLD_BOTTLE),)))
        assert verdict.status == g.FAIL and "while the voice was OFF" in verdict.summary

    def test_silent_after_switching_back_on_fails(self) -> None:
        assert self.evaluate(self.phases(back_spoken=())).status == g.FAIL

    def test_silence_proves_nothing_if_the_object_was_not_recognised_meanwhile(self) -> None:
        assert self.evaluate(self.phases(off_label=None)).status == g.INCONCLUSIVE

    def test_never_spoke_with_the_voice_on_fails(self) -> None:
        a, b, c = self.phases()
        a.spoken.clear()
        assert self.evaluate([a, b, c]).status == g.FAIL


class TestScenarioList:
    scenarios = g.build_scenarios(8.0, PHONE, (PHONE, BOTTLE), 5.0)

    def test_the_eight_scenarios_of_the_spec_in_order(self) -> None:
        assert [s.number for s in self.scenarios] == list(range(1, 9))
        assert [s.name for s in self.scenarios] == [
            "Empty hand",
            "Hold a mobile phone",
            "Hold a water bottle",
            "Hold a book",
            "Object shown, not held",
            "Change objects",
            "Voice cool-down",
            "Voice OFF / ON",
        ]

    def test_phase_counts_and_voice_switching(self) -> None:
        assert [len(s.phases) for s in self.scenarios] == [1, 1, 1, 1, 1, 2, 1, 3]
        assert [p.voice for p in self.scenarios[7].phases] == [True, False, True]

    def test_every_scenario_tells_the_user_what_to_do(self) -> None:
        for scenario in self.scenarios:
            assert all(len(p.instruction) > 20 and p.seconds >= 7 for p in scenario.phases), scenario.name

    def test_the_cooldown_scenario_runs_long_enough_to_test_a_five_second_cooldown(self) -> None:
        assert self.scenarios[6].phases[0].seconds >= 15


# --------------------------------------------------------------------------- #
# The recording loop, driven by a scripted stand-in for the pipeline
# --------------------------------------------------------------------------- #
class ScriptedPipeline:
    """Returns what ``script(elapsed)`` says, in the shape ``MonitoringPipeline.step`` returns."""

    def __init__(self, script) -> None:
        self.script, self.t0 = script, time.monotonic()
        self.applied: list[Settings] = []

    def step(self):
        time.sleep(0.004)
        status, announcement = self.script(time.monotonic() - self.t0)
        return SimpleNamespace(frame=np.zeros((120, 160, 3), dtype=np.uint8), snapshot=SimpleNamespace(recognition=status), last_announcement=announcement)

    def apply_settings(self, settings: Settings) -> None:
        self.applied.append(settings)


def status_with(label: str | None, assoc: Association = Association.HELD, hands: int = 1) -> RecognitionStatus:
    from src.core.recognition import HandsStatus
    from tests.helpers import make_hand

    obj = RecognizedObject(label, 0.8, (0, 0, 9, 9), assoc, "", confirmed=True) if label else None
    return RecognitionStatus(
        objects_enabled=True,
        hands=HandsStatus(enabled=True, hands=tuple(make_hand() for _ in range(hands))),
        objects=(obj,) if obj else (),
        primary=obj,
    )


@pytest.fixture
def keyboard(monkeypatch: pytest.MonkeyPatch):
    """Fake the OpenCV window: ``keys.next`` is what the user 'presses' (SPACE by default)."""
    keys = SimpleNamespace(next=ord(" "))
    monkeypatch.setattr(g.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(g.cv2, "waitKey", lambda *a: keys.next)
    monkeypatch.setattr(g.cv2, "getWindowProperty", lambda *a: 1.0)
    monkeypatch.setattr(g.Session, "COUNTDOWN_S", 0.15)
    return keys


def run_with(script, *phases: g.PhaseSpec):
    captured: list[g.PhaseResult] = []

    def evaluate(results):
        captured.extend(results)
        return g.Verdict(g.PASS, "captured")

    session = g.Session(Settings(), pipeline=ScriptedPipeline(script))
    verdict = session.run(g.Scenario(9, "scripted", tuple(phases), evaluate))
    return session, captured, verdict


class TestRecordingLoop:
    def test_samples_and_announcements_are_attributed_to_the_recorded_phase(self, keyboard) -> None:
        announcement = {}

        def script(t):
            if t > 0.3 and not announcement:  # after the 0.15 s countdown, inside the 0.5 s recording
                announcement["rec"] = AnnouncementRecord(HOLD_PHONE, PHONE, Association.HELD, time.monotonic())
            return status_with(PHONE), announcement.get("rec")

        _, results, verdict = run_with(script, g.PhaseSpec("hold", "Hold the phone in your hand.", 0.5, True))
        (phase_result,) = results
        assert verdict.status == g.PASS
        assert len(phase_result.samples) > 10 and all(s.label == PHONE and s.association == "held" and s.hands == 1 for s in phase_result.samples)
        assert [x.text for x in phase_result.spoken] == [HOLD_PHONE] and 0 <= phase_result.spoken[0].t <= 0.5
        assert phase_result.spoken_before == []

    def test_an_announcement_during_the_countdown_is_flagged_not_counted(self, keyboard) -> None:
        early = AnnouncementRecord(HOLD_PHONE, PHONE, Association.HELD, 0.0)
        _, results, _ = run_with(lambda t: (status_with(PHONE), early if t > 0.03 else None), g.PhaseSpec("hold", "Hold the phone in your hand.", 0.3, True))
        assert [x.text for x in results[0].spoken_before] == [HOLD_PHONE]
        assert results[0].spoken == []

    def test_an_old_announcement_is_not_reported_twice(self, keyboard) -> None:
        old = AnnouncementRecord(HOLD_PHONE, PHONE, Association.HELD, time.monotonic() - 10)
        session = g.Session(Settings(), pipeline=ScriptedPipeline(lambda t: (status_with(PHONE), old)))
        scenario = g.Scenario(9, "x", (g.PhaseSpec("a", "Hold the phone in your hand.", 0.3, True),) * 2, lambda results: g.Verdict(g.PASS, ""))
        captured: list[g.PhaseResult] = []
        scenario = g.Scenario(9, "x", scenario.phases, lambda results: captured.extend(results) or g.Verdict(g.PASS, ""))
        session.run(scenario)
        assert len(captured[0].spoken_before) == 1  # seen once (it is "new" to this session) ...
        assert captured[0].spoken == [] and captured[1].spoken == [] and captured[1].spoken_before == []  # ... and never again

    def test_the_voice_assistant_is_switched_at_the_start_of_each_phase_and_restored(self, keyboard) -> None:
        phases = (
            g.PhaseSpec("on", "Hold the first object.", 0.2, True),
            g.PhaseSpec("off", "Swap to the second.", 0.2, False),
            g.PhaseSpec("on", "Keep holding it.", 0.2, True),
        )
        session, _, _ = run_with(lambda t: (status_with(None), None), *phases)
        assert [s.assistant.voice_enabled for s in session.pipeline.applied] == [True, False, True, True]

    def test_s_skips_the_scenario(self, keyboard) -> None:
        keyboard.next = ord("s")
        with pytest.raises(g.Skip):
            run_with(lambda t: (status_with(None), None), g.PhaseSpec("x", "Hold something up.", 0.2, True))

    def test_q_quits(self, keyboard) -> None:
        keyboard.next = ord("q")
        with pytest.raises(g.Abort):
            run_with(lambda t: (status_with(None), None), g.PhaseSpec("x", "Hold something up.", 0.2, True))

    def test_closing_the_window_quits(self, keyboard, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(g.cv2, "getWindowProperty", lambda *a: 0.0)
        with pytest.raises(g.Abort):
            run_with(lambda t: (status_with(None), None), g.PhaseSpec("x", "Hold something up.", 0.2, True))


class TestCommandLine:
    def test_defaults(self) -> None:
        args = g.parse_args([])
        assert (args.only, args.seconds, args.show, args.swap, args.mute) == ("", 8.0, "phone", "phone,bottle", False)

    def test_a_bad_swap_is_refused_before_the_camera_opens(self, capsys: pytest.CaptureFixture) -> None:
        assert g.main(["--swap", "phone,phone"]) == 1
        assert "two different objects" in capsys.readouterr().err

    def test_the_banner_is_drawn_on_a_copy_and_never_saved(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = g.draw_banner(frame, "RECORDING", ["3.0 s left", "Hold the phone"], g.RED)
        assert out.any() and not frame.any(), "the camera frame itself must stay untouched"

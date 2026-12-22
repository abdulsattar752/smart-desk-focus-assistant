"""Logic tests for the ten-object webcam script: its pass/fail rules and its recording plumbing.

These do NOT replace running the script with a camera.  They check that the script judges *observations*
correctly (synthetic ones, built here), so that a real run reports what really happened.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from src.alerts.announcer import AnnouncementRecord
from src.core.recognition import HandsStatus, RecognitionStatus, RecognizedObject
from src.detection.hand_object import Association
from src.detection.object_catalog import UNKNOWN_LABEL
from src.detection.openvocab import model_labels
from src.detection.openvocab_client import OpenVocabInfo
from src.utils.config import Settings
from tests.helpers import make_hand
from tests.manual import ten_object_check as t

SPEC = {s.number: s for s in t.OBJECTS}
PHONE, BOTTLE, KEYBOARD, UNFAMILIAR = SPEC[1], SPEC[2], SPEC[6], SPEC[10]


def frames(seconds: float, *, label: str | None = None, assoc: str = "held", hands: int = 1, source: str = "yolo", uncertain: bool = False, dt: float = 0.1):
    return [
        t.ObjSample(i * dt, hands, label, assoc if label else None, 0.8 if label else 0.0, source if label else "", uncertain and bool(label))
        for i in range(round(seconds / dt))
    ]


def phase(samples, *said: tuple[float, str, str, bool], before: tuple[float, str, str, bool] | None = None) -> t.ObjPhase:
    return t.ObjPhase(
        samples=list(samples),
        said=[t.Said(*x) for x in said],
        said_before=[t.Said(*before)] if before else [],
        model_state="ready",
    )


def holding(label: str, uncertain: bool = False, at: float = 3.0):
    return (at, f"{'This appears to be' if uncertain else 'You are holding'} a {label}.", label, uncertain)


CANNOT = (4.0, "Abdul Sattar, I can see an object in your hand, but I cannot identify it confidently.", UNKNOWN_LABEL, False)


class TestTheTenObjects:
    def test_they_are_numbered_one_to_ten_and_only_the_last_is_unfamiliar(self) -> None:
        assert [o.number for o in t.OBJECTS] == list(range(1, 11))
        assert [o.number for o in t.OBJECTS if o.unfamiliar] == [10]
        assert all(o.accepted for o in t.OBJECTS if not o.unfamiliar)

    def test_every_accepted_name_is_a_name_one_of_the_recognisers_can_produce(self) -> None:
        coco = {"cell phone", "bottle", "cup", "wine glass", "book", "keyboard", "mouse", "remote"}
        vocabulary = set(model_labels()[0])
        for spec in t.OBJECTS:
            unknown = {name for name in spec.accepted if name not in coco and name not in vocabulary}
            assert not unknown, f"{spec.name}: {unknown} can never be reported, so this object could never pass"

    def test_each_object_tells_the_user_what_to_do(self) -> None:
        assert all(len(o.instruction) > 20 for o in t.OBJECTS)


class TestNamedObjects:
    def test_a_correct_confident_name_that_was_spoken_passes(self) -> None:
        v = t.evaluate(PHONE, phase(frames(10, label="cell phone"), holding("cell phone")))
        assert v.status == t.PASS and "named correctly" in v.summary and "with confidence" in v.summary

    def test_the_open_vocabulary_name_counts_as_much_as_yolos(self) -> None:
        v = t.evaluate(PHONE, phase(frames(10, label="mobile phone", source="openvocab"), holding("mobile phone")))
        assert v.status == t.PASS

    def test_a_correct_but_marked_guess_still_passes_and_says_so(self) -> None:
        v = t.evaluate(BOTTLE, phase(frames(10, label="water bottle", source="openvocab", uncertain=True), holding("water bottle", uncertain=True)))
        assert v.status == t.PASS and "marked guess" in v.summary

    def test_the_right_name_that_was_never_spoken_is_a_miss(self) -> None:
        v = t.evaluate(PHONE, phase(frames(10, label="cell phone")))
        assert v.status == t.MISS and "never spoken" in v.summary

    def test_an_honest_unknown_is_a_miss_not_a_pass_and_not_wrong(self) -> None:
        v = t.evaluate(PHONE, phase(frames(10, label=UNKNOWN_LABEL), CANNOT))
        assert v.status == t.MISS and "could not identify" in v.summary

    def test_nothing_reported_is_a_miss(self) -> None:
        v = t.evaluate(PHONE, phase(frames(10)))
        assert v.status == t.MISS and "nothing wrong was claimed" in v.summary

    def test_a_different_name_for_a_long_time_is_wrong(self) -> None:
        v = t.evaluate(PHONE, phase(frames(10, label="remote")))
        assert v.status == t.WRONG and "remote" in v.summary

    def test_a_different_name_spoken_as_fact_is_wrong_even_if_brief(self) -> None:
        samples = frames(4, label="cell phone") + frames(1, label="remote") + frames(5, label="cell phone")
        v = t.evaluate(PHONE, phase(samples, holding("remote"), holding("cell phone", at=6.0)))
        assert v.status == t.WRONG and "as a fact" in v.summary

    def test_a_different_name_spoken_only_as_a_guess_is_not_wrong(self) -> None:
        samples = frames(10, label="cell phone")
        v = t.evaluate(PHONE, phase(samples, holding("remote", uncertain=True, at=1.0), holding("cell phone", at=5.0)))
        assert v.status == t.PASS

    def test_a_keyboard_may_be_near_the_hand_but_a_phone_must_be_held(self) -> None:
        assert t.evaluate(KEYBOARD, phase(frames(10, label="keyboard", assoc="near"), holding("keyboard"))).status == t.PASS
        assert t.evaluate(PHONE, phase(frames(10, label="cell phone", assoc="near"), holding("cell phone"))).status == t.MISS

    def test_no_hand_is_inconclusive(self) -> None:
        v = t.evaluate(PHONE, phase(frames(10, label="cell phone", hands=0)))
        assert v.status == t.INCONCLUSIVE and "hand" in v.summary

    def test_speaking_before_recording_started_is_inconclusive(self) -> None:
        v = t.evaluate(PHONE, phase(frames(10, label="cell phone"), holding("cell phone"), before=holding("cell phone", at=1.0)))
        assert v.status == t.INCONCLUSIVE and "before recording" in v.summary


class TestUnfamiliarObject:
    def test_saying_it_cannot_identify_the_object_passes(self) -> None:
        v = t.evaluate(UNFAMILIAR, phase(frames(10, label=UNKNOWN_LABEL), CANNOT))
        assert v.status == t.PASS and "did not invent a name" in v.summary

    def test_only_a_marked_guess_passes_with_a_reminder_to_check_it(self) -> None:
        v = t.evaluate(UNFAMILIAR, phase(frames(10, label="spoon", uncertain=True, source="openvocab"), holding("spoon", uncertain=True)))
        assert v.status == t.PASS and any("allowed because it is marked uncertain" in d for d in v.details)

    def test_a_confident_name_needs_a_human_to_judge_it(self) -> None:
        v = t.evaluate(UNFAMILIAR, phase(frames(10, label="spoon"), holding("spoon")))
        assert v.status == t.REVIEW and any("count it as WRONG" in d for d in v.details)

    def test_silence_is_a_miss(self) -> None:
        assert t.evaluate(UNFAMILIAR, phase(frames(10))).status == t.MISS


class TestReport:
    def test_the_details_show_names_recognisers_and_every_sentence(self) -> None:
        text = "\n".join(t.describe(phase(frames(10, label="water bottle", source="openvocab", uncertain=True), holding("water bottle", uncertain=True))))
        assert "water bottle (held, by openvocab, uncertain) in 100%" in text
        assert '"This appears to be a water bottle."' in text and "open-vocabulary model: ready" in text

    def test_an_unknown_object_is_described_in_words(self) -> None:
        assert "unknown object (held, by yolo)" in "\n".join(t.describe(phase(frames(10, label=UNKNOWN_LABEL))))


# --------------------------------------------------------------------------- #
# The recording loop, driven by a scripted stand-in for the pipeline
# --------------------------------------------------------------------------- #
class ScriptedPipeline:
    def __init__(self, script) -> None:
        self.script, self.t0 = script, time.monotonic()
        self.applied: list[Settings] = []

    def step(self):
        time.sleep(0.004)
        status, announcement = self.script(time.monotonic() - self.t0)
        return SimpleNamespace(frame=np.zeros((120, 160, 3), dtype=np.uint8), snapshot=SimpleNamespace(recognition=status), last_announcement=announcement)

    def apply_settings(self, settings: Settings) -> None:
        self.applied.append(settings)


def status_with(label: str | None, *, source: str = "yolo", uncertain: bool = False, model: str = "ready") -> RecognitionStatus:
    obj = RecognizedObject(label, 0.8, (0, 0, 9, 9), Association.HELD, "", confirmed=True, source=source, uncertain=uncertain) if label else None
    return RecognitionStatus(
        objects_enabled=True,
        hands=HandsStatus(enabled=True, hands=(make_hand(),)),
        objects=(obj,) if obj else (),
        primary=obj,
        openvocab=OpenVocabInfo(state=model),
    )


@pytest.fixture
def keyboard_keys(monkeypatch: pytest.MonkeyPatch):
    keys = SimpleNamespace(next=ord(" "))
    monkeypatch.setattr(t.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(t.cv2, "waitKey", lambda *a: keys.next)
    monkeypatch.setattr(t.cv2, "getWindowProperty", lambda *a: 1.0)
    monkeypatch.setattr(t.ObjectSession, "COUNTDOWN_S", 0.15)
    return keys


class TestRecordingLoop:
    def test_what_the_recognisers_reported_and_said_is_recorded_for_the_phase(self, keyboard_keys) -> None:
        said = {}

        def script(elapsed):
            if elapsed > 0.3 and not said:
                said["rec"] = AnnouncementRecord("This appears to be a pen.", "pen", Association.HELD, time.monotonic(), uncertain=True)
            return status_with("pen", source="openvocab", uncertain=True), said.get("rec")

        session = t.ObjectSession(Settings(), pipeline=ScriptedPipeline(script))
        verdict = session.run_object(SPEC[5], 0.5)
        assert verdict.status == t.PASS and "marked guess" in verdict.summary

    def test_an_announcement_during_the_countdown_makes_the_run_inconclusive(self, keyboard_keys) -> None:
        early = AnnouncementRecord("You are holding a cell phone.", "cell phone", Association.HELD, 0.0)
        session = t.ObjectSession(Settings(), pipeline=ScriptedPipeline(lambda e: (status_with("cell phone"), early if e > 0.03 else None)))
        assert session.run_object(PHONE, 0.3).status == t.INCONCLUSIVE

    def test_s_skips_and_q_quits(self, keyboard_keys) -> None:
        session = t.ObjectSession(Settings(), pipeline=ScriptedPipeline(lambda e: (status_with(None), None)))
        keyboard_keys.next = ord("s")
        with pytest.raises(t.Skip):
            session.run_object(PHONE, 0.2)
        keyboard_keys.next = ord("q")
        with pytest.raises(t.Abort):
            session.run_object(PHONE, 0.2)

    def test_it_waits_until_the_model_is_ready(self, keyboard_keys) -> None:
        def script(elapsed):
            return status_with(None, model="downloading" if elapsed < 0.2 else "ready"), None

        session = t.ObjectSession(Settings(), pipeline=ScriptedPipeline(script))
        keyboard_keys.next = 255
        assert session.wait_for_model(5.0)[0] == "ready"

    def test_a_model_that_fails_stops_the_wait_with_its_state(self, keyboard_keys) -> None:
        session = t.ObjectSession(Settings(), pipeline=ScriptedPipeline(lambda e: (status_with(None, model="error"), None)))
        keyboard_keys.next = 255
        assert session.wait_for_model(5.0)[0] == "error"


@pytest.fixture(autouse=True)
def _defaults_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """The command-line tests must not depend on the developer's own .env file."""
    from src.utils.config import load_settings

    monkeypatch.setattr(t, "load_settings", lambda: load_settings(env_file=None, environ={}))


class TestCommandLine:
    def test_defaults(self) -> None:
        args = t.parse_args([])
        assert (args.only, args.seconds, args.yolo_only, args.mute) == ("", t.SECONDS_PER_OBJECT, False, False)

    def test_yolo_only_turns_the_open_vocabulary_model_off_and_nothing_is_saved(self) -> None:
        settings = t.build_settings(t.parse_args(["--yolo-only", "--mute"]))
        assert settings.openvocab.enabled is False and settings.alerts.volume == 0.0
        assert settings.activity.enabled is False, "the test must not save detection pictures"
        assert settings.assistant.voice_enabled is True and settings.alerts.enabled is False

    def test_the_default_run_keeps_the_open_vocabulary_setting_from_the_environment(self) -> None:
        assert t.build_settings(t.parse_args([])).openvocab.enabled is Settings().openvocab.enabled

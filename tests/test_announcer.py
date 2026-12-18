"""The voice assistant's decision rules: what is said, how often, and when it is allowed to repeat.

The announcer is pure logic with an explicit clock, so every rule is checked exactly.  (That the
words actually come out of the speakers is checked by the guided webcam test.)
"""

from __future__ import annotations

import pytest

from src.alerts.announcer import UNKNOWN_SENTENCE, Announcement, ObjectAnnouncer, sentence_for
from src.core.recognition import RecognitionStatus, RecognizedObject
from src.detection.hand_object import Association
from src.detection.object_catalog import UNKNOWN_LABEL
from src.utils.config import AssistantConfig

H, N, X = Association.HELD, Association.NEAR, Association.NONE


def obj(label: str = "cell phone", assoc: Association = H, conf: float = 0.8) -> RecognizedObject:
    return RecognizedObject(label, conf, (0, 0, 10, 10), assoc, "", confirmed=True)


def seen(primary: RecognizedObject | None) -> RecognitionStatus:
    return RecognitionStatus(objects_enabled=True, objects=(primary,) if primary else (), primary=primary)


class Harness:
    """Drives an announcer like the pipeline does: propose, 'speak' if the engine is free, commit."""

    def __init__(self, **config: object) -> None:
        self.announcer = ObjectAnnouncer(AssistantConfig(**config))  # type: ignore[arg-type]
        self.t = 0.0
        self.spoken: list[tuple[float, str]] = []
        self.engine_busy = False

    def frame(self, primary: RecognizedObject | None, dt: float = 0.1) -> None:
        self.t += dt
        proposal = self.announcer.propose(seen(primary), self.t)
        if proposal is not None and not self.engine_busy:
            self.spoken.append((self.t, proposal.text))
            self.announcer.commit(proposal, self.t)

    def hold(self, primary: RecognizedObject | None, seconds: float, dt: float = 0.1) -> None:
        for _ in range(round(seconds / dt)):
            self.frame(primary, dt)

    @property
    def texts(self) -> list[str]:
        return [text for _, text in self.spoken]


class TestSentences:
    @pytest.mark.parametrize(
        "label, assoc, expected",
        [
            ("cell phone", H, "You are holding a mobile phone."),
            ("bottle", H, "You are holding a bottle."),
            ("book", H, "You are holding a book."),
            ("cup", H, "You are holding a cup."),
            ("cup", N, "I detected a cup near your hand."),
            ("cup", X, "I detected a cup."),
            ("apple", H, "You are holding an apple."),
            ("remote", X, "I detected a remote control."),
            (UNKNOWN_LABEL, H, UNKNOWN_SENTENCE),
            (UNKNOWN_LABEL, X, UNKNOWN_SENTENCE),
        ],
    )
    def test_wording(self, label: str, assoc: Association, expected: str) -> None:
        assert sentence_for(obj(label, assoc)) == expected

    def test_holding_is_only_claimed_for_the_held_association(self) -> None:
        for assoc in (N, X):
            assert "holding" not in sentence_for(obj("cup", assoc))


class TestAppearance:
    def test_an_empty_hand_says_nothing(self) -> None:
        h = Harness()
        h.hold(None, 5.0)
        assert h.spoken == []

    def test_an_object_is_announced_once_not_every_frame(self) -> None:
        h = Harness()
        h.hold(obj("cell phone", H), 30.0)
        assert h.texts == ["You are holding a mobile phone."]

    def test_an_object_without_a_hand_is_named_but_never_called_held(self) -> None:
        h = Harness()
        h.hold(obj("cup", X), 5.0)
        assert h.texts == ["I detected a cup."]

    def test_unknown_object_is_announced_and_can_be_muted(self) -> None:
        loud = Harness()
        loud.hold(obj(UNKNOWN_LABEL, H, 0.3), 2.0)
        assert loud.texts == [UNKNOWN_SENTENCE]
        muted = Harness(announce_unknown=False)
        muted.hold(obj(UNKNOWN_LABEL, H, 0.3), 2.0)
        assert muted.spoken == []


class TestChange:
    def test_a_different_object_is_announced_straight_away(self) -> None:
        h = Harness()
        h.hold(obj("cell phone", H), 3.0)
        h.hold(obj("bottle", H), 3.0)  # no empty hand in between
        assert h.texts == ["You are holding a mobile phone.", "You are holding a bottle."]
        assert h.spoken[1][0] - h.spoken[0][0] < 5.0, "a change must not wait for the 5 s cooldown"

    def test_changing_objects_respects_the_short_minimum_gap(self) -> None:
        h = Harness(min_gap_seconds=1.5)
        h.hold(obj("cell phone", H), 1.0)
        h.hold(obj("book", H), 3.0)
        first, second = h.spoken[0][0], h.spoken[1][0]
        assert second - first >= 1.5

    def test_stronger_evidence_about_the_same_object_is_announced(self) -> None:
        h = Harness()
        h.hold(obj("cup", N), 2.0)
        h.hold(obj("cup", H), 2.0)
        assert h.texts == ["I detected a cup near your hand.", "You are holding a cup."]

    def test_weaker_evidence_about_the_same_object_is_silent(self) -> None:
        h = Harness()
        h.hold(obj("cup", H), 2.0)
        h.hold(obj("cup", N), 2.0)
        h.hold(obj("cup", X), 2.0)
        assert h.texts == ["You are holding a cup."]
        h.hold(obj("cup", H), 2.0)  # back to held: it was already announced as held
        assert h.texts == ["You are holding a cup."]


class TestCooldown:
    def test_same_announcement_is_not_repeated_within_the_cooldown(self) -> None:
        h = Harness(cooldown_seconds=5.0)
        h.hold(obj("cell phone", H), 1.0)  # announced
        h.hold(None, 1.0)  # object leaves
        h.hold(obj("cell phone", H), 2.0)  # comes back 2 s after the first announcement
        assert len(h.spoken) == 1, "still inside the 5 s cooldown"

    def test_it_is_announced_as_soon_as_the_cooldown_has_passed_while_still_in_view(self) -> None:
        h = Harness(cooldown_seconds=5.0)
        h.hold(obj("cell phone", H), 0.1)
        first = h.spoken[0][0]
        h.hold(None, 1.0)
        h.hold(obj("cell phone", H), 10.0)
        assert len(h.spoken) == 2
        assert h.spoken[1][0] - first == pytest.approx(5.0, abs=0.2)

    def test_after_leaving_and_returning_late_it_is_announced_again(self) -> None:
        h = Harness(cooldown_seconds=5.0)
        h.hold(obj("book", H), 1.0)
        h.hold(None, 6.0)
        h.hold(obj("book", H), 1.0)
        assert h.texts == ["You are holding a book."] * 2

    def test_cooldown_is_configurable(self) -> None:
        h = Harness(cooldown_seconds=0.0, min_gap_seconds=0.0)
        h.hold(obj("book", H), 0.5)
        h.hold(None, 0.2)
        h.hold(obj("book", H), 0.5)
        assert len(h.spoken) == 2

    def test_cooldown_does_not_apply_to_a_different_sentence(self) -> None:
        h = Harness(cooldown_seconds=30.0)
        h.hold(obj("book", H), 1.0)
        h.hold(None, 0.5)
        h.hold(obj("bottle", H), 1.0)
        assert h.texts == ["You are holding a book.", "You are holding a bottle."]

    def test_optional_repeat_while_the_object_stays(self) -> None:
        h = Harness(repeat_after_seconds=10.0, cooldown_seconds=5.0)
        h.hold(obj("cup", H), 25.0)
        assert len(h.spoken) == 3  # at ~0 s, ~10 s and ~20 s


class TestSpeechEngineBusy:
    def test_an_announcement_is_not_lost_when_the_engine_is_busy(self) -> None:
        h = Harness()
        h.engine_busy = True
        h.hold(obj("cup", H), 2.0)
        assert h.spoken == []
        h.engine_busy = False
        h.hold(obj("cup", H), 0.2)
        assert h.texts == ["You are holding a cup."]

    def test_nothing_is_recorded_until_commit(self) -> None:
        announcer = ObjectAnnouncer(AssistantConfig())
        proposal = announcer.propose(seen(obj("cup", H)), 1.0)
        assert isinstance(proposal, Announcement)
        assert announcer.last_record is None
        # proposing again gives the same answer: nothing changed
        assert announcer.propose(seen(obj("cup", H)), 1.1) == proposal
        announcer.commit(proposal, 1.1)
        assert announcer.last_record is not None and announcer.last_record.text == proposal.text
        assert announcer.propose(seen(obj("cup", H)), 1.2) is None


class TestVoiceSwitch:
    def test_nothing_is_said_while_the_voice_assistant_is_off(self) -> None:
        h = Harness(voice_enabled=False)
        h.hold(obj("cell phone", H), 5.0)
        assert h.spoken == []
        assert h.announcer.last_record is None

    def test_switching_it_on_announces_what_is_in_view(self) -> None:
        h = Harness(voice_enabled=False)
        h.hold(obj("cell phone", H), 3.0)
        h.announcer.update_config(AssistantConfig(voice_enabled=True))
        h.hold(obj("cell phone", H), 1.0)
        assert h.texts == ["You are holding a mobile phone."]

    def test_switching_it_off_stops_further_announcements(self) -> None:
        h = Harness()
        h.hold(obj("cell phone", H), 1.0)
        h.announcer.update_config(AssistantConfig(voice_enabled=False))
        h.hold(obj("bottle", H), 3.0)
        assert h.texts == ["You are holding a mobile phone."]

    def test_reset_forgets_everything(self) -> None:
        h = Harness()
        h.hold(obj("cup", H), 1.0)
        h.announcer.reset()
        assert h.announcer.last_record is None
        h.hold(obj("cup", H), 0.5)
        assert len(h.spoken) == 2

    def test_a_disabled_recognition_stage_never_speaks(self) -> None:
        announcer = ObjectAnnouncer(AssistantConfig())
        status = RecognitionStatus(objects_enabled=False, primary=obj("cup", H))
        assert announcer.propose(status, 1.0) is None

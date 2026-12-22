"""The voice assistant's decision rules: what is said, how often, and when it is allowed to repeat.

The announcer is pure logic with an explicit clock, so every rule is checked exactly.  (That the
words actually come out of the speakers is checked by the guided webcam test.)
"""

from __future__ import annotations

import pytest

from src.alerts.announcer import (
    UNKNOWN_ALONE,
    UNKNOWN_IN_HAND,
    UNKNOWN_NEAR_HAND,
    Announcement,
    ObjectAnnouncer,
    sentence_for,
    welcome_sentence,
)
from src.core.recognition import RecognitionStatus, RecognizedObject
from src.detection.hand_object import Association
from src.detection.object_catalog import UNKNOWN_LABEL
from src.utils.config import AssistantConfig
from src.utils.greeting import greeting_word

H, N, X = Association.HELD, Association.NEAR, Association.NONE


def obj(label: str = "cell phone", assoc: Association = H, conf: float = 0.8, uncertain: bool = False) -> RecognizedObject:
    return RecognizedObject(label, conf, (0, 0, 10, 10), assoc, "", confirmed=True, uncertain=uncertain)


def seen(primary: RecognizedObject | None) -> RecognitionStatus:
    return RecognitionStatus(objects_enabled=True, objects=(primary,) if primary else (), primary=primary)


class Harness:
    """Drives an announcer like the pipeline does: propose, 'speak' if the engine is free, commit."""

    def __init__(self, **config: object) -> None:
        config = {"user_name": "", **config}  # most rules are independent of the name; see TestPersonalisation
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
            (UNKNOWN_LABEL, H, UNKNOWN_IN_HAND),
            (UNKNOWN_LABEL, N, UNKNOWN_NEAR_HAND),
            (UNKNOWN_LABEL, X, UNKNOWN_ALONE),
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
        assert loud.texts == [UNKNOWN_IN_HAND]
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
        h.announcer.update_config(AssistantConfig(voice_enabled=True, user_name=""))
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


class TestPersonalisation:
    """The assistant talks to a person: it uses the configured name and says how sure it is."""

    NAME = "Abdul Sattar"

    def test_every_sentence_starts_with_the_name(self) -> None:
        assert sentence_for(obj("book", H), self.NAME) == "Abdul Sattar, you are holding a book."
        assert sentence_for(obj("cup", N), self.NAME) == "Abdul Sattar, I detected a cup near your hand."
        assert sentence_for(obj("cup", X), self.NAME) == "Abdul Sattar, I detected a cup."

    def test_the_required_unidentified_sentence_is_exact(self) -> None:
        assert sentence_for(obj(UNKNOWN_LABEL, H, 0.3), self.NAME) == (
            "Abdul Sattar, I can see an object in your hand, but I cannot identify it confidently."
        )

    def test_a_first_announcement_can_greet(self) -> None:
        assert sentence_for(obj("cell phone", H), self.NAME, greeting=True) == (
            "Hello Abdul Sattar, you are holding a mobile phone."
        )

    def test_an_empty_name_means_no_name_and_no_greeting(self) -> None:
        assert sentence_for(obj("book", H), "", greeting=True) == "You are holding a book."
        assert sentence_for(obj("book", H), "   ") == "You are holding a book."

    @pytest.mark.parametrize(
        "assoc, expected",
        [
            (H, "This appears to be a glass."),
            (N, "I think I see a glass near your hand."),
            (X, "I think I see a glass."),
        ],
    )
    def test_an_uncertain_name_is_never_stated_as_fact(self, assoc: Association, expected: str) -> None:
        assert sentence_for(obj("glass", assoc, 0.5, uncertain=True)) == expected
        assert "holding" not in sentence_for(obj("glass", assoc, 0.5, uncertain=True))

    def test_only_the_first_announcement_greets(self) -> None:
        h = Harness(user_name=self.NAME)
        h.hold(obj("cell phone", H), 2.0)
        h.hold(obj("book", H), 3.0)
        assert h.texts == [
            "Hello Abdul Sattar, you are holding a mobile phone.",
            "Abdul Sattar, you are holding a book.",
        ]

    def test_greeting_can_be_switched_off(self) -> None:
        h = Harness(user_name=self.NAME, greet_first=False)
        h.hold(obj("book", H), 2.0)
        assert h.texts == ["Abdul Sattar, you are holding a book."]

    def test_a_greeting_that_was_not_spoken_is_not_used_up(self) -> None:
        """If the speech engine was busy the proposal is retried; it must still greet."""
        h = Harness(user_name=self.NAME)
        h.engine_busy = True
        h.hold(obj("book", H), 1.0)
        assert h.spoken == []
        h.engine_busy = False
        h.hold(obj("book", H), 0.5)
        assert h.texts == ["Hello Abdul Sattar, you are holding a book."]

    def test_reset_starts_a_new_session_with_a_new_greeting(self) -> None:
        h = Harness(user_name=self.NAME)
        h.hold(obj("book", H), 2.0)
        h.announcer.reset()
        h.t += 30
        h.hold(obj("book", H), 2.0)
        assert h.texts[-1].startswith("Hello Abdul Sattar,")

    def test_a_sure_name_after_an_uncertain_one_is_announced(self) -> None:
        h = Harness()
        h.hold(obj("glass", H, 0.5, uncertain=True), 2.0)
        h.hold(obj("glass", H, 0.8), 2.0)
        assert h.texts == ["This appears to be a glass.", "You are holding a glass."]

    def test_a_less_sure_name_after_a_sure_one_is_silent(self) -> None:
        h = Harness()
        h.hold(obj("glass", H, 0.8), 2.0)
        h.hold(obj("glass", H, 0.5, uncertain=True), 2.0)
        assert h.texts == ["You are holding a glass."]

    def test_the_record_keeps_the_confidence_for_the_dashboard(self) -> None:
        h = Harness()
        h.hold(obj("book", H, 0.83), 1.0)
        record = h.announcer.last_record
        assert record is not None and record.confidence == pytest.approx(0.83) and not record.uncertain


class TestWelcome:
    @pytest.mark.parametrize(
        ("hour", "word"),
        [(5, "Good morning"), (11, "Good morning"), (12, "Good afternoon"), (16, "Good afternoon"), (17, "Good evening"), (21, "Good evening"), (22, "Hello"), (0, "Hello"), (4, "Hello")],
    )
    def test_the_greeting_word_follows_the_hour(self, hour: int, word: str) -> None:
        assert greeting_word(hour) == word

    def test_the_welcome_has_the_greeting_the_name_and_an_invitation(self) -> None:
        assert welcome_sentence("Abdul Sattar", 14) == (
            "Good afternoon, Abdul Sattar. Welcome. Are you ready to focus? "
            "Hold something in your hand and I will tell you what it is."
        )

    def test_the_welcome_uses_the_time_of_day(self) -> None:
        assert welcome_sentence("Abdul Sattar", 8).startswith("Good morning, Abdul Sattar.")
        assert welcome_sentence("Abdul Sattar", 19).startswith("Good evening, Abdul Sattar.")
        assert welcome_sentence("Abdul Sattar", 23).startswith("Hello, Abdul Sattar.")

    def test_without_a_name_there_is_no_stray_comma(self) -> None:
        assert welcome_sentence("", 9).startswith("Good morning. Welcome.")
        assert welcome_sentence("   ", 9).startswith("Good morning. Welcome.")

    def test_it_does_not_promise_object_naming_when_that_is_off(self) -> None:
        text = welcome_sentence("Abdul Sattar", 14, names_objects=False)
        assert "Hold something" not in text and text.endswith("Are you ready to focus?")

    def test_being_welcomed_removes_the_hello_from_the_first_object_sentence(self) -> None:
        plain = Harness(user_name="Abdul Sattar")
        plain.frame(obj("book"))
        assert plain.texts == ["Hello Abdul Sattar, you are holding a book."]
        welcomed = Harness(user_name="Abdul Sattar")
        welcomed.announcer.mark_greeted()
        welcomed.frame(obj("book"))
        assert welcomed.texts == ["Abdul Sattar, you are holding a book."]

    def test_a_reset_forgets_the_welcome(self) -> None:
        harness = Harness(user_name="Abdul Sattar")
        harness.announcer.mark_greeted()
        harness.announcer.reset()
        harness.frame(obj("book"))
        assert harness.texts[0].startswith("Hello Abdul Sattar,")


class TestDefaultConfig:
    def test_the_default_user_is_abdul_sattar_and_greeting_is_on(self) -> None:
        cfg = AssistantConfig()
        assert cfg.user_name == "Abdul Sattar" and cfg.greet_first

    def test_a_control_character_in_the_name_is_rejected(self) -> None:
        from src.utils.config import ConfigError

        with pytest.raises(ConfigError):
            AssistantConfig(user_name="Abdul\x00Sattar")

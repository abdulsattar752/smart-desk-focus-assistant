"""The exact answers (``src/chat/rules.py``): what is asked, what is said, and that it is never made up."""

from __future__ import annotations

from datetime import datetime

import pytest

from src.chat import rules
from src.chat.context import ChatContext

NOW = datetime(2026, 12, 22, 15, 5)


def ctx(**kwargs) -> ChatContext:
    base = dict(now=NOW, user_name="Abdul", camera_on=True, state="FOCUSED", state_seconds=95, face_present=True,
                session_active=True, session_seconds=1500, focused_seconds=1200, focus_percent=80.0)
    base.update(kwargs)
    return ChatContext(**base)


class TestWhatIsUnderstood:
    @pytest.mark.parametrize("question", [
        "How am I doing?", "how am I doing right now", "Am I focused?", "am i distracted", "What's my focus score?",
        "how focused am I", "Am I paying attention", "What is my status",
    ])
    def test_status_questions(self, question: str) -> None:
        reply = rules.answer(question, ctx())
        assert reply is not None and "you are focused" in reply and "1 minute and 35 seconds" in reply

    @pytest.mark.parametrize("question", [
        "What am I holding?", "what's in my hand", "What is this?", "which object is in my hand", "Am I holding something",
    ])
    def test_holding_questions(self, question: str) -> None:
        assert rules.answer(question, ctx(holding="You are holding a book.")) == "You are holding a book."

    @pytest.mark.parametrize("question", ["What time is it?", "what is the time", "Tell me the current time"])
    def test_time(self, question: str) -> None:
        assert rules.answer(question, ctx()) == "It is 3:05 PM."

    def test_the_time_in_the_morning_has_no_leading_zero_and_noon_is_right(self) -> None:
        assert rules.answer("what time is it", ctx(now=datetime(2026, 1, 5, 9, 7))) == "It is 9:07 AM."
        assert rules.answer("what time is it", ctx(now=datetime(2026, 1, 5, 12, 0))) == "It is 12:00 PM."

    def test_date(self) -> None:
        assert rules.answer("What is the date today?", ctx()) == "Today is Tuesday, 22 December 2026."

    @pytest.mark.parametrize("question", ["How many times was I distracted?", "how many distractions did I have", "how often did I lose focus"])
    def test_distraction_counts(self, question: str) -> None:
        reply = rules.answer(question, ctx(distraction_events=3, events_by_state={"DISTRACTED": 2, "PHONE DETECTED": 1}))
        assert reply == "You lost focus 3 times in this session: 2 by distracted, 1 by phone detected."

    @pytest.mark.parametrize("question", ["How long have I been working?", "how long is my session", "how much time have I worked"])
    def test_session_length(self, question: str) -> None:
        reply = rules.answer(question, ctx())
        assert reply == "This session has lasted 25 minutes. You were focused for 20 minutes, which is 80 percent."

    @pytest.mark.parametrize("question", ["Who are you?", "what is your name", "introduce yourself"])
    def test_who_are_you(self, question: str) -> None:
        assert "Smart Desk Focus Assistant" in rules.answer(question, ctx())

    def test_your_name_is_what_the_user_set(self) -> None:
        assert rules.answer("what is my name", ctx()) == "You are Abdul."
        assert "do not know your name" in rules.answer("who am I", ctx(user_name=""))

    @pytest.mark.parametrize("question", ["What can you do?", "help", "what can I ask you"])
    def test_help_lists_what_it_can_answer(self, question: str) -> None:
        assert rules.answer(question, ctx()) == rules.CAPABILITIES

    @pytest.mark.parametrize("question", ["Hello", "hi there", "Hey", "Good morning"])
    def test_a_bare_greeting_is_greeted_by_time_of_day_and_name(self, question: str) -> None:
        assert rules.answer(question, ctx()) == "Good afternoon, Abdul. How can I help?"

    def test_a_greeting_followed_by_a_question_gets_the_answer(self) -> None:
        assert "you are focused" in rules.answer("Hello, how am I doing?", ctx())

    def test_thanks_and_goodbye(self) -> None:
        assert rules.answer("Thank you!", ctx()) == "You are welcome, Abdul."
        assert rules.answer("goodbye", ctx()).startswith("Goodbye, Abdul.")

    @pytest.mark.parametrize("question", ["Tell me a joke", "What is the capital of France", "I am hungry", "", "   ", "?!"])
    def test_everything_else_is_left_to_the_model(self, question: str) -> None:
        assert rules.answer(question, ctx()) is None


class TestAnswersAreTrue:
    def test_with_the_camera_off_nothing_about_the_user_is_claimed(self) -> None:
        off = ChatContext(now=NOW, user_name="Abdul")
        for question in ("how am I doing", "what am I holding", "what do you see"):
            assert rules.answer(question, off) == rules.CAMERA_OFF

    def test_the_time_is_still_answered_with_the_camera_off(self) -> None:
        assert rules.answer("what time is it", ChatContext(now=NOW)) == "It is 3:05 PM."

    def test_nothing_in_the_hand_is_said_plainly(self) -> None:
        assert rules.answer("what am I holding", ctx()) == "I do not see an object in your hand right now."

    def test_other_objects_in_view_are_mentioned_but_not_called_held(self) -> None:
        reply = rules.answer("what am I holding", ctx(holding="You are holding a book.", other_objects=("laptop", "cup")))
        assert reply == "You are holding a book. I can also see laptop and cup."

    def test_what_do_you_see_covers_the_face_and_the_hand(self) -> None:
        assert rules.answer("what do you see", ctx(holding="You are holding a cup.")) == "I can see your face. You are holding a cup."
        assert rules.answer("what do you see", ctx(face_present=False)).startswith("I cannot see your face right now.")

    def test_the_wording_never_claims_to_know_where_the_eyes_look(self) -> None:
        reply = rules.answer("how am I doing", ctx(state="DISTRACTED", state_seconds=8))
        assert "head is turned away from the screen" in reply and "looking" not in reply and "gaze" not in reply

    @pytest.mark.parametrize("state, words", [
        ("DROWSY", "your eyes look drowsy"), ("PHONE DETECTED", "I can see a phone"), ("NO FACE", "I cannot see your face"),
    ])
    def test_every_state_has_its_own_honest_wording(self, state: str, words: str) -> None:
        assert words in rules.answer("how am I doing", ctx(state=state))

    def test_the_focus_score_is_only_given_once_there_is_enough_session_to_mean_something(self) -> None:
        assert "focus score" in rules.answer("how am I doing", ctx(session_seconds=300))
        assert "focus score" not in rules.answer("how am I doing", ctx(session_seconds=8))

    def test_no_session_means_nothing_is_counted_or_timed(self) -> None:
        none = ctx(session_active=False)
        assert "no session" in rules.answer("how many times was I distracted", none).lower()
        assert "no session" in rules.answer("how long have I been working", none).lower()

    def test_a_clean_session_is_reported_as_such(self) -> None:
        assert rules.answer("how many times was I distracted", ctx(distraction_events=0)).startswith("You have not lost focus once")

    def test_one_event_is_singular(self) -> None:
        assert "1 time in this session" in rules.answer("how many times was I distracted", ctx(distraction_events=1, events_by_state={"DROWSY": 1}))

    def test_without_a_name_the_answer_has_no_stray_comma(self) -> None:
        reply = rules.answer("how am I doing", ctx(user_name=""))
        assert reply.startswith("You are focused,") and ", ," not in reply


class TestHelpers:
    @pytest.mark.parametrize("seconds, spoken", [
        (0, "a few seconds"), (3, "a few seconds"), (45, "45 seconds"), (60, "1 minute"), (62, "1 minute"), (65, "1 minute and 5 seconds"),
        (200, "3 minutes and 20 seconds"), (720, "12 minutes"), (3600, "1 hour"), (3900, "1 hour and 5 minutes"), (7260, "2 hours and 1 minute"),
    ])
    def test_spoken_duration(self, seconds: float, spoken: str) -> None:
        assert rules.spoken_duration(seconds) == spoken

    def test_normalize(self) -> None:
        assert rules.normalize("What's in my HAND?!") == "what s in my hand"

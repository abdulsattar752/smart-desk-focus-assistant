"""The chat brain (``src/chat/brain.py``): rules first, then the model, then an honest answer; and the text clean-up."""

from __future__ import annotations

from datetime import datetime

import pytest

from src.alerts.announcer import sentence_for
from src.chat import brain as brain_module
from src.chat.brain import (SOURCE_MODEL, SOURCE_NONE, SOURCE_RULES, ChatBrain, Turn, clean_for_speech, facts_for, trim_to_words)
from src.chat.context import ChatContext, context_from_state
from src.chat.llm import LlmError, LlmStatus
from src.core.worker import STATUS_IDLE, STATUS_RUNNING, WorkerState
from src.utils.config import ChatConfig
from tests import dashboard_fakes as fakes
from tests.helpers import held_status

NOW = datetime(2026, 12, 22, 15, 5)


class FakeLlm:
    def __init__(self, status: LlmStatus | None = None, answer: str = "A short walk helps.", error: Exception | None = None) -> None:
        self._status = status or LlmStatus("ready", "ok")
        self.answer, self.error, self.calls = answer, error, []

    def status(self) -> LlmStatus:
        return self._status

    def update_config(self, config: ChatConfig) -> None:
        self.config = config

    def complete(self, system: str, history, question: str) -> str:  # noqa: ANN001
        self.calls.append((system, list(history), question))
        if self.error:
            raise self.error
        return self.answer


def make_ctx(**kwargs) -> ChatContext:
    base = dict(now=NOW, user_name="Abdul", camera_on=True, state="FOCUSED", state_seconds=30, face_present=True)
    base.update(kwargs)
    return ChatContext(**base)


class TestOrder:
    def test_a_question_the_app_can_answer_never_reaches_the_model(self) -> None:
        llm = FakeLlm()
        reply = ChatBrain(ChatConfig(), llm).reply("how am I doing?", make_ctx())
        assert reply.source == SOURCE_RULES and "you are focused" in reply.text and llm.calls == []

    def test_other_questions_go_to_the_model_with_the_facts_and_the_earlier_turns(self) -> None:
        llm = FakeLlm()
        history = [Turn("hi", "Hello.", SOURCE_RULES), Turn("tell me a tip", "Drink water.", SOURCE_MODEL)]
        reply = ChatBrain(ChatConfig(), llm).reply("should I take a break?", make_ctx(), history)
        assert (reply.text, reply.source) == ("A short walk helps.", SOURCE_MODEL)
        system, sent_history, question = llm.calls[0]
        assert question == "should I take a break?" and sent_history == [("hi", "Hello."), ("tell me a tip", "Drink water.")]
        assert "FACTS" in system and "Focus state: FOCUSED" in system and "at most 40 words" in system

    def test_only_the_last_few_turns_are_sent_and_failed_ones_are_left_out(self) -> None:
        llm = FakeLlm()
        history = [Turn(f"q{i}", f"a{i}", SOURCE_MODEL) for i in range(8)] + [Turn("odd", "I am not sure", SOURCE_NONE)]
        ChatBrain(ChatConfig(), llm).reply("and now?", make_ctx(), history)
        assert llm.calls[0][1] == [("q5", "a5"), ("q6", "a6"), ("q7", "a7")]


class TestWhenTheModelIsNotThere:
    def test_without_a_model_it_says_what_it_can_do_and_how_to_get_more(self) -> None:
        reply = ChatBrain(ChatConfig(), FakeLlm(LlmStatus("no_server", "not running"))).reply("tell me a joke", make_ctx())
        assert reply.source == SOURCE_NONE and brain_module.rules.NOT_UNDERSTOOD in reply.text and "start Ollama" in reply.text

    def test_a_missing_model_names_the_command_to_get_it(self) -> None:
        status = LlmStatus("no_model", "Ollama is running but has no model called llama3.2. Run: ollama pull llama3.2")
        assert "ollama pull llama3.2" in ChatBrain(ChatConfig(), FakeLlm(status)).reply("tell me a joke", make_ctx()).text

    def test_switched_off_there_is_no_hint_to_start_anything(self) -> None:
        reply = ChatBrain(ChatConfig(llm_enabled=False), None).reply("tell me a joke", make_ctx())
        assert reply.text == brain_module.rules.NOT_UNDERSTOOD and reply.source == SOURCE_NONE

    def test_the_built_in_answers_work_without_any_model(self) -> None:
        assert ChatBrain(ChatConfig(llm_enabled=False), None).reply("what time is it", make_ctx()).text == "It is 3:05 PM."

    def test_a_model_that_fails_midway_becomes_an_honest_sentence(self) -> None:
        reply = ChatBrain(ChatConfig(), FakeLlm(error=LlmError("timed out"))).reply("tell me a joke", make_ctx())
        assert reply.source == SOURCE_NONE and reply.text.startswith("I could not get an answer")

    def test_an_empty_answer_after_clean_up_is_treated_as_no_answer(self) -> None:
        reply = ChatBrain(ChatConfig(), FakeLlm(answer="🙂 **  **")).reply("tell me a joke", make_ctx())
        assert reply.source == SOURCE_NONE


class TestModelAnswersAreMadeSpeakable:
    def test_markdown_lists_and_emoji_are_removed(self) -> None:
        raw = "**Great question!** 😊\n\n- Take a *short* walk\n- Drink `water`\n1. Stretch"
        assert clean_for_speech(raw) == "Great question! Take a short walk Drink water Stretch"

    def test_the_answer_is_cut_to_the_configured_length_at_a_sentence_end(self) -> None:
        text = "One two three four five. Six seven eight nine ten eleven twelve."
        assert trim_to_words(text, 8) == "One two three four five."

    def test_short_answers_are_untouched_and_a_run_on_gets_a_full_stop(self) -> None:
        assert trim_to_words("Take a break.", 40) == "Take a break."
        assert trim_to_words("one two three four five six", 4) == "one two three four."

    def test_the_final_text_respects_the_word_limit(self) -> None:
        long_answer = " ".join(["word"] * 100) + "."
        reply = ChatBrain(ChatConfig(llm_max_words=20), FakeLlm(answer=long_answer)).reply("tell me a story", make_ctx())
        assert len(reply.text.split()) <= 20


class TestFacts:
    def test_the_camera_off_is_stated_and_nothing_else_is_claimed(self) -> None:
        facts = facts_for(ChatContext(now=NOW, user_name="Abdul"))
        assert "camera is off" in facts and "Focus state" not in facts and "holding" not in facts

    def test_what_the_camera_sees_is_listed_truthfully(self) -> None:
        facts = facts_for(make_ctx(holding="You are holding a book.", other_objects=("cup",), session_active=True,
                                   session_seconds=600, focus_percent=70, distraction_events=2))
        assert "You are holding a book." in facts and "Other objects in view: cup." in facts and "focused 70 percent" in facts
        assert "No object is held" not in facts

    def test_the_prompt_forbids_inventing_things_and_gaze_claims(self) -> None:
        prompt = ChatBrain(ChatConfig(), FakeLlm())._system_prompt(make_ctx())
        assert "ONLY the facts below" in prompt and "never claim to know where their eyes are looking" in prompt


class TestContextFromTheWorker:
    def test_an_idle_or_missing_worker_means_the_camera_is_off(self) -> None:
        for state in (None, WorkerState(status=STATUS_IDLE)):
            ctx = context_from_state(state, "Abdul", NOW)
            assert not ctx.camera_on and ctx.state is None and ctx.holding == ""

    def test_a_running_worker_is_copied_into_the_context(self) -> None:
        snapshot = fakes.make_snapshot(recognition=held_status("book"))
        state = WorkerState(status=STATUS_RUNNING, result=fakes.make_result(snapshot))
        ctx = context_from_state(state, "Abdul", NOW)
        assert ctx.camera_on and ctx.state == "FOCUSED" and ctx.face_present
        assert ctx.holding == sentence_for(snapshot.recognition.primary) and "book" in ctx.holding
        assert ctx.user_name == "Abdul"

    def test_it_is_a_frozen_copy_not_a_live_view(self) -> None:
        ctx = context_from_state(WorkerState(status=STATUS_RUNNING, result=fakes.make_result()), "A", NOW)
        with pytest.raises(AttributeError):
            ctx.state = "DROWSY"  # type: ignore[misc]

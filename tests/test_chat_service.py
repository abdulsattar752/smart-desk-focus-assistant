"""The chat service (``src/chat/service.py``): one turn at a time, with fake microphone, speech model and voice."""

from __future__ import annotations

import threading
from datetime import datetime

import numpy as np
import pytest

from src.chat.brain import SOURCE_RULES, ChatBrain
from src.chat.context import ChatContext
from src.chat.listener import MicError, Recording
from src.chat.service import IDLE, LISTENING, LOADING, MAX_TURNS, SPEAKING, THINKING, ChatService
from src.chat.transcriber import TranscriberError
from src.utils.config import ChatConfig

NOW = datetime(2026, 12, 22, 15, 5)
RECORDING = Recording(audio=np.zeros(16000, np.float32), seconds=1.0)


class FakeListener:
    def __init__(self, recording: Recording | None = RECORDING, error: Exception | None = None, peak: float = 0.0) -> None:
        self.recording, self.error, self.last_peak = recording, error, peak
        self.gate = threading.Event()  # set it to let listen() return
        self.gate.set()
        self.entered = threading.Event()
        self.phases: list[str] = []

    def update_config(self, config: ChatConfig) -> None: ...

    def listen(self, cancel=None, on_phase=None):  # noqa: ANN001, ANN201
        self.entered.set()
        if on_phase:
            on_phase("waiting")
        while not self.gate.wait(0.02):
            if cancel is not None and cancel.is_set():
                return None
        if self.error:
            raise self.error
        if on_phase:
            on_phase("speaking")
        return self.recording


class FakeTranscriber:
    def __init__(self, text: str = "what am I holding", error: Exception | None = None, loaded: bool = True) -> None:
        self.text, self.error, self.loaded = text, error, loaded
        self.listener = None
        self.loads = 0

    def set_state_listener(self, listener) -> None:  # noqa: ANN001
        self.listener = listener

    def update_config(self, config: ChatConfig) -> None: ...

    def load(self) -> None:
        self.loads += 1
        if not self.loaded and self.listener:
            self.listener("downloading", "Downloading the speech model (about 280 MB, one time only)")
        if self.error and isinstance(self.error, TranscriberError) and self.error.args[0].startswith("The speech model"):
            raise self.error
        self.loaded = True

    def transcribe(self, audio: np.ndarray) -> str:
        if self.error and not self.error.args[0].startswith("The speech model"):
            raise self.error
        return self.text

    def close(self) -> None: ...


class FakeSpeaker:
    def __init__(self, available: bool = True, refusals: int = 0) -> None:
        self.available_flag, self.refusals, self.said, self.started = available, refusals, [], 0

    @property
    def available(self) -> bool:
        return self.available_flag

    def start(self, wait_seconds: float = 5.0) -> bool:
        self.started += 1
        return self.available_flag

    def say(self, text: str) -> bool:
        if self.refusals:
            self.refusals -= 1
            return False
        self.said.append(text)
        return True

    def wait_until_done(self, timeout: float = 15.0) -> bool:
        return True


def make(config: ChatConfig | None = None, listener=None, transcriber=None, speaker=None, context=None, holds=None):  # noqa: ANN001, ANN201
    config = config or ChatConfig(llm_enabled=False)
    holds = holds if holds is not None else []
    service = ChatService(
        config,
        context or (lambda: ChatContext(now=NOW, user_name="Abdul", camera_on=True, state="FOCUSED", state_seconds=30, holding="You are holding a book.")),
        ChatBrain(config, None),
        listener or FakeListener(),
        transcriber or FakeTranscriber(),
        speaker if speaker is not None else FakeSpeaker(),
        hold_voice=holds.append,
    )
    return service, holds


class TestTypedQuestions:
    def test_a_question_is_answered_shown_and_spoken(self) -> None:
        speaker = FakeSpeaker()
        service, holds = make(speaker=speaker)
        assert service.ask_text("what am I holding?")
        assert service.wait()
        state = service.state()
        assert state.phase == IDLE and not state.busy and state.error == "" and state.notice == ""
        assert [(t.question, t.answer, t.source) for t in state.turns] == [("what am I holding?", "You are holding a book.", SOURCE_RULES)]
        assert speaker.said == ["You are holding a book."]
        assert holds == [True, False], "the rest of the app is kept quiet during the turn and released after it"

    def test_an_empty_question_is_ignored(self) -> None:
        service, holds = make()
        assert not service.ask_text("   ") and holds == [] and service.state().turns == ()

    def test_with_speaking_switched_off_the_answer_is_only_text(self) -> None:
        speaker = FakeSpeaker()
        service, _ = make(ChatConfig(llm_enabled=False, speak_replies=False), speaker=speaker)
        service.ask_text("what time is it"); service.wait()
        assert speaker.said == [] and service.state().turns[0].answer == "It is 3:05 PM."

    def test_spaces_in_the_question_are_tidied(self) -> None:
        service, _ = make()
        service.ask_text("  what   time\n is it  "); service.wait()
        assert service.state().turns[0].question == "what time is it"

    def test_the_facts_are_read_fresh_for_every_question(self) -> None:
        holding = ["You are holding a book."]
        service, _ = make(context=lambda: ChatContext(now=NOW, camera_on=True, state="FOCUSED", holding=holding[0]))
        service.ask_text("what am I holding"); service.wait()
        holding[0] = "You are holding a cup."
        service.ask_text("what am I holding"); service.wait()
        assert [t.answer for t in service.state().turns] == ["You are holding a book.", "You are holding a cup."]

    def test_earlier_turns_are_given_to_the_brain_for_follow_ups(self) -> None:
        seen: list[int] = []
        config = ChatConfig(llm_enabled=False)

        class SpyBrain(ChatBrain):
            def reply(self, question, ctx, history=()):  # noqa: ANN001, ANN201
                seen.append(len(history))
                return super().reply(question, ctx, history)

        service = ChatService(config, lambda: ChatContext(now=NOW), SpyBrain(config, None), FakeListener(), FakeTranscriber(), None)
        service.ask_text("hello"); service.wait()
        service.ask_text("what time is it"); service.wait()
        assert seen == [0, 1]

    def test_the_conversation_is_capped_and_can_be_cleared(self) -> None:
        service, _ = make(speaker=FakeSpeaker())
        for i in range(MAX_TURNS + 5):
            service.ask_text(f"what time is it {i}"); service.wait()
        turns = service.state().turns
        assert len(turns) == MAX_TURNS and turns[-1].question.endswith(str(MAX_TURNS + 4))
        service.clear()
        assert service.state().turns == ()


class TestVoiceQuestions:
    def test_the_whole_turn_listen_understand_answer_speak(self) -> None:
        speaker, listener = FakeSpeaker(), FakeListener()
        service, holds = make(listener=listener, speaker=speaker)
        assert service.ask_by_voice() and service.wait()
        state = service.state()
        assert state.turns[0].question == "what am I holding" and state.turns[0].answer == "You are holding a book."
        assert speaker.said == ["You are holding a book."] and state.heard == "what am I holding"
        assert holds == [True, False] and state.error == "" and state.notice == ""

    def test_the_phases_are_visible_while_it_listens(self) -> None:
        listener = FakeListener()
        listener.gate.clear()
        service, _ = make(listener=listener)
        service.ask_by_voice()
        assert listener.entered.wait(2)
        assert service.state().phase == LISTENING and "Listening" in service.state().detail and service.state().busy
        listener.gate.set()
        assert service.wait() and service.state().phase == IDLE

    def test_a_second_question_is_refused_while_one_is_running(self) -> None:
        listener = FakeListener()
        listener.gate.clear()
        service, _ = make(listener=listener)
        assert service.ask_by_voice()
        assert listener.entered.wait(2)
        assert not service.ask_by_voice() and not service.ask_text("what time is it")
        listener.gate.set(); service.wait()

    def test_cancel_stops_listening_without_an_answer(self) -> None:
        listener = FakeListener()
        listener.gate.clear()
        service, holds = make(listener=listener)
        service.ask_by_voice()
        assert listener.entered.wait(2)
        service.cancel()
        assert service.wait()
        state = service.state()
        assert state.turns == () and state.error == "" and holds == [True, False]

    def test_nothing_heard_says_how_loud_the_room_was(self) -> None:
        service, _ = make(listener=FakeListener(recording=None, peak=0.0))
        service.ask_by_voice(); service.wait()
        state = service.state()
        assert state.turns == () and "did not hear anything" in state.notice and "0.000" in state.notice and "muted" in state.notice

    def test_a_loud_room_with_no_words_does_not_blame_the_microphone(self) -> None:
        service, _ = make(listener=FakeListener(recording=None, peak=0.05))
        service.ask_by_voice(); service.wait()
        assert "muted" not in service.state().notice and "try again" in service.state().notice.lower()

    def test_sound_without_words_asks_to_try_again(self) -> None:
        service, _ = make(transcriber=FakeTranscriber(text=""))
        service.ask_by_voice(); service.wait()
        assert "could not make out any words" in service.state().notice and service.state().turns == ()

    def test_a_microphone_problem_is_shown_and_everything_is_released(self) -> None:
        service, holds = make(listener=FakeListener(error=MicError("I could not open the microphone.")))
        service.ask_by_voice(); service.wait()
        assert service.state().error == "I could not open the microphone." and service.state().phase == IDLE and holds == [True, False]

    def test_a_missing_speech_model_is_shown_with_what_to_do(self) -> None:
        service, _ = make(transcriber=FakeTranscriber(error=TranscriberError("The speech model is not on this computer. Set CHAT_WHISPER_AUTO_DOWNLOAD=true"), loaded=False))
        service.ask_by_voice(); service.wait()
        assert "CHAT_WHISPER_AUTO_DOWNLOAD" in service.state().error

    def test_a_recognition_failure_is_shown(self) -> None:
        service, _ = make(transcriber=FakeTranscriber(error=TranscriberError("Speech recognition failed (RuntimeError).")))
        service.ask_by_voice(); service.wait()
        assert "Speech recognition failed" in service.state().error

    def test_the_download_progress_reaches_the_page(self) -> None:
        seen: list[str] = []
        listener = FakeListener()
        service, _ = make(listener=listener, transcriber=FakeTranscriber(loaded=False))
        original = service._set

        def spy(**changes):  # noqa: ANN003
            if "detail" in changes:
                seen.append(changes["detail"])
            original(**changes)

        service._set = spy  # type: ignore[method-assign]
        service.ask_by_voice(); service.wait()
        assert any("Downloading the speech model" in line for line in seen)

    def test_the_model_is_asked_to_load_before_listening_starts(self) -> None:
        order: list[str] = []
        transcriber, listener = FakeTranscriber(loaded=False), FakeListener()
        original_load = transcriber.load
        transcriber.load = lambda: (order.append("load"), original_load())[1]  # type: ignore[method-assign]
        original_listen = listener.listen
        listener.listen = lambda *a, **k: (order.append("listen"), original_listen(*a, **k))[1]  # type: ignore[method-assign]
        service, _ = make(listener=listener, transcriber=transcriber)
        service.ask_by_voice(); service.wait()
        assert order == ["load", "listen"]


class TestSpeaking:
    def test_without_a_working_voice_the_answer_is_still_shown(self) -> None:
        speaker = FakeSpeaker(available=False)
        service, _ = make(speaker=speaker)
        service.ask_text("what time is it"); service.wait()
        state = service.state()
        assert state.turns[0].answer == "It is 3:05 PM." and "voice is not available" in state.notice

    def test_a_busy_voice_is_retried_until_it_is_free(self) -> None:
        speaker = FakeSpeaker(refusals=3)
        service, _ = make(speaker=speaker)
        service.ask_text("what time is it"); service.wait()
        assert speaker.said == ["It is 3:05 PM."]

    def test_no_speaker_at_all_is_fine(self) -> None:
        service = ChatService(ChatConfig(llm_enabled=False), lambda: ChatContext(now=NOW), ChatBrain(ChatConfig(llm_enabled=False), None),
                              FakeListener(), FakeTranscriber(), None)
        service.ask_text("what time is it"); service.wait()
        assert service.state().turns[0].answer == "It is 3:05 PM." and service.state().error == ""


class TestRobustness:
    def test_an_unexpected_failure_is_a_friendly_message_and_releases_everything(self) -> None:
        def broken() -> ChatContext:
            raise RuntimeError("boom")

        service, holds = make(context=broken)
        service.ask_text("what time is it"); service.wait()
        assert "Something went wrong" in service.state().error and holds == [True, False] and not service.state().busy

    def test_after_a_failure_the_next_question_works(self) -> None:
        calls = []

        def flaky() -> ChatContext:
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("boom")
            return ChatContext(now=NOW)

        service, _ = make(context=flaky)
        service.ask_text("what time is it"); service.wait()
        service.ask_text("what time is it"); service.wait()
        state = service.state()
        assert state.error == "" and state.turns[-1].answer == "It is 3:05 PM."

    def test_a_new_question_clears_the_previous_message(self) -> None:
        service, _ = make(listener=FakeListener(recording=None))
        service.ask_by_voice(); service.wait()
        assert service.state().notice
        service.ask_text("what time is it"); service.wait()
        assert service.state().notice == ""

"""The "Talk to the Assistant" section, rendered with Streamlit's in-process ``AppTest`` against a fake chat service.

No microphone, speech model or Ollama server is involved: the page is checked for what it shows for each state
of the conversation and for what it asks the service to do.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.view_models import CHAT_EXAMPLES, SECTIONS, chat_model_line, chat_privacy_note, chat_source_label
from src.chat import rules
from src.chat.brain import SOURCE_MODEL, SOURCE_NONE, SOURCE_RULES, Turn
from src.chat.llm import LlmStatus
from src.chat.service import IDLE, LISTENING, LOADING, SPEAKING, THINKING, ChatState
from tests import dashboard_fakes as fakes

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
import app.dashboard as dash
from tests import dashboard_fakes as fakes

dash.get_worker = lambda: fakes.WORKER
dash.get_chat_service = lambda: fakes.CHAT
dash.get_base_settings = lambda: fakes.BASE["settings"]
dash.get_runtime_flags = lambda: fakes.FLAGS
dash.main()
"""


@pytest.fixture(autouse=True)
def chat(monkeypatch: pytest.MonkeyPatch) -> fakes.FakeChat:
    monkeypatch.setattr("src.utils.logger._configured", True)
    fakes.reset_dashboard_state(auto_start=False)
    return fakes.CHAT


def run_app() -> AppTest:
    return AppTest.from_string(SCRIPT, default_timeout=30).run()


def texts(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [i.value for i in at.info] + [w.value for w in at.warning] + [e.value for e in at.error]
    return "\n".join(parts)


def turn(question: str = "What time is it?", answer: str = "It is ten past three.", source: str = SOURCE_RULES) -> Turn:
    return Turn(question, answer, source)


class TestPlacement:
    def test_the_section_follows_the_voice_assistant(self) -> None:
        titles = [s.title for s in SECTIONS]
        assert titles.index("Talk to the Assistant") == titles.index("Voice Assistant") + 1

    def test_it_has_a_sidebar_link_and_a_heading(self) -> None:
        at = run_app()
        assert not at.exception
        assert any("Talk to the Assistant" in h.value for h in at.header)
        assert any("[Talk to the Assistant](#talk-to-the-assistant)" in m.value for m in at.sidebar.markdown)

    def test_the_voice_assistant_section_points_here_instead_of_saying_it_cannot_hear(self) -> None:
        help_texts = [t.help for t in run_app().toggle if t.label == "Spoken welcome"]
        assert help_texts and "cannot hear" not in help_texts[0] and "next section" in help_texts[0]


class TestControls:
    def test_the_idle_page_offers_voice_typing_and_clearing(self) -> None:
        at = run_app()
        assert not at.exception
        assert at.button(key="chat_voice_btn").label == "Ask by voice"
        assert not at.button(key="chat_voice_btn").disabled
        assert at.button(key="chat_cancel_btn").disabled, "nothing to cancel while idle"
        assert at.button(key="chat_clear_btn").disabled, "nothing to clear yet"
        assert at.text_input(key="chat_text").label == "Or type a question"
        assert at.toggle(key="chat_speak_replies").value is True

    def test_pressing_ask_by_voice_starts_one_voice_turn(self, chat: fakes.FakeChat) -> None:
        at = run_app()
        at.button(key="chat_voice_btn").click().run()
        assert not at.exception
        assert chat.voice_asks == 1 and chat.typed == []

    def test_a_typed_question_is_sent_to_the_service(self, chat: fakes.FakeChat) -> None:
        at = run_app()
        # Inside a form the text is only committed together with the submit click, so both happen in one run.
        at.text_input(key="chat_text").set_value("what do you see")
        at.button(key="chat_ask_btn").click().run()
        assert not at.exception
        assert chat.typed == ["what do you see"]

    def test_the_voice_button_and_the_form_are_locked_while_a_turn_is_running(self, chat: fakes.FakeChat) -> None:
        chat.chat_state = ChatState(phase=LISTENING, detail="Listening. Speak your question.")
        at = run_app()
        assert at.button(key="chat_voice_btn").disabled
        assert at.button(key="chat_ask_btn").disabled
        assert at.text_input(key="chat_text").disabled
        assert not at.button(key="chat_cancel_btn").disabled
        assert at.button(key="chat_clear_btn").disabled, "the conversation cannot be cleared in the middle of an answer"

    def test_cancel_stops_listening(self, chat: fakes.FakeChat) -> None:
        chat.chat_state = ChatState(phase=LISTENING, detail="Listening. Speak your question.")
        at = run_app()
        at.button(key="chat_cancel_btn").click().run()
        assert chat.cancels == 1

    def test_clear_conversation_forgets_the_turns(self, chat: fakes.FakeChat) -> None:
        chat.chat_state = ChatState(turns=(turn(),))
        at = run_app()
        assert not at.button(key="chat_clear_btn").disabled
        at.button(key="chat_clear_btn").click().run()
        assert chat.clears == 1
        assert not at.exception

    def test_the_example_questions_are_listed(self) -> None:
        text = texts(run_app())
        for example in CHAT_EXAMPLES:
            assert example in text


class TestWhatIsShown:
    def test_each_busy_phase_says_what_is_happening(self, chat: fakes.FakeChat) -> None:
        for phase, detail in (
            (LOADING, "Preparing the speech model (the first time takes longer)."),
            (LISTENING, "Listening. Speak your question."),
            (THINKING, "Thinking. A local AI model can take several seconds."),
            (SPEAKING, "Speaking."),
        ):
            chat.chat_state = ChatState(phase=phase, detail=detail)
            at = run_app()
            assert not at.exception
            assert detail in texts(at), phase

    def test_the_conversation_is_drawn_as_chat_messages(self, chat: fakes.FakeChat) -> None:
        chat.chat_state = ChatState(turns=(turn(), turn("How are you?", "Fine, thanks.", SOURCE_MODEL)))
        at = run_app()
        assert not at.exception
        body = texts(at)
        for line in ("What time is it?", "It is ten past three.", "How are you?", "Fine, thanks."):
            assert line in body
        assert [m.name for m in at.chat_message] == ["user", "assistant", "user", "assistant"]

    def test_the_words_just_heard_are_shown_while_the_answer_is_being_worked_out(self, chat: fakes.FakeChat) -> None:
        chat.chat_state = ChatState(phase=THINKING, detail="Thinking.", heard="what am I holding")
        at = run_app()
        assert "what am I holding" in texts(at)
        assert [m.name for m in at.chat_message] == ["user", "assistant"]

    def test_every_answer_says_where_it_came_from(self, chat: fakes.FakeChat) -> None:
        chat.chat_state = ChatState(turns=(turn(source=SOURCE_RULES), turn(source=SOURCE_MODEL), turn(source=SOURCE_NONE)))
        body = texts(run_app())
        for source in (SOURCE_RULES, SOURCE_MODEL, SOURCE_NONE):
            assert chat_source_label(source) in body

    def test_a_notice_and_an_error_are_shown_when_idle(self, chat: fakes.FakeChat) -> None:
        chat.chat_state = ChatState(notice="I did not hear anything.", error="No microphone was found.")
        at = run_app()
        assert [w.value for w in at.warning] == ["I did not hear anything."]
        assert [e.value for e in at.error] == ["No microphone was found."]

    def test_a_stale_notice_is_not_shown_while_a_new_turn_runs(self, chat: fakes.FakeChat) -> None:
        chat.chat_state = ChatState(phase=LISTENING, detail="Listening.", notice="old notice", error="old error")
        at = run_app()
        assert not at.warning and not at.error

    def test_an_empty_conversation_draws_no_chat_box(self) -> None:
        assert len(run_app().chat_message) == 0


class TestOllamaLine:
    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            (LlmStatus("ready", "Ollama is running with llama3.2."), "Ollama is running with llama3.2."),
            (LlmStatus("no_server", "Ollama is not running on this computer (refused)."), "Ollama is not running"),
            (LlmStatus("no_model", "Ollama is running but has no model called llama3.2. Run: ollama pull llama3.2"), "ollama pull llama3.2"),
            (LlmStatus("off", "The local AI model is switched off."), "switched off"),
        ],
    )
    def test_the_page_says_whether_open_questions_can_be_answered(self, chat: fakes.FakeChat, status: LlmStatus, expected: str) -> None:
        chat.llm = status
        assert expected in texts(run_app())
        assert expected in chat_model_line(status)

    def test_a_missing_server_points_to_the_free_app(self) -> None:
        line = chat_model_line(LlmStatus("no_server", "Ollama is not running."))
        assert "free Ollama app" in line


class TestSettingsReachTheService:
    def test_the_speak_toggle_changes_the_chat_settings(self, chat: fakes.FakeChat) -> None:
        at = run_app()
        assert chat.configs and chat.configs[-1].speak_replies is True
        at.toggle(key="chat_speak_replies").set_value(False).run()
        assert not at.exception
        assert chat.configs[-1].speak_replies is False

    def test_an_unchanged_page_does_not_resend_the_settings(self, chat: fakes.FakeChat) -> None:
        at = run_app()
        sent = len(chat.configs)
        at.button(key="chat_voice_btn").click().run()
        assert len(chat.configs) == sent

    def test_the_voice_sliders_reach_the_chat_voice(self, chat: fakes.FakeChat) -> None:
        at = run_app()
        assert chat.voices
        at.slider(key="speech_rate").set_value(120).run()
        assert chat.voices[-1].speech_rate == 120

    def test_the_name_box_is_passed_on_so_answers_use_the_new_name(self, chat: fakes.FakeChat) -> None:
        at = run_app()
        at.text_input(key="user_name").set_value("Sara").run()
        assert chat.user_name == "Sara"

    def test_it_can_be_switched_off_in_the_configuration(self, chat: fakes.FakeChat) -> None:
        fakes.BASE["settings"] = fakes.base_settings(CAMERA_AUTO_START="false", CHAT_ENABLED="false")
        at = run_app()
        assert not at.exception
        assert "switched off (`CHAT_ENABLED=false`" in texts(at)
        assert not [b for b in at.button if b.key == "chat_voice_btn"]
        assert chat.configs == [] and chat.voice_asks == 0


class TestPrivacyNote:
    def test_the_page_says_what_happens_to_the_sound(self) -> None:
        body = texts(run_app())
        for fact in ("not saved, recorded or sent anywhere", "English only", "about 280 MB", "only while you press"):
            assert fact in body

    def test_the_download_sentence_follows_the_setting(self) -> None:
        assert "downloads the speech model once" in chat_privacy_note(True)
        assert "not downloaded automatically" in chat_privacy_note(False)
        assert "280 MB" not in chat_privacy_note(False)


class TestTheRealService:
    """``get_chat_service`` wires the real pieces together; a typed question needs no microphone and no model."""

    @pytest.fixture
    def real(self):
        from app.dashboard import build_chat_service

        base = fakes.base_settings(CAMERA_AUTO_START="false", CHAT_SPEAK_REPLIES="false", CHAT_LLM_ENABLED="false")
        service = build_chat_service(base, fakes.WORKER)
        yield service
        service.close()

    def test_it_is_built_without_opening_the_microphone_or_loading_the_model(self, real) -> None:
        assert not real.state().busy and real._transcriber.loaded is False

    def test_a_typed_question_is_answered_from_the_live_numbers_and_the_camera_voice_is_held(self, real) -> None:
        fakes.WORKER.state = running_state()
        real.user_name = "Sara"
        assert real.ask_text("what is my name")
        assert real.wait(10.0)
        state = real.state()
        assert state.error == "" and len(state.turns) == 1
        assert "Sara" in state.turns[0].answer and state.turns[0].source == SOURCE_RULES
        assert fakes.WORKER.holds == [True, False], "the camera's own voice is held for the turn and released after it"

    def test_a_question_about_the_camera_uses_what_the_worker_sees(self, real) -> None:
        fakes.WORKER.state = running_state()
        real.ask_text("am I focused")
        assert real.wait(10.0)
        assert "focused" in real.state().turns[0].answer.lower()

    def test_with_the_model_switched_off_an_open_question_gets_an_honest_answer(self, real) -> None:
        real.ask_text("explain how photosynthesis works")
        assert real.wait(10.0)
        answered = real.state().turns[0]
        assert answered.source == SOURCE_NONE and answered.answer.startswith(rules.NOT_UNDERSTOOD)


def running_state():
    from src.core.focus_engine import FocusState
    from src.core.worker import STATUS_RUNNING, WorkerState

    result = fakes.make_result(fakes.make_snapshot(FocusState.FOCUSED))
    return WorkerState(status=STATUS_RUNNING, result=result)

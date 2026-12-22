"""One conversation turn at a time, on a background thread: listen, understand, answer, speak.

The dashboard only *starts* a turn and *reads* the state; it never waits.  The state is an immutable snapshot, so
it can be read from any thread.  The conversation is kept in memory only (nothing is written to disk) and is
gone when the program ends or when you press *Clear conversation*.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol

from src.chat.brain import SOURCE_NONE, ChatBrain, Turn
from src.chat.context import ChatContext
from src.chat.listener import MicError, MicListener
from src.chat.llm import LlmStatus
from src.chat.transcriber import TranscriberError, WhisperTranscriber
from src.utils.config import AlertConfig, ChatConfig

logger = logging.getLogger(__name__)

IDLE = "idle"
LOADING = "loading"  # the speech model is being fetched or prepared
LISTENING = "listening"
THINKING = "thinking"
SPEAKING = "speaking"

MAX_TURNS = 30  # the conversation shown; older turns are dropped
_SPEAK_RETRY_SECONDS = 4.0
_SPEAK_WAIT_SECONDS = 45.0


class Speaker(Protocol):
    """What the service needs to talk (``VoiceAlertManager`` fits)."""

    @property
    def available(self) -> bool: ...
    def start(self, wait_seconds: float = ...) -> bool: ...
    def say(self, text: str) -> bool: ...
    def wait_until_done(self, timeout: float = ...) -> bool: ...


@dataclass(frozen=True)
class ChatState:
    """What the dashboard shows.

    Attributes:
        phase: ``idle``, ``loading``, ``listening``, ``thinking`` or ``speaking``.
        detail: One friendly line about what is happening now ("Listening. Speak your question.").
        heard: The words recognised for the question being answered.
        notice: Something that is not an error but worth saying ("I did not hear anything.").
        error: What went wrong, written for the user ("" when all is well).
        turns: The conversation, oldest first.
    """

    phase: str = IDLE
    detail: str = ""
    heard: str = ""
    notice: str = ""
    error: str = ""
    turns: tuple[Turn, ...] = ()

    @property
    def busy(self) -> bool:
        return self.phase != IDLE


class ChatService:
    """Runs conversation turns.

    Args:
        config: Chat settings.
        context: Returns the facts to answer from (called once per question, on the turn's thread).
        brain: Turns a question into a reply.
        listener: Records a spoken question.
        transcriber: Turns the recording into text.
        speaker: Says the reply (``None`` or unavailable = text only).
        hold_voice: Called with ``True`` while a turn is running and ``False`` after it, so that the rest of the
            app stays quiet and the microphone never hears it.
    """

    def __init__(
        self,
        config: ChatConfig,
        context: Callable[[], ChatContext],
        brain: ChatBrain,
        listener: MicListener,
        transcriber: WhisperTranscriber,
        speaker: Speaker | None = None,
        hold_voice: Callable[[bool], None] | None = None,
    ) -> None:
        self._config = config
        self._context = context
        self._brain = brain
        self._listener = listener
        self._transcriber = transcriber
        self._speaker = speaker
        self._hold_voice = hold_voice or (lambda hold: None)
        self._lock = threading.Lock()
        self._state = ChatState()
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        self.user_name = ""  # who the answers address; the dashboard keeps it in step with the name box
        transcriber.set_state_listener(self._on_model_state)  # progress of the one-time download

    # ------------------------------------------------------------------ #
    # UI-side API
    # ------------------------------------------------------------------ #
    def state(self) -> ChatState:
        with self._lock:
            return self._state

    def update_config(self, config: ChatConfig) -> None:
        self._config = config
        self._brain.update_config(config)
        self._listener.update_config(config)
        self._transcriber.update_config(config)

    def update_voice(self, alerts: AlertConfig) -> None:
        """Apply new speech speed and volume to the voice that reads the answers."""
        update = getattr(self._speaker, "update_config", None)
        if update is not None:
            update(alerts)

    def llm_status(self) -> LlmStatus:
        """Whether open questions can be answered right now (the local AI model is reachable)."""
        return self._brain.llm_status()

    def ask_by_voice(self) -> bool:
        """Listen for a question.  Returns ``False`` if a turn is already running."""
        return self._start(self._voice_turn)

    def ask_text(self, text: str) -> bool:
        """Answer a typed question.  Returns ``False`` if a turn is already running or the text is empty."""
        text = " ".join(text.split())
        if not text:
            return False
        return self._start(lambda: self._answer(text))

    def cancel(self) -> None:
        """Stop listening (a sentence already being spoken is finished)."""
        self._cancel.set()

    def clear(self) -> None:
        """Forget the conversation."""
        with self._lock:
            self._state = replace(self._state, turns=(), heard="", notice="", error="")

    def wait(self, timeout: float = 30.0) -> bool:
        """Wait for the running turn to finish (for tests and scripts).  ``True`` if nothing is running."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return not self.state().busy

    def close(self) -> None:
        self.cancel()
        self.wait(5.0)
        self._transcriber.close()
        stop = getattr(self._speaker, "stop", None)
        if stop is not None:
            stop()

    # ------------------------------------------------------------------ #
    # Turns (background thread)
    # ------------------------------------------------------------------ #
    def _start(self, target: Callable[[], None]) -> bool:
        with self._lock:
            if self._state.busy:
                return False
            self._cancel.clear()
            self._state = replace(self._state, phase=LOADING, detail="Starting.", heard="", notice="", error="")
            self._thread = threading.Thread(target=self._run, args=(target,), name="chat-turn", daemon=True)
            self._thread.start()
        return True

    def _run(self, target: Callable[[], None]) -> None:
        self._hold_voice(True)
        try:
            target()
        except (MicError, TranscriberError) as exc:
            self._set(error=str(exc))
        except Exception:  # last line of defence: report it in the page instead of dying silently
            logger.exception("Chat turn failed")
            self._set(error="Something went wrong while answering. The details are in the log.")
        finally:
            self._hold_voice(False)
            self._set(phase=IDLE, detail="")

    def _voice_turn(self) -> None:
        self._set(phase=LOADING, detail="Preparing the speech model (the first time takes longer)." if not self._transcriber.loaded else "Getting ready.")
        self._transcriber.load()
        if self._cancel.is_set():
            return
        self._set(phase=LISTENING, detail="Listening. Speak your question.")
        recording = self._listener.listen(self._cancel, self._on_listen_phase)
        if self._cancel.is_set():
            return
        if recording is None:
            loudest = self._listener.last_peak
            self._set(notice=(
                "I did not hear anything. "
                + (f"The loudest sound was {loudest:.3f} (speech is usually above 0.02); is the microphone muted or too far away?" if loudest < 0.02 else "Please try again.")
            ))
            return
        self._set(phase=THINKING, detail="Understanding what you said.")
        text = self._transcriber.transcribe(recording.audio)
        del recording  # the sound is not kept
        if not text:
            self._set(notice="I could not make out any words. Please try again, a little closer to the microphone.")
            return
        self._answer(text)

    def _answer(self, text: str) -> None:
        self._set(phase=THINKING, detail="Thinking. A local AI model can take several seconds.", heard=text)
        history = self.state().turns
        reply = self._brain.reply(text, self._context(), history)
        turn = Turn(question=text, answer=reply.text, source=reply.source)
        with self._lock:
            self._state = replace(self._state, turns=(*self._state.turns, turn)[-MAX_TURNS:])
        if self._config.speak_replies:
            self._speak(reply.text)

    def _speak(self, text: str) -> None:
        speaker = self._speaker
        if speaker is None:
            return
        self._set(phase=SPEAKING, detail="Speaking.")
        if not speaker.available and not speaker.start():
            self._set(notice="The voice is not available on this computer, so the answer is shown only as text.")
            return
        deadline = time.monotonic() + _SPEAK_RETRY_SECONDS
        while not speaker.say(text):  # refused while another sentence is still being spoken
            if time.monotonic() > deadline:
                self._set(notice="The voice was busy, so the answer is shown only as text.")
                return
            time.sleep(0.1)
        speaker.wait_until_done(_SPEAK_WAIT_SECONDS)

    # ------------------------------------------------------------------ #
    def _on_listen_phase(self, phase: str) -> None:
        self._set(detail="I hear you." if phase == "speaking" else "Listening. Speak your question.")

    def _on_model_state(self, state: str, detail: str) -> None:
        self._set(phase=LOADING, detail=detail + ".")

    def _set(self, **changes: object) -> None:
        with self._lock:
            self._state = replace(self._state, **changes)

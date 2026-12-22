"""Rules first, then the local AI model, then an honest "I do not know"."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass

from src.chat import rules
from src.chat.context import ChatContext
from src.chat.llm import LlmError, LlmStatus, OllamaClient
from src.utils.config import ChatConfig

logger = logging.getLogger(__name__)

HISTORY_TURNS = 4  # earlier turns sent to the model for follow-up questions

SOURCE_RULES = "rules"
SOURCE_MODEL = "model"
SOURCE_NONE = "none"


@dataclass(frozen=True)
class Turn:
    """One question and its answer."""

    question: str
    answer: str
    source: str  # SOURCE_RULES | SOURCE_MODEL | SOURCE_NONE


@dataclass(frozen=True)
class Reply:
    """What to show and say, and where it came from."""

    text: str
    source: str


def clean_for_speech(text: str) -> str:
    """One plain line: markdown marks, list bullets, emoji and line breaks removed."""
    text = re.sub(r"[*_`#>~]+", "", text)
    text = re.sub(r"(?m)^\s*(?:[-+]|\d+[.)])\s+", "", text)
    text = text.encode("ascii", "ignore").decode("ascii")  # the offline voice reads symbols and emoji aloud as noise
    return re.sub(r"\s+", " ", text).strip()


def trim_to_words(text: str, max_words: int) -> str:
    """At most ``max_words`` words, cut back to the end of a sentence when there is one."""
    words = text.split()
    if len(words) <= max_words:
        return text
    cut = " ".join(words[:max_words])
    end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    if end >= len(cut) // 3:
        return cut[: end + 1]
    return cut.rstrip(",;:") + "."


def facts_for(ctx: ChatContext) -> str:
    """The lines of true facts the model may use (it is told to use nothing else about the user)."""
    lines = [f"Local time: {ctx.now:%A %d %B %Y, %I:%M %p}."]
    if ctx.user_name.strip():
        lines.append(f"The user's name is {ctx.user_name.strip()}.")
    if not ctx.camera_on:
        lines.append("The camera is off, so nothing about the user can be seen right now.")
        return "\n".join(lines)
    lines.append(f"Focus state: {ctx.state} for {rules.spoken_duration(ctx.state_seconds)} (judged from head direction and eye closure only).")
    lines.append("A face is visible." if ctx.face_present else "No face is visible.")
    lines.append(ctx.holding or "No object is held in the hand.")
    if ctx.other_objects:
        lines.append(f"Other objects in view: {', '.join(ctx.other_objects)}.")
    if ctx.session_active:
        lines.append(
            f"Session: {rules.spoken_duration(ctx.session_seconds)} long, focused {round(ctx.focus_percent)} percent, "
            f"lost focus {ctx.distraction_events} times."
        )
    return "\n".join(lines)


class ChatBrain:
    """Turns a question into a reply.

    Args:
        config: Chat settings (answer length, model).
        llm: The local model client; ``None`` means built-in answers only.
    """

    def __init__(self, config: ChatConfig, llm: OllamaClient | None = None) -> None:
        self._config = config
        self._llm = llm

    def update_config(self, config: ChatConfig) -> None:
        self._config = config
        if self._llm is not None:
            self._llm.update_config(config)

    def llm_status(self) -> LlmStatus:
        """Whether open questions can be answered (shown in the dashboard)."""
        if self._llm is None:
            return LlmStatus("off", "The local AI model is switched off.")
        return self._llm.status()

    def reply(self, question: str, ctx: ChatContext, history: Sequence[Turn] = ()) -> Reply:
        """Answer ``question``.  Never raises: a model failure becomes an honest sentence."""
        exact = rules.answer(question, ctx)
        if exact is not None:
            return Reply(exact, SOURCE_RULES)
        status = self.llm_status()
        if self._llm is None or not status.ready:
            hint = ""
            if status.kind == "no_server":
                hint = " For other questions, start Ollama on this computer."
            elif status.kind == "no_model":
                hint = f" {status.detail}"
            return Reply(rules.NOT_UNDERSTOOD + hint, SOURCE_NONE)
        try:
            raw = self._llm.complete(self._system_prompt(ctx), self._history_pairs(history), question)
        except LlmError as exc:
            logger.warning("Local model failed: %s", exc)
            return Reply("I could not get an answer from the local AI model just now. " + rules.NOT_UNDERSTOOD, SOURCE_NONE)
        text = trim_to_words(clean_for_speech(raw), self._config.llm_max_words)
        if not text:
            return Reply(rules.NOT_UNDERSTOOD, SOURCE_NONE)
        return Reply(text, SOURCE_MODEL)

    # ------------------------------------------------------------------ #
    def _system_prompt(self, ctx: ChatContext) -> str:
        return (
            "You are the voice of the Smart Desk Focus Assistant, a helper that runs on the user's own computer "
            "and watches their desk focus through a webcam. "
            f"Answer in at most {self._config.llm_max_words} words of plain spoken English: no lists, no markdown, "
            "no emoji. Be warm and direct. "
            "About the camera and the user's session, use ONLY the facts below; never invent what the user is doing, "
            "holding or feeling, and never claim to know where their eyes are looking. "
            "If you do not know something, say so briefly.\n\nFACTS\n" + facts_for(ctx)
        )

    @staticmethod
    def _history_pairs(history: Sequence[Turn]) -> list[tuple[str, str]]:
        return [(turn.question, turn.answer) for turn in history[-HISTORY_TURNS:] if turn.source != SOURCE_NONE]

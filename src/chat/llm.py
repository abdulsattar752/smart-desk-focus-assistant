"""A small client for a local AI model served by Ollama (https://ollama.com), for questions the rules cannot answer.

Privacy: the address must be this computer (``ChatConfig`` refuses anything else), requests bypass any system
proxy, nothing is sent unless the model server is running locally, and no account or key is involved.  Only
the question, the last few turns and a few lines of facts about the camera and session are sent - never a
picture, never audio.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass

from src.utils.config import ChatConfig

logger = logging.getLogger(__name__)

STATUS_CACHE_SECONDS = 5.0
_STATUS_TIMEOUT_SECONDS = 1.5


class LlmError(Exception):
    """The local model could not answer (not running, no such model, too slow, or an unusable reply)."""


@dataclass(frozen=True)
class LlmStatus:
    """Whether open questions can be answered right now."""

    kind: str  # "ready" | "off" | "no_server" | "no_model"
    detail: str

    @property
    def ready(self) -> bool:
        return self.kind == "ready"


def resolve_model(installed: Sequence[str], wanted: str) -> str | None:
    """The exact installed name for ``wanted``, or ``None``.

    Ollama lists models with a tag (``llama3.2:3b``) and answers a request only for a name it has: a plain
    ``llama3.2`` means ``llama3.2:latest``, which is a different download.  So a plain name is matched to an
    installed tag (``:latest`` first), and the *tagged* name is what gets sent.
    """
    if wanted in installed:
        return wanted
    if ":" in wanted:
        return None  # a tag was asked for: only that exact one will do
    tagged = sorted(name for name in installed if name.split(":")[0] == wanted)
    if f"{wanted}:latest" in tagged:
        return f"{wanted}:latest"
    return tagged[0] if tagged else None


class OllamaClient:
    """Talks to a local Ollama server over HTTP (standard library only).

    Args:
        config: Address, model name, time limit and answer length.
        clock: Monotonic clock (tests pass a fake).
    """

    def __init__(self, config: ChatConfig, clock=time.monotonic) -> None:  # noqa: ANN001
        self._config = config
        self._clock = clock
        # An empty ProxyHandler means "no proxy": a company or VPN proxy must never see local traffic.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._status: LlmStatus | None = None
        self._status_at = float("-inf")
        self._model: str | None = None  # the installed name the chosen model resolved to

    def update_config(self, config: ChatConfig) -> None:
        self._config = config
        self._status = None
        self._model = None

    # ------------------------------------------------------------------ #
    def status(self) -> LlmStatus:
        """Is the model server running and does it have the chosen model?  Cached for a few seconds."""
        config = self._config
        if not config.llm_enabled:
            return LlmStatus("off", "The local AI model is switched off.")
        now = self._clock()
        if self._status is not None and now - self._status_at < STATUS_CACHE_SECONDS:
            return self._status
        try:
            tags = self._get_json("/api/tags", _STATUS_TIMEOUT_SECONDS)
        except LlmError as exc:
            self._status = LlmStatus("no_server", f"Ollama is not running on this computer ({exc}).")
            self._model = None
        else:
            names = [str(item.get("name", "")) for item in tags.get("models", []) if isinstance(item, dict)]
            wanted = config.llm_model.strip()
            self._model = resolve_model(names, wanted)
            if self._model is not None:
                self._status = LlmStatus("ready", f"Ollama is running with {self._model}.")
            else:
                self._status = LlmStatus("no_model", f"Ollama is running but has no model called {wanted}. Run: ollama pull {wanted}")
        self._status_at = now
        return self._status

    def complete(self, system: str, history: Sequence[tuple[str, str]], question: str) -> str:
        """The model's answer.

        Args:
            system: Instructions and the facts it may use.
            history: Earlier ``(question, answer)`` turns, oldest first.
            question: What was just asked.

        Raises:
            LlmError: if the model cannot answer.
        """
        config = self._config
        status = self.status()  # also finds the installed name of the model (cached, so this is free after the first)
        if not status.ready:
            raise LlmError(status.detail)
        messages = [{"role": "system", "content": system}]
        for asked, replied in history:
            messages.append({"role": "user", "content": asked})
            messages.append({"role": "assistant", "content": replied})
        messages.append({"role": "user", "content": question})
        body = {
            "model": self._model or config.llm_model,
            "messages": messages,
            "stream": False,
            "keep_alive": "10m",
            "options": {"temperature": 0.4, "num_predict": max(24, round(config.llm_max_words * 2.2))},
        }
        try:
            reply = self._post_json("/api/chat", body, config.llm_timeout_seconds)
        except LlmError:
            self._status = None  # something changed (model removed, server restarted): look again next time
            raise
        message = reply.get("message")
        text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise LlmError("the model returned an empty answer")
        return text

    # ------------------------------------------------------------------ #
    def _get_json(self, path: str, timeout: float) -> dict:
        return self._open(urllib.request.Request(self._config.llm_url.rstrip("/") + path), timeout)

    def _post_json(self, path: str, body: dict, timeout: float) -> dict:
        request = urllib.request.Request(
            self._config.llm_url.rstrip("/") + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return self._open(request, timeout)

    def _open(self, request: urllib.request.Request, timeout: float) -> dict:
        try:
            with self._opener.open(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise LlmError(f"the model server answered with error {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            raise LlmError(str(getattr(exc, "reason", exc)) or exc.__class__.__name__) from exc
        except ValueError as exc:
            raise LlmError("the model server sent something unreadable") from exc
        if not isinstance(payload, dict):
            raise LlmError("the model server sent something unexpected")
        return payload

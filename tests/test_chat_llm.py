"""The local-model client (``src/chat/llm.py``) against a fake Ollama on this computer: no real model is involved."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from src.chat.llm import LlmError, OllamaClient
from src.utils.config import ChatConfig, ConfigError


class FakeOllama:
    """A tiny HTTP server that records what it is sent and answers like Ollama."""

    def __init__(self, models=("llama3.2:3b",), answer="Take a short walk.", status=200, delay=0.0, raw=None) -> None:
        self.models, self.answer, self.status, self.delay, self.raw = list(models), answer, status, delay, raw
        self.requests: list[tuple[str, str, dict | None]] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # noqa: ANN002
                pass

            def _send(self, code: int, payload: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self) -> None:  # noqa: N802
                owner.requests.append(("GET", self.path, None))
                self._send(200, json.dumps({"models": [{"name": name} for name in owner.models]}).encode())

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.requests.append(("POST", self.path, body))
                # Like the real server: a plain name means ":latest", and a model that is not installed is a 404.
                installed = {name if ":" in name else name + ":latest" for name in owner.models}
                asked = str(body.get("model", ""))
                if (asked if ":" in asked else asked + ":latest") not in installed:
                    self._send(404, json.dumps({"error": f"model '{asked}' not found"}).encode())
                    return
                if owner.delay:
                    import time

                    time.sleep(owner.delay)
                if owner.raw is not None:
                    self._send(owner.status, owner.raw)
                else:
                    self._send(owner.status, json.dumps({"message": {"role": "assistant", "content": owner.answer}}).encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def server():
    fake = FakeOllama()
    yield fake
    fake.close()


def client_for(fake: FakeOllama, **changes) -> OllamaClient:
    return OllamaClient(ChatConfig(llm_url=fake.url, **changes))


class TestStatus:
    def test_ready_when_the_model_is_installed(self, server: FakeOllama) -> None:
        status = client_for(server, llm_model="llama3.2").status()
        assert status.ready and status.kind == "ready"

    def test_a_tagged_name_matches_the_plain_name_and_the_other_way_round(self) -> None:
        for installed, wanted in (("llama3.2:3b", "llama3.2"), ("llama3.2:3b", "llama3.2:3b"), ("llama3.2", "llama3.2")):
            fake = FakeOllama(models=(installed,))
            try:
                assert client_for(fake, llm_model=wanted).status().ready, (installed, wanted)
            finally:
                fake.close()

    def test_the_status_names_the_installed_model(self, server: FakeOllama) -> None:
        assert "llama3.2:3b" in client_for(server, llm_model="llama3.2").status().detail

    @pytest.mark.parametrize(
        ("installed", "wanted", "expected"),
        [
            (["llama3.2:3b"], "llama3.2", "llama3.2:3b"),
            (["llama3.2:3b", "llama3.2:latest"], "llama3.2", "llama3.2:latest"),
            (["llama3.2:3b", "llama3.2:1b"], "llama3.2", "llama3.2:1b"),
            (["llama3.2:3b"], "llama3.2:3b", "llama3.2:3b"),
            (["llama3.2:3b"], "llama3.2:1b", None),
            (["llama3.2:3b"], "llama3", None),
            (["hf.co/user/model:Q4_K_M"], "hf.co/user/model", "hf.co/user/model:Q4_K_M"),
            ([], "llama3.2", None),
        ],
    )
    def test_a_model_name_is_resolved_to_an_installed_tag(self, installed, wanted, expected) -> None:
        from src.chat.llm import resolve_model

        assert resolve_model(installed, wanted) == expected

    def test_a_different_model_is_reported_with_the_command_to_get_it(self) -> None:
        fake = FakeOllama(models=("mistral:7b",))
        try:
            status = client_for(fake, llm_model="llama3.2").status()
        finally:
            fake.close()
        assert status.kind == "no_model" and "ollama pull llama3.2" in status.detail

    def test_a_server_that_is_not_running_is_reported_not_raised(self) -> None:
        fake = FakeOllama()
        url = fake.url
        fake.close()
        status = OllamaClient(ChatConfig(llm_url=url)).status()
        assert status.kind == "no_server" and not status.ready

    def test_switched_off_never_touches_the_network(self, server: FakeOllama) -> None:
        status = client_for(server, llm_enabled=False).status()
        assert status.kind == "off" and server.requests == []

    def test_the_answer_is_remembered_for_a_few_seconds_then_asked_again(self, server: FakeOllama) -> None:
        now = [100.0]
        client = OllamaClient(ChatConfig(llm_url=server.url), clock=lambda: now[0])
        client.status(); client.status()
        assert len(server.requests) == 1
        now[0] += 6.0
        client.status()
        assert len(server.requests) == 2


class TestComplete:
    def test_asking_a_model_that_is_not_installed_is_an_error_before_any_chat_request(self) -> None:
        fake = FakeOllama(models=("mistral:7b",))
        try:
            with pytest.raises(LlmError, match="no model called llama3.2"):
                client_for(fake).complete("s", [], "q")
            assert [r for r in fake.requests if r[0] == "POST"] == []
        finally:
            fake.close()

    def test_a_failed_request_makes_the_next_status_look_again(self) -> None:
        fake = FakeOllama()
        try:
            client = client_for(fake)
            assert client.status().ready
            fake.models = ["mistral:7b"]  # the model was removed while the app ran
            with pytest.raises(LlmError):
                client.complete("s", [], "q")
            assert client.status().kind == "no_model"
        finally:
            fake.close()

    def test_it_sends_the_facts_the_history_and_the_question(self, server: FakeOllama) -> None:
        reply = client_for(server).complete("SYSTEM TEXT", [("hi", "hello")], "should I take a break?")
        assert reply == "Take a short walk."
        method, path, body = server.requests[-1]
        assert (method, path) == ("POST", "/api/chat")
        assert body["model"] == "llama3.2:3b", "the installed tag is sent, not the plain name Ollama would read as :latest"
        assert body["stream"] is False
        assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
        assert body["messages"][0]["content"] == "SYSTEM TEXT" and body["messages"][-1]["content"] == "should I take a break?"

    def test_the_answer_length_is_capped_in_tokens_too(self, server: FakeOllama) -> None:
        client_for(server, llm_max_words=40).complete("s", [], "q")
        assert server.requests[-1][2]["options"]["num_predict"] == 88

    def test_a_system_proxy_is_never_used_for_a_local_model(self, server: FakeOllama, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")  # a dead proxy: a request that used it would fail
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
        assert client_for(server).complete("s", [], "q") == "Take a short walk."

    @pytest.mark.parametrize("raw", [b"not json", b"[1, 2]", json.dumps({"message": {"content": "  "}}).encode(), json.dumps({}).encode()])
    def test_an_unusable_reply_is_an_error_not_a_crash(self, raw: bytes) -> None:
        fake = FakeOllama(raw=raw)
        try:
            with pytest.raises(LlmError):
                client_for(fake).complete("s", [], "q")
        finally:
            fake.close()

    def test_a_server_error_is_an_error(self) -> None:
        fake = FakeOllama(status=500, raw=b"{}")
        try:
            with pytest.raises(LlmError, match="500"):
                client_for(fake).complete("s", [], "q")
        finally:
            fake.close()

    def test_a_slow_model_times_out_instead_of_hanging(self) -> None:
        fake = FakeOllama(delay=2.0)
        try:
            with pytest.raises(LlmError):
                OllamaClient(ChatConfig(llm_url=fake.url, llm_timeout_seconds=1.0)).complete("s", [], "q")
        finally:
            fake.close()


class TestOnlyThisComputer:
    @pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://localhost:11434", "http://[::1]:11434", "https://127.0.0.1:11434"])
    def test_loopback_addresses_are_accepted(self, url: str) -> None:
        assert ChatConfig(llm_url=url).llm_url == url

    @pytest.mark.parametrize("url", [
        "http://192.168.1.20:11434", "http://example.com", "http://ollama.internal:11434", "http://127.0.0.1.evil.com:11434",
        "http://localhost.evil.com", "ftp://127.0.0.1", "127.0.0.1:11434", "", "http://",
    ])
    def test_anything_else_is_refused(self, url: str) -> None:
        with pytest.raises(ConfigError, match="CHAT_LLM_URL"):
            ChatConfig(llm_url=url)

    def test_it_can_also_be_set_from_the_environment_with_the_same_rule(self) -> None:
        from src.utils.config import load_settings

        assert load_settings(env_file=None, environ={"CHAT_LLM_URL": "http://localhost:1234"}).chat.llm_url == "http://localhost:1234"
        with pytest.raises(ConfigError):
            load_settings(env_file=None, environ={"CHAT_LLM_URL": "http://10.0.0.5:11434"})


class TestChatConfig:
    def test_defaults_are_private_and_sensible(self) -> None:
        config = ChatConfig()
        assert config.enabled and config.speak_replies and config.llm_enabled
        assert config.llm_url == "http://127.0.0.1:11434" and config.llm_model == "llama3.2"
        assert config.whisper_model == "openai/whisper-base.en" and config.mic_index == -1

    @pytest.mark.parametrize("field, value", [
        ("llm_timeout_seconds", 0.5), ("llm_max_words", 5), ("llm_max_words", 500), ("mic_index", -2),
        ("wait_for_speech_seconds", 0.1), ("max_speech_seconds", 1.0), ("max_speech_seconds", 29.0),
        ("end_of_speech_seconds", 0.1), ("end_of_speech_seconds", 5.0), ("llm_model", " "), ("whisper_model", ""),
    ])
    def test_out_of_range_values_are_rejected(self, field: str, value: object) -> None:
        with pytest.raises(ConfigError, match=field.upper()):
            ChatConfig(**{field: value})

"""The open-vocabulary model process: message format, server loop and the client the camera loop uses.

No real model is loaded.  The server runs a ``FakeBackend`` that "finds" a bottle in every picture; most
tests connect client and server with in-process pipes, and one test starts the **real** server script as a
child process to prove the pipes, priority and shutdown work end to end.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from src.detection import openvocab_client as client_module
from src.detection.openvocab import model_labels, select_hits
from src.detection.openvocab_client import (
    STATE_ERROR,
    STATE_OFF,
    STATE_READY,
    OpenVocabClient,
)
from src.detection.openvocab_ipc import MAX_PAYLOAD_BYTES, ProtocolError, recv_message, send_message
from src.detection.openvocab_server import FakeBackend, serve
from src.utils.config import OpenVocabConfig

PICTURE = np.full((120, 160, 3), 90, dtype=np.uint8)


# --------------------------------------------------------------------------- #
# Message format
# --------------------------------------------------------------------------- #
class TestMessages:
    def roundtrip(self, kind="detect", fields=None, arrays=None):
        buffer = io.BytesIO()
        send_message(buffer, kind, fields, arrays)
        buffer.seek(0)
        return recv_message(buffer)

    def test_fields_and_arrays_survive_a_round_trip(self) -> None:
        image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        scores = np.linspace(-1, 1, 6, dtype=np.float32).reshape(2, 3)
        kind, fields, arrays = self.roundtrip("result", {"token": 7, "seconds": 1.5}, [image, scores])
        assert (kind, fields) == ("result", {"token": 7, "seconds": 1.5})
        assert np.array_equal(arrays[0], image) and np.array_equal(arrays[1], scores)
        assert arrays[0].dtype == np.uint8 and arrays[1].dtype == np.float32

    def test_a_message_without_arrays_and_several_messages_in_a_row(self) -> None:
        buffer = io.BytesIO()
        send_message(buffer, "state", {"state": "ready"})
        send_message(buffer, "stop")
        buffer.seek(0)
        assert recv_message(buffer)[0] == "state"
        assert recv_message(buffer)[0] == "stop"
        assert recv_message(buffer) is None, "a closed stream reads as None"

    def test_a_cut_off_message_is_an_error_not_a_hang(self) -> None:
        buffer = io.BytesIO()
        send_message(buffer, "result", {"token": 1}, [np.zeros(100, dtype=np.float32)])
        for cut in (3, 12, len(buffer.getvalue()) - 5):
            with pytest.raises(ProtocolError):
                recv_message(io.BytesIO(buffer.getvalue()[:cut]))

    def test_unsupported_array_types_are_refused_when_sending(self) -> None:
        with pytest.raises(ProtocolError):
            send_message(io.BytesIO(), "x", {}, [np.zeros(3, dtype=np.float64)])

    @pytest.mark.parametrize(
        "header",
        [
            b"not json",
            b'{"kind": 5, "fields": {}, "arrays": []}',
            b'{"kind": "x", "fields": [], "arrays": []}',
            b'{"kind": "x", "fields": {}, "arrays": [{"shape": [2], "dtype": "object"}]}',
            b'{"kind": "x", "fields": {}, "arrays": [{"shape": [-1], "dtype": "uint8"}]}',
            b'{"kind": "x", "fields": {}, "arrays": [{"shape": [99], "dtype": "uint8"}]}',
        ],
    )
    def test_damaged_headers_are_rejected(self, header: bytes) -> None:
        import struct

        data = struct.pack("<II", len(header), 0) + header
        with pytest.raises(ProtocolError):
            recv_message(io.BytesIO(data))

    def test_unused_payload_bytes_and_oversized_messages_are_rejected(self) -> None:
        import struct

        header = b'{"kind":"x","fields":{},"arrays":[]}'
        with pytest.raises(ProtocolError):
            recv_message(io.BytesIO(struct.pack("<II", len(header), 3) + header + b"abc"))
        with pytest.raises(ProtocolError):
            recv_message(io.BytesIO(struct.pack("<II", len(header), MAX_PAYLOAD_BYTES + 1)))


# --------------------------------------------------------------------------- #
# Server loop
# --------------------------------------------------------------------------- #
def run_server(requests: list[tuple[str, dict, list]], factory=None, labels=("bottle", "book")) -> list[tuple[str, dict, list]]:
    inbox, outbox = io.BytesIO(), io.BytesIO()
    for kind, fields, arrays in requests:
        send_message(inbox, kind, fields, arrays)
    inbox.seek(0)
    config = {"backend": "fake", "labels": list(labels)}
    code = serve(inbox, outbox, config, factory or (lambda cfg, notify: FakeBackend(cfg["labels"])))
    outbox.seek(0)
    messages = []
    while (message := recv_message(outbox)) is not None:
        messages.append(message)
    messages.append(("exit", {"code": code}, []))
    return messages


class TestServer:
    def test_it_announces_ready_answers_requests_and_ends_when_the_pipe_closes(self) -> None:
        messages = run_server([("detect", {"token": 1}, [PICTURE]), ("detect", {"token": 2}, [PICTURE])])
        kinds = [m[0] for m in messages]
        assert kinds == ["state", "result", "result", "exit"]
        assert messages[0][1]["state"] == "ready"
        assert [m[1]["token"] for m in messages[1:3]] == [1, 2]
        logits, boxes = messages[1][2]
        assert logits.shape[1] == 2 and boxes.shape == (logits.shape[0], 4)
        assert messages[-1][1]["code"] == 0

    def test_a_stop_message_ends_the_loop(self) -> None:
        messages = run_server([("stop", {}, []), ("detect", {"token": 1}, [PICTURE])])
        assert [m[0] for m in messages] == ["state", "exit"]

    def test_a_model_that_cannot_load_reports_why_and_exits_with_an_error(self) -> None:
        def broken(config, notify):
            raise RuntimeError("weights are corrupt")

        messages = run_server([("detect", {"token": 1}, [PICTURE])], factory=broken)
        assert messages[0][0] == "state" and messages[0][1]["state"] == "error"
        assert "weights are corrupt" in messages[0][1]["detail"]
        assert messages[-1][1]["code"] == 1

    def test_one_failed_detection_does_not_end_the_session(self) -> None:
        class Flaky(FakeBackend):
            calls = 0

            def detect(self, image):
                Flaky.calls += 1
                if Flaky.calls == 1:
                    raise ValueError("bad picture")
                return super().detect(image)

        messages = run_server(
            [("detect", {"token": 1}, [PICTURE]), ("detect", {"token": 2}, [PICTURE])],
            factory=lambda cfg, notify: Flaky(cfg["labels"]),
        )
        assert [m[0] for m in messages] == ["state", "failed", "result", "exit"]
        assert "bad picture" in messages[1][1]["detail"]

    def test_unknown_or_malformed_requests_are_ignored(self) -> None:
        messages = run_server([("hello", {}, []), ("detect", {"token": 1}, [])])
        assert [m[0] for m in messages] == ["state", "exit"]

    def test_the_fake_backend_output_is_selected_as_a_bottle(self) -> None:
        labels, negatives = model_labels()
        logits, boxes = FakeBackend(list(labels)).detect(PICTURE)
        (hit,) = select_hits(logits, boxes, labels, negatives)
        assert hit.label == labels[0] and hit.is_named(0.45, 0.08)


# --------------------------------------------------------------------------- #
# Client with an in-process server
# --------------------------------------------------------------------------- #
class InProcessProcess:
    """Looks like a ``Popen`` to the client, but runs the server loop on a thread connected by real pipes."""

    def __init__(self, config_json: str, factory: Callable | None = None) -> None:
        config = json.loads(config_json)
        parent_to_child_r, parent_to_child_w = os.pipe()
        child_to_parent_r, child_to_parent_w = os.pipe()
        self.stdin = os.fdopen(parent_to_child_w, "wb")
        self.stdout = os.fdopen(child_to_parent_r, "rb")
        self._child_reader = os.fdopen(parent_to_child_r, "rb")
        self._child_writer = os.fdopen(child_to_parent_w, "wb")
        self.config = config
        self.killed = False
        self._factory = factory or (lambda cfg, notify: FakeBackend(cfg["labels"], float(cfg.get("fake_delay", 0))))
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            serve(self._child_reader, self._child_writer, self.config, self._factory)
        finally:
            self._child_writer.close()  # the parent's reader sees the end of the stream

    def poll(self) -> int | None:
        return None if self._thread.is_alive() else 0

    def kill(self) -> None:
        self.killed = True
        try:
            self.stdin.close()
        except OSError:
            pass


class Harness:
    def __init__(self, factory: Callable | None = None, **client_kwargs) -> None:
        self.spawned: list[InProcessProcess] = []
        self.now = 0.0

        def spawn(config_json: str) -> InProcessProcess:
            process = InProcessProcess(config_json, factory)
            self.spawned.append(process)
            return process

        self.client = OpenVocabClient(
            OpenVocabConfig(), spawn=spawn, backend="fake", clock=lambda: self.now, cache_dir=Path("unused"), **client_kwargs
        )

    def wait(self, predicate: Callable[[], bool], timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.01)
        return False

    def ready(self) -> None:
        self.client.start()
        assert self.wait(lambda: self.client.info.state == STATE_READY), self.client.info


@pytest.fixture
def harness():
    created: list[Harness] = []

    def make(factory=None, **kwargs) -> Harness:
        item = Harness(factory, **kwargs)
        created.append(item)
        return item

    yield make
    for item in created:
        item.client.close()


class TestClient:
    def test_it_starts_in_the_background_and_becomes_ready(self, harness) -> None:
        h = harness()
        assert h.client.info.state == STATE_OFF
        h.client.start()
        assert h.client.info.state in ("starting", "loading", "ready")  # start() itself never waits
        h.ready()
        assert h.client.info.usable and len(h.spawned) == 1

    def test_the_model_is_asked_about_the_vocabulary_and_the_hand(self, harness) -> None:
        h = harness()
        h.ready()
        sent = h.spawned[0].config["labels"]
        assert "water bottle" in sent and "hand" in sent and sent == list(h.client.labels)

    def test_a_request_returns_its_meta_and_the_models_scores_exactly_once(self, harness) -> None:
        h = harness()
        h.ready()
        assert h.client.submit(PICTURE, meta={"region": (1, 2, 3, 4)})
        assert h.wait(lambda: h.client.info.results == 1)
        result = h.client.poll()
        assert result is not None and result.meta == {"region": (1, 2, 3, 4)}
        assert result.logits.shape[1] == len(h.client.labels) and result.boxes.shape[1] == 4
        assert h.client.poll() is None
        assert h.client.info.latency_s is not None and not h.client.info.busy

    def test_only_one_request_is_in_flight_and_nothing_is_sent_before_ready(self, harness) -> None:
        h = harness(fake_delay_s=0.3)
        assert not h.client.submit(PICTURE), "not started yet"
        h.ready()
        assert h.client.submit(PICTURE, "first")
        assert not h.client.submit(PICTURE, "second"), "busy: the camera loop must not queue up work"
        assert h.client.info.busy
        assert h.wait(lambda: h.client.poll() is not None)
        assert h.client.submit(PICTURE, "third")

    def test_submit_and_poll_never_block_the_caller(self, harness) -> None:
        h = harness(fake_delay_s=0.5)
        h.ready()
        started = time.perf_counter()
        h.client.submit(np.zeros((480, 640, 3), dtype=np.uint8), None)
        h.client.poll()
        _ = h.client.info
        assert time.perf_counter() - started < 0.2

    def test_a_model_that_cannot_load_is_an_error_with_a_reason_and_is_not_retried(self, harness) -> None:
        def broken(config, notify):
            raise OSError("model not on this computer")

        h = harness(broken)
        h.client.start()
        assert h.wait(lambda: h.client.info.state == STATE_ERROR)
        assert "model not on this computer" in h.client.info.detail
        h.now += 1000
        _ = h.client.info
        assert len(h.spawned) == 1, "a deliberate refusal is not retried"
        assert not h.client.submit(PICTURE)

    def test_a_failed_detection_clears_busy_and_keeps_the_model_usable(self, harness) -> None:
        class Flaky(FakeBackend):
            first = True

            def detect(self, image):
                if Flaky.first:
                    Flaky.first = False
                    raise ValueError("bad")
                return super().detect(image)

        h = harness(lambda cfg, notify: Flaky(cfg["labels"]))
        h.ready()
        assert h.client.submit(PICTURE)
        assert h.wait(lambda: not h.client.info.busy)
        assert h.client.info.state == STATE_READY and h.client.poll() is None
        assert h.client.submit(PICTURE)
        assert h.wait(lambda: h.client.poll() is not None)

    def test_a_crashed_process_is_restarted_after_a_pause_but_not_forever(self, harness) -> None:
        h = harness(restart_delay_s=5.0, max_restarts=2)
        h.ready()
        h.spawned[0].kill()
        assert h.wait(lambda: h.client.info.state == STATE_ERROR)
        assert "stopped unexpectedly" in h.client.info.detail
        _ = h.client.info
        assert len(h.spawned) == 1, "no restart before the pause is over"
        h.now += 6
        # The health check runs whenever the camera loop calls the client (every frame), so poll `info` first.
        assert h.wait(lambda: h.client.info.state in ("starting", "loading", "ready") and len(h.spawned) == 2)
        assert h.wait(lambda: h.client.info.state == STATE_READY)

        h.spawned[-1].kill()
        assert h.wait(lambda: h.client.info.state == STATE_ERROR)
        h.now += 6
        assert h.wait(lambda: h.client.info.state in ("starting", "loading", "ready") and len(h.spawned) == 3)
        assert h.wait(lambda: h.client.info.state == STATE_READY)
        h.spawned[-1].kill()
        assert h.wait(lambda: h.client.info.state == STATE_ERROR)
        h.now += 60
        _ = h.client.info
        assert len(h.spawned) == 3, "after max_restarts the client gives up and reports the error"

    def test_a_stuck_request_is_detected_and_the_process_replaced(self, harness) -> None:
        h = harness(fake_delay_s=30.0, request_timeout_s=10.0)
        h.ready()
        assert h.client.submit(PICTURE)
        h.now += 11
        info = h.client.info
        assert info.state == STATE_ERROR and "did not answer" in info.detail
        assert h.spawned[0].killed

    def test_disabling_stops_the_process_and_enabling_starts_a_new_one(self, harness) -> None:
        h = harness()
        h.ready()
        h.client.apply_config(OpenVocabConfig(enabled=False))
        assert h.client.info.state == STATE_OFF and h.spawned[0].killed
        assert not h.client.submit(PICTURE)
        h.client.apply_config(OpenVocabConfig(enabled=True))
        assert h.wait(lambda: len(h.spawned) == 2)
        assert h.wait(lambda: h.client.info.state == STATE_READY)

    def test_changing_a_threshold_does_not_restart_but_changing_the_labels_does(self, harness) -> None:
        h = harness()
        h.ready()
        h.client.apply_config(OpenVocabConfig(name_confidence=0.6, sure_confidence=0.7))
        assert len(h.spawned) == 1 and h.client.info.state == STATE_READY
        h.client.apply_config(OpenVocabConfig(extra_labels="lanyard"))
        assert h.wait(lambda: len(h.spawned) == 2)
        assert "lanyard" in h.client.labels and "lanyard" in h.spawned[1].config["labels"]

    def test_disabled_settings_never_start_a_process(self) -> None:
        spawned: list = []
        client = OpenVocabClient(OpenVocabConfig(enabled=False), spawn=lambda cfg: spawned.append(cfg), backend="fake")
        client.start()
        assert spawned == [] and client.info.state == STATE_OFF

    def test_a_process_that_cannot_be_started_is_reported(self) -> None:
        def refuse(config_json: str):
            raise FileNotFoundError("python is missing")

        client = OpenVocabClient(OpenVocabConfig(), spawn=refuse, backend="fake")
        client.start()
        assert client.info.state == STATE_ERROR and "python is missing" in client.info.detail

    def test_close_is_safe_to_repeat(self, harness) -> None:
        h = harness()
        h.ready()
        h.client.close()
        h.client.close()
        assert h.client.info.state == STATE_OFF and h.spawned[0].killed


# --------------------------------------------------------------------------- #
# The real server script as a child process
# --------------------------------------------------------------------------- #
def test_the_real_server_script_works_as_a_child_process(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(client_module, "resolve_path", lambda p: tmp_path / p)
    client = OpenVocabClient(OpenVocabConfig(), spawn=client_module.spawn_server, backend="fake", cache_dir=tmp_path)
    try:
        client.start()
        deadline = time.monotonic() + 60
        while client.info.state != STATE_READY and time.monotonic() < deadline:
            time.sleep(0.1)
        assert client.info.state == STATE_READY, client.info

        assert client.submit(PICTURE, meta="real process")
        deadline = time.monotonic() + 30
        result = None
        while result is None and time.monotonic() < deadline:
            result = client.poll()
            time.sleep(0.05)
        assert result is not None and result.meta == "real process"
        (hit,) = select_hits(result.logits, result.boxes, client.labels, client.negatives)
        assert hit.label == client.labels[0]
        assert (tmp_path / "logs" / "openvocab.log").is_file()
    finally:
        client.close()
    assert client.info.state == STATE_OFF


# --------------------------------------------------------------------------- #
# No orphaned model processes
# --------------------------------------------------------------------------- #
class TestProcessCleanup:
    def test_the_whole_process_tree_is_killed_on_windows(self) -> None:
        class Proc:
            pid = 4321
            killed = False
            stdin = io.BytesIO()
            stdout = io.BytesIO()

            def kill(self):
                self.killed = True

        calls: list[list[str]] = []
        proc = Proc()
        client_module.kill_process_tree(proc, windows=True, runner=lambda cmd, **kw: calls.append(cmd))
        assert calls == [["taskkill", "/F", "/T", "/PID", "4321"]] and proc.killed
        assert proc.stdin.closed and proc.stdout.closed, "the pipes are released too"

    def test_elsewhere_the_process_is_simply_killed(self) -> None:
        class Proc:
            pid = 7
            killed = False

            def kill(self):
                self.killed = True

        calls: list = []
        proc = Proc()
        client_module.kill_process_tree(proc, windows=False, runner=lambda *a, **k: calls.append(a))
        assert proc.killed and calls == []

    def test_a_failing_taskkill_does_not_prevent_the_kill(self) -> None:
        class Proc:
            pid = 9
            killed = False

            def kill(self):
                self.killed = True

        def broken(*args, **kwargs):
            raise OSError("no taskkill")

        proc = Proc()
        client_module.kill_process_tree(proc, windows=True, runner=broken)
        assert proc.killed

    def test_the_server_is_told_which_process_to_watch(self, harness) -> None:
        h = harness()
        h.ready()
        assert h.spawned[0].config["parent_pid"] == os.getpid()


class TestParentWatchdog:
    def test_a_running_process_is_alive_and_a_finished_one_is_not(self) -> None:
        import subprocess
        import sys

        from src.detection.openvocab_server import process_alive

        assert process_alive(os.getpid())
        finished = subprocess.Popen([sys.executable, "-c", "pass"])
        finished.wait(timeout=60)
        assert not process_alive(finished.pid)
        assert not process_alive(0) and not process_alive(-5)

    def test_the_watchdog_exits_when_the_parent_disappears(self) -> None:
        from src.detection import openvocab_server as server

        alive = iter([True, True, False])
        exits: list[int] = []
        original = server.process_alive
        server.process_alive = lambda pid: next(alive)  # type: ignore[assignment]
        try:
            server.watch_parent(123, interval=0, exit_fn=exits.append, sleep=lambda s: None)
        finally:
            server.process_alive = original  # type: ignore[assignment]
        assert exits == [0]

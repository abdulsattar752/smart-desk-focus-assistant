"""The camera loop's handle on the open-vocabulary model process.

``OpenVocabClient`` starts the model process (``openvocab_server.py``), feeds it one picture at a time
and hands back the newest result.  **Nothing here ever blocks the camera loop**: ``submit`` and ``poll`` only
touch in-memory state; pipes are read and written by two small helper threads.

Life of a request::

    submit(picture, meta) --> writer thread --> [pipe] --> model process (low priority, ~seconds)
    poll() <-- reader thread <-- [pipe] <-----------------+     returns (meta, raw scores) once

States (``info.state``): ``off`` -> ``starting`` -> ``downloading`` (first run only) -> ``loading`` ->
``ready``; or ``error`` with a human-readable reason.  A crashed or hung process is restarted a limited
number of times; a deliberate refusal (model not on this computer and downloads are off) is not retried.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Protocol

import numpy as np

from src.detection.openvocab import model_labels
from src.detection.openvocab_ipc import ProtocolError, recv_message, send_message
from src.utils.config import OpenVocabConfig, resolve_path

logger = logging.getLogger(__name__)

SERVER_SCRIPT = Path(__file__).with_name("openvocab_server.py")
_CREATE_NO_WINDOW = 0x08000000
_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000

EXIT_GRACE_SECONDS = 3.0  # how long a vanished process may take to be reported through its pipe before we step in

STATE_OFF = "off"
STATE_STARTING = "starting"
STATE_DOWNLOADING = "downloading"
STATE_LOADING = "loading"
STATE_READY = "ready"
STATE_ERROR = "error"


class ProcessLike(Protocol):
    stdin: BinaryIO
    stdout: BinaryIO

    def poll(self) -> int | None: ...

    def kill(self) -> None: ...


Spawn = Callable[[str], ProcessLike]


@dataclass(frozen=True)
class OpenVocabInfo:
    """What the dashboard shows about the model process."""

    state: str = STATE_OFF
    detail: str = ""
    busy: bool = False
    latency_s: float | None = None
    results: int = 0

    @property
    def usable(self) -> bool:
        return self.state == STATE_READY


@dataclass(frozen=True)
class OpenVocabResult:
    """One finished request: what the caller attached (``meta``) plus the model's raw scores."""

    meta: Any
    logits: np.ndarray
    boxes: np.ndarray
    seconds: float


def kill_process_tree(proc: ProcessLike, *, windows: bool = os.name == "nt", runner: Callable[..., Any] = subprocess.run) -> None:
    """Stop the process **and everything it started**.

    On Windows a virtual environment's ``python.exe`` is only a launcher that starts the real interpreter as
    a child; killing the launcher alone would leave the model process (and its ~1 GB of memory) running.
    """
    pid = getattr(proc, "pid", None)
    if windows and isinstance(pid, int):
        try:
            runner(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=10, check=False)
        except (OSError, subprocess.SubprocessError):
            logger.debug("taskkill failed", exc_info=True)
    try:
        proc.kill()
    except Exception:
        logger.debug("Could not kill the model process", exc_info=True)
    for stream in (getattr(proc, "stdin", None), getattr(proc, "stdout", None)):
        try:
            if stream is not None:
                stream.close()
        except Exception:
            pass


def spawn_server(config_json: str) -> subprocess.Popen:
    """Start the real model process (low priority, no console window, errors to ``logs/openvocab.log``)."""
    env = dict(os.environ)
    env.update(
        OPENVOCAB_SERVER_CONFIG=config_json,
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONIOENCODING="utf-8",
    )
    flags = (_CREATE_NO_WINDOW | _BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt" else 0
    log_dir = resolve_path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "openvocab.log").open("wb") as log:  # the child inherits its own copy of the handle
        return subprocess.Popen(
            [sys.executable, "-I", "-B", str(SERVER_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env=env,
            creationflags=flags,
        )


class OpenVocabClient:
    """Owns the model process.  Thread-safe; every method returns immediately.

    Args:
        config: Open-vocabulary settings (model, threads, download policy, extra labels ...).
        spawn: Starts a process from a JSON config string (replaced in tests).
        cache_dir: Where downloaded model files are kept (default ``models/huggingface``).
        backend: ``"owlvit"`` (real) or ``"fake"`` (tests).
        request_timeout_s: A request that takes longer than this means the process is stuck.
        max_restarts: How many times a crashed or stuck process is started again.
        restart_delay_s: Pause before such a restart.
        clock: Monotonic clock (tests).
    """

    def __init__(
        self,
        config: OpenVocabConfig,
        *,
        spawn: Spawn = spawn_server,
        cache_dir: Path | None = None,
        backend: str = "owlvit",
        request_timeout_s: float = 180.0,
        max_restarts: int = 2,
        restart_delay_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
        fake_delay_s: float = 0.0,
    ) -> None:
        self._config = config
        self._spawn = spawn
        self._cache_dir = cache_dir if cache_dir is not None else resolve_path("models") / "huggingface"
        self._backend = backend
        self._timeout = request_timeout_s
        self._max_restarts = max_restarts
        self._restart_delay = restart_delay_s
        self._clock = clock
        self._fake_delay = fake_delay_s
        self._labels, self._negatives = model_labels(config.extra_labels)

        self._lock = threading.RLock()
        self._proc: ProcessLike | None = None
        self._generation = 0  # bumped per process so a late message from an old one is ignored
        self._outbox: queue.Queue[tuple[int, np.ndarray] | None] = queue.Queue(maxsize=1)  # one per process
        self._state = STATE_OFF
        self._detail = ""
        self._fatal = False
        self._busy_since: float | None = None
        self._token = 0
        self._pending: dict[int, Any] = {}
        self._latest: OpenVocabResult | None = None
        self._latency: float | None = None
        self._results = 0
        self._restarts = 0
        self._failed_at: float | None = None
        self._exit_seen_at: float | None = None

    # ------------------------------------------------------------------ #
    @property
    def labels(self) -> tuple[str, ...]:
        """The names the model is asked about (vocabulary, then the negative names)."""
        return self._labels

    @property
    def negatives(self) -> frozenset[str]:
        return self._negatives

    @property
    def info(self) -> OpenVocabInfo:
        with self._lock:
            self._check_health()
            return OpenVocabInfo(self._state, self._detail, self._busy_since is not None, self._latency, self._results)

    # ------------------------------------------------------------------ #
    def start(self) -> None:
        """Start the model process if it is not running.  Returns at once; ``info`` shows the progress."""
        with self._lock:
            if self._proc is not None or not self._config.enabled:
                return
            self._restarts = 0
            self._launch()

    def apply_config(self, config: OpenVocabConfig) -> None:
        """Use new settings.  A different model, thread count or label list restarts the process."""
        with self._lock:
            old = self._config
            self._config = config
            if not config.enabled:
                self._shutdown(STATE_OFF, "")
                return
            restart = (old.model, old.threads, old.extra_labels, old.auto_download) != (
                config.model, config.threads, config.extra_labels, config.auto_download,
            )
            if restart:
                self._labels, self._negatives = model_labels(config.extra_labels)
                was_running = self._proc is not None or self._state == STATE_ERROR
                self._shutdown(STATE_OFF, "")
                self._restarts, self._fatal = 0, False
                if was_running or old.enabled:
                    self._launch()
            elif not old.enabled:
                self._restarts, self._fatal = 0, False
                self._launch()

    def submit(self, image_bgr: np.ndarray, meta: Any = None) -> bool:
        """Ask for a detection.  ``False`` (and nothing happens) unless the model is ready and idle."""
        with self._lock:
            self._check_health()
            if self._state != STATE_READY or self._busy_since is not None or self._proc is None:
                return False
            self._token += 1
            token = self._token
            self._pending[token] = meta
            self._busy_since = self._clock()
            outbox = self._outbox
        try:
            outbox.put_nowait((token, np.ascontiguousarray(image_bgr, dtype=np.uint8)))
        except queue.Full:  # cannot happen while busy is tracked, but never block the camera loop
            with self._lock:
                self._pending.pop(token, None)
                self._busy_since = None
            return False
        return True

    def poll(self) -> OpenVocabResult | None:
        """The newest finished result, once (``None`` if nothing new has arrived)."""
        with self._lock:
            self._check_health()
            result, self._latest = self._latest, None
            return result

    def close(self) -> None:
        """Stop the process and release its memory.  Safe to call repeatedly."""
        with self._lock:
            self._shutdown(STATE_OFF, "")

    # ------------------------------------------------------------------ #
    def _server_config(self) -> str:
        cfg = self._config
        payload: dict[str, Any] = {
            "backend": self._backend,
            "model": cfg.model,
            "labels": list(self._labels),
            "threads": cfg.threads,
            "auto_download": cfg.auto_download,
            "cache_dir": str(self._cache_dir),
            "parent_pid": os.getpid(),  # the model process exits by itself if this process disappears
        }
        if self._fake_delay:
            payload["fake_delay"] = self._fake_delay
        return json.dumps(payload)

    def _launch(self) -> None:
        self._state, self._detail, self._fatal = STATE_STARTING, "Starting the model process", False
        self._busy_since, self._latest, self._failed_at, self._exit_seen_at = None, None, None, None
        self._pending.clear()
        self._generation += 1
        generation = self._generation
        self._outbox = outbox = queue.Queue(maxsize=1)
        try:
            proc = self._spawn(self._server_config())
        except OSError as exc:
            self._fail(f"The model process could not be started: {exc}", fatal=True)
            return
        self._proc = proc
        threading.Thread(target=self._read_loop, args=(proc, generation), name="openvocab-reader", daemon=True).start()
        threading.Thread(target=self._write_loop, args=(proc, outbox), name="openvocab-writer", daemon=True).start()
        logger.info("Open-vocabulary process started (model %s)", self._config.model)

    def _shutdown(self, state: str, detail: str) -> None:
        proc, self._proc = self._proc, None
        self._generation += 1  # everything the old process still says is ignored
        self._state, self._detail, self._busy_since, self._latest = state, detail, None, None
        self._pending.clear()
        self._retire(proc)

    def _fail(self, detail: str, *, fatal: bool) -> None:
        logger.error("Open-vocabulary recognition: %s", detail)
        proc, self._proc = self._proc, None
        self._generation += 1
        self._state, self._detail, self._fatal = STATE_ERROR, detail, fatal
        self._busy_since, self._failed_at = None, self._clock()
        self._pending.clear()
        self._retire(proc)

    def _retire(self, proc: ProcessLike | None) -> None:
        """Stop the old writer thread (its queue gets a stop marker) and kill the old process."""
        old_outbox = self._outbox
        while True:  # a stale request must not reach anything
            try:
                old_outbox.get_nowait()
            except queue.Empty:
                break
        try:
            old_outbox.put_nowait(None)
        except queue.Full:
            pass
        if proc is not None:
            kill_process_tree(proc)

    def _check_health(self) -> None:
        """Restart a crashed or stuck process (limited); called from every public method, under the lock."""
        now = self._clock()
        if self._proc is not None:
            if self._busy_since is not None and now - self._busy_since > self._timeout:
                self._fail(f"The model did not answer within {self._timeout:.0f} s.", fatal=False)
            elif self._proc.poll() is None:
                self._exit_seen_at = None
            else:
                # The reader thread reports a dead process when the pipe ends -- after it has read everything the
                # process said (including *why* it stopped).  This is only the safety net if that never happens.
                if self._exit_seen_at is None:
                    self._exit_seen_at = now
                if now - self._exit_seen_at >= EXIT_GRACE_SECONDS and self._state != STATE_ERROR:
                    self._fail("The model process stopped unexpectedly (see logs/openvocab.log).", fatal=False)
        if (
            self._state == STATE_ERROR
            and not self._fatal
            and self._config.enabled
            and self._restarts < self._max_restarts
            and self._failed_at is not None
            and now - self._failed_at >= self._restart_delay
        ):
            self._restarts += 1
            logger.info("Restarting the open-vocabulary process (attempt %d of %d)", self._restarts, self._max_restarts)
            self._launch()

    # ------------------------------------------------------------------ #
    def _read_loop(self, proc: ProcessLike, generation: int) -> None:
        try:
            while True:
                message = recv_message(proc.stdout)
                if message is None:
                    break
                self._handle(generation, *message)
        except (ProtocolError, OSError, ValueError) as exc:
            logger.debug("Open-vocabulary reader stopped: %s", exc)
        with self._lock:
            if generation == self._generation and self._proc is proc and self._state != STATE_ERROR:
                self._fail("The model process stopped unexpectedly (see logs/openvocab.log).", fatal=False)

    def _handle(self, generation: int, kind: str, fields: dict[str, Any], arrays: list[np.ndarray]) -> None:
        with self._lock:
            if generation != self._generation:
                return
            if kind == "state":
                state, detail = str(fields.get("state", "")), str(fields.get("detail", ""))
                if state == STATE_ERROR:
                    self._fail(detail or "The model could not be loaded.", fatal=True)
                elif state in (STATE_DOWNLOADING, STATE_LOADING, STATE_READY):
                    self._state, self._detail = state, detail
            elif kind == "result" and len(arrays) == 2:
                meta = self._pending.pop(int(fields.get("token", -1)), None)
                self._busy_since = None
                self._latency = float(fields.get("seconds", 0.0))
                self._results += 1
                self._restarts = 0  # a real answer proves the process is healthy
                self._latest = OpenVocabResult(meta, arrays[0], arrays[1], self._latency)
            elif kind == "failed":
                self._pending.pop(int(fields.get("token", -1)), None)
                self._busy_since = None
                self._detail = str(fields.get("detail", "A detection failed."))
                logger.warning("Open-vocabulary detection failed: %s", self._detail)

    def _write_loop(self, proc: ProcessLike, outbox: "queue.Queue[tuple[int, np.ndarray] | None]") -> None:
        while True:
            item = outbox.get()
            try:
                if item is None:
                    send_message(proc.stdin, "stop")
                    return
                token, image = item
                send_message(proc.stdin, "detect", {"token": token}, [image])
            except (OSError, ValueError, ProtocolError):
                return  # the reader notices the dead process and reports it

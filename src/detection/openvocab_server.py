"""The open-vocabulary model process.  Started by :class:`~src.detection.openvocab_client.OpenVocabClient`.

It runs at low priority in its own process so that a slow CPU inference never delays the camera loop and
a memory problem in the model can only stop this process, not the app.  It talks over stdin/stdout
(see ``openvocab_ipc``); everything the libraries print is diverted to stderr.

Run by hand for a self-test::

    python src/detection/openvocab_server.py --selftest

(``--backend fake`` is a stand-in model for tests: it "finds" a bottle in the middle of every picture.)
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO, Protocol

import numpy as np

if __name__ == "__main__":  # started as a script: make ``src`` importable and keep the working folder out of the way
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.detection.openvocab_ipc import ProtocolError, recv_message, send_message  # noqa: E402

logger = logging.getLogger("openvocab")

_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


class Backend(Protocol):
    def detect(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...

    def close(self) -> None: ...


class FakeBackend:
    """Test double: reports the first label as a confident box in the middle of every picture."""

    def __init__(self, labels: list[str], delay: float = 0.0) -> None:
        self._labels, self._delay = labels, delay

    def detect(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._delay:
            time.sleep(self._delay)
        logits = np.full((6, len(self._labels)), -6.0, dtype=np.float32)
        logits[0, 0] = 2.0  # sigmoid(2.0) = 0.88
        boxes = np.tile(np.array([0.5, 0.5, 0.4, 0.5], dtype=np.float32), (6, 1))
        return logits, boxes

    def close(self) -> None:
        pass


def process_alive(pid: int) -> bool:
    """Is a process with this id still running?"""
    if pid <= 0:
        return False
    try:
        if os.name == "nt":
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.OpenProcess(0x00100000 | 0x1000, False, pid)  # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            try:
                return kernel32.WaitForSingleObject(handle, 0) == 0x102  # WAIT_TIMEOUT: still running
            finally:
                kernel32.CloseHandle(handle)
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def watch_parent(pid: int, *, interval: float = 2.0, exit_fn: Callable[[int], None] = os._exit, sleep: Callable[[float], None] = time.sleep) -> None:
    """Exit this process when ``pid`` (the app) is gone.

    Reading stdin cannot detect that while the model is still loading or a slow inference is running, so a
    crashed or killed app would otherwise leave a ~1 GB process behind.
    """
    while True:
        sleep(interval)
        if not process_alive(pid):
            logger.warning("The app is gone; stopping the model process.")
            exit_fn(0)
            return


def lower_process_priority() -> None:
    """Let the camera loop win whenever the CPU is busy."""
    try:
        if os.name == "nt":
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), _BELOW_NORMAL_PRIORITY_CLASS)
        else:
            os.nice(10)
    except Exception:  # priority is a nicety, never a reason to fail
        logger.debug("Could not lower the process priority", exc_info=True)


def make_backend(config: dict[str, Any], notify: Callable[[str, str], None]) -> Backend:
    """Build the model named in ``config`` (``backend``: ``owlvit`` or ``fake``)."""
    labels: list[str] = list(config["labels"])
    if config.get("backend") == "fake":
        return FakeBackend(labels, float(config.get("fake_delay", 0.0)))
    from src.detection.openvocab_model import OwlVitBackend

    cache = config.get("cache_dir")
    return OwlVitBackend(
        str(config["model"]),
        labels,
        threads=int(config.get("threads", 2)),
        auto_download=bool(config.get("auto_download", True)),
        cache_dir=Path(cache) if cache else None,
        on_state=notify,
    )


def serve(reader: BinaryIO, writer: BinaryIO, config: dict[str, Any], backend_factory: Callable[..., Backend] = make_backend) -> int:
    """Handle requests until the parent closes the pipe.  Returns the process exit code."""

    def notify(state: str, detail: str = "") -> None:
        send_message(writer, "state", {"state": state, "detail": detail})

    try:
        backend = backend_factory(config, notify)
    except Exception as exc:  # report the reason to the dashboard instead of dying silently
        logger.exception("The model could not be loaded")
        notify("error", f"{type(exc).__name__}: {str(exc)[:300]}")
        return 1
    notify("ready", "")

    try:
        while True:
            message = recv_message(reader)
            if message is None:  # the parent closed the pipe (or exited)
                return 0
            kind, fields, arrays = message
            if kind == "stop":
                return 0
            if kind != "detect" or len(arrays) != 1:
                continue
            token = int(fields.get("token", 0))
            started = time.perf_counter()
            try:
                logits, boxes = backend.detect(arrays[0])
            except Exception as exc:  # one bad picture must not end the session
                logger.exception("Inference failed")
                send_message(writer, "failed", {"token": token, "detail": f"{type(exc).__name__}: {str(exc)[:200]}"})
                continue
            send_message(writer, "result", {"token": token, "seconds": time.perf_counter() - started}, [logits, boxes])
    except (ProtocolError, BrokenPipeError, OSError):
        return 1
    finally:
        backend.close()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    config = json.loads(os.environ.get("OPENVOCAB_SERVER_CONFIG", "{}"))
    if "--backend" in args:
        config["backend"] = args[args.index("--backend") + 1]
    if "--selftest" in args:
        from src.detection.openvocab import model_labels

        config.setdefault("labels", list(model_labels()[0]))
        backend = make_backend(config, lambda state, detail="": print(f"[{state}] {detail}", file=sys.stderr))
        logits, boxes = backend.detect(np.full((240, 320, 3), 128, dtype=np.uint8))
        print("ok", logits.shape, boxes.shape, file=sys.stderr)
        return 0
    if "labels" not in config:
        print("OPENVOCAB_SERVER_CONFIG with a 'labels' list is required (this process is started by the app).", file=sys.stderr)
        return 2

    protocol_out = sys.stdout.buffer
    sys.stdout = sys.stderr  # anything a library prints must not corrupt the message stream
    lower_process_priority()
    parent_pid = int(config.get("parent_pid", 0) or 0)
    if parent_pid:
        threading.Thread(target=watch_parent, args=(parent_pid,), name="parent-watchdog", daemon=True).start()
    return serve(sys.stdin.buffer, protocol_out, config)


if __name__ == "__main__":
    raise SystemExit(main())

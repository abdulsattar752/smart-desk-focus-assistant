"""Self-check for the whole stack: ``python main.py --check``.

Each check is independent, reports PASS / WARN / FAIL with a short explanation
and never raises, so one broken component does not hide the others.  Frames
used for the checks are kept in memory only and are never written to disk.
"""

from __future__ import annotations

import importlib.metadata
import platform
import sys
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.utils.config import Settings

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one diagnostic step."""

    name: str
    status: str  # PASS | WARN | FAIL
    detail: str


def _check_environment() -> list[CheckResult]:
    results = [CheckResult("Python / OS", PASS, f"Python {platform.python_version()} on {platform.platform()}")]
    packages = ["numpy", "opencv-python", "opencv-contrib-python", "mediapipe", "ultralytics", "torch", "pyttsx3", "streamlit"]
    versions = []
    missing = []
    for name in packages:
        try:
            versions.append(f"{name} {importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
    required_missing = [m for m in missing if m != "opencv-contrib-python"]  # mediapipe pulls it in; optional
    status = FAIL if required_missing else PASS
    detail = "; ".join(versions) + (f"  | MISSING: {', '.join(required_missing)}" if required_missing else "")
    results.append(CheckResult("Packages", status, detail))
    return results


def _check_camera(settings: Settings, frames: list[np.ndarray]) -> CheckResult:
    from src.utils.camera import Camera, CameraError

    try:
        started = time.perf_counter()
        with Camera(settings.camera) as camera:
            opened_in = time.perf_counter() - started
            t0 = time.perf_counter()
            for _ in range(15):
                frames.append(camera.read())
            fps = 15 / (time.perf_counter() - t0)
            width, height = camera.frame_size
            brightness = float(np.mean([f.mean() for f in frames]))
            backend = camera.backend_name
    except CameraError as exc:
        return CheckResult("Camera", FAIL, str(exc))

    detail = f"index {settings.camera.index} via {backend}, {width}x{height}, ~{fps:.0f} fps, opened in {opened_in:.1f}s"
    if brightness < 15:
        return CheckResult("Camera", WARN, detail + f"; image is almost black (mean {brightness:.0f}/255) - lens cover or privacy shutter?")
    return CheckResult("Camera", PASS, detail + f"; mean brightness {brightness:.0f}/255")


def _check_face(settings: Settings, frames: list[np.ndarray]) -> CheckResult:
    from src.detection.face_tracking import FaceModelError, FaceTracker

    try:
        started = time.perf_counter()
        tracker = FaceTracker(settings.face)
        loaded_in = time.perf_counter() - started
    except FaceModelError as exc:
        return CheckResult("Face model (MediaPipe)", FAIL, str(exc))
    try:
        found = 0
        now = time.monotonic()
        for i, frame in enumerate(frames):
            found += tracker.detect(frame, now + i * 0.05) is not None
    finally:
        tracker.close()
    if not frames:
        return CheckResult("Face model (MediaPipe)", PASS, f"loaded in {loaded_in:.1f}s (no camera frames to test on)")
    detail = f"loaded in {loaded_in:.1f}s; face found in {found}/{len(frames)} camera frames"
    if found == 0:
        return CheckResult("Face model (MediaPipe)", WARN, detail + " - sit in front of the camera with decent lighting and re-run")
    return CheckResult("Face model (MediaPipe)", PASS, detail)


def _check_hands(settings: Settings, frames: list[np.ndarray]) -> CheckResult:
    from src.detection.hand_tracking import HandModelError, HandTracker

    name = "Hand model (MediaPipe)"
    try:
        started = time.perf_counter()
        tracker = HandTracker(settings.hands)
        loaded_in = time.perf_counter() - started
    except HandModelError as exc:
        return CheckResult(name, FAIL, str(exc))
    try:
        found, timings = 0, []
        now = time.monotonic()
        for i, frame in enumerate(frames):
            t0 = time.perf_counter()
            found += bool(tracker.detect(frame, now + i * 0.05))
            timings.append((time.perf_counter() - t0) * 1000)
    finally:
        tracker.close()
    if not frames:
        return CheckResult(name, PASS, f"loaded in {loaded_in:.1f}s (no camera frames to test on)")
    detail = (
        f"loaded in {loaded_in:.1f}s; {np.median(timings):.0f} ms/frame; "
        f"hand found in {found}/{len(frames)} camera frames (hold a hand up to the camera and re-run to see it)"
    )
    return CheckResult(name, PASS, detail)


def _check_phone(settings: Settings, frames: list[np.ndarray]) -> CheckResult:
    from src.detection.phone_detection import PhoneDetector, PhoneModelError

    try:
        started = time.perf_counter()
        detector = PhoneDetector(settings.phone)
        loaded_in = time.perf_counter() - started
    except PhoneModelError as exc:
        return CheckResult("Phone model (YOLOv8)", FAIL, str(exc))
    timings, phones = [], 0
    for frame in frames[:6] or [np.zeros((480, 640, 3), np.uint8)]:
        t0 = time.perf_counter()
        phones += len(detector.detect(frame))
        timings.append((time.perf_counter() - t0) * 1000)
    return CheckResult(
        "Phone model (YOLOv8)",
        PASS,
        f"{settings.phone.model_name} loaded in {loaded_in:.1f}s; inference {np.median(timings):.0f} ms/frame; "
        f"phones seen in test frames: {phones} (hold a phone up and run `python main.py` to see boxes)",
    )


def _check_voice(settings: Settings, speak: bool) -> CheckResult:
    from src.alerts.voice_alert import ALERT_MESSAGES, AlertType, VoiceAlertManager

    manager = VoiceAlertManager(settings.alerts)
    try:
        if not manager.start():
            return CheckResult("Voice (pyttsx3)", FAIL, manager.last_error or "speech engine did not start")
        detail = "speech engine started"
        if speak:
            manager.set_enabled(True)
            manager.notify(AlertType.FOCUS_REMINDER)
            time.sleep(0.3)
            deadline = time.time() + 8
            while manager._speaking.is_set() or not manager._queue.empty():  # wait until finished
                if time.time() > deadline:
                    break
                time.sleep(0.05)
            detail += f"; spoke: {ALERT_MESSAGES[AlertType.FOCUS_REMINDER]!r} (you should have heard it)"
        return CheckResult("Voice (pyttsx3)", PASS, detail)
    finally:
        manager.stop()


def run_diagnostics(settings: Settings, speak: bool = True, report: Callable[[CheckResult], None] | None = None) -> list[CheckResult]:
    """Run every check and return the results (calling ``report`` after each one).

    Args:
        settings: Settings to test with.
        speak: Actually say a test sentence through the speakers.
        report: Optional callback for live progress output.
    """
    frames: list[np.ndarray] = []
    results: list[CheckResult] = []

    def record(result: CheckResult) -> None:
        results.append(result)
        if report:
            report(result)

    for result in _check_environment():
        record(result)
    steps: list[Callable[[], CheckResult]] = [
        lambda: _check_camera(settings, frames),
        lambda: _check_face(settings, frames),
        lambda: _check_hands(settings, frames),
        lambda: _check_phone(settings, frames),
        lambda: _check_voice(settings, speak),
    ]
    for step in steps:
        try:
            record(step())
        except Exception as exc:  # a check must never crash the diagnostics
            record(CheckResult("Unexpected error", FAIL, f"{type(exc).__name__}: {exc}"))
    frames.clear()  # frames were only ever held in memory
    return results


def exit_code(results: list[CheckResult]) -> int:
    """0 if nothing failed, 1 otherwise (warnings are not failures)."""
    return 1 if any(r.status == FAIL for r in results) else 0


def format_result(result: CheckResult) -> str:
    """One report line, e.g. ``[PASS] Camera - index 0 via DirectShow ...``."""
    return f"[{result.status}] {result.name} - {result.detail}"


if __name__ == "__main__":  # pragma: no cover
    sys.exit("Run `python main.py --check` instead.")

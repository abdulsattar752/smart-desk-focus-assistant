"""Smart Desk Focus Assistant -- command-line entry point.

Usage::

    python main.py               # live webcam window: focus monitoring + hand/object recognition + voice
    python main.py --check       # verify camera, face model, hand model, YOLO and voice
    python main.py --no-phone    # lighter on the CPU: skip YOLO phone detection
    python main.py --no-hands --no-objects   # focus monitoring only (the original behaviour)
    streamlit run app/dashboard.py   # the dashboard (separate entry point)

Keys in the live window:  q / Esc = quit,  c = recalibrate,  v = focus-alert voice on/off,
a = voice assistant on/off,  h = hand tracking on/off,  o = object recognition on/off,
p = phone detection on/off,  l = face mesh on/off.
"""

from __future__ import annotations

from src.utils.runtime import configure_runtime

configure_runtime()  # must run before torch / mediapipe are imported

import argparse  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402

import cv2  # noqa: E402

from src.core.pipeline import MonitoringPipeline  # noqa: E402
from src.detection.face_tracking import FaceModelError  # noqa: E402
from src.utils.camera import CameraError  # noqa: E402
from src.utils.banner import print_banner  # noqa: E402
from src.utils.config import ConfigError, Settings, load_settings  # noqa: E402
from src.utils.logger import configure_logging  # noqa: E402

logger = logging.getLogger("main")
WINDOW_NAME = "Smart Desk Focus Assistant  (q = quit, c = recalibrate)"

# Key -> (settings section, boolean field) switched by pressing it in the live window.
TOGGLE_KEYS: dict[int, tuple[str, str]] = {
    ord("v"): ("alerts", "enabled"),  # focus-alert voice
    ord("a"): ("assistant", "voice_enabled"),  # voice assistant (object announcements)
    ord("h"): ("hands", "enabled"),  # hand tracking
    ord("o"): ("objects", "enabled"),  # object recognition
    ord("p"): ("phone", "enabled"),  # phone detection
    ord("l"): ("face", "draw_landmarks"),  # face mesh overlay
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="Real-time desk focus monitoring with your webcam.")
    parser.add_argument("--check", action="store_true", help="run a self-test of camera, models and voice, then exit")
    parser.add_argument("--camera", type=int, default=None, help="camera index (default from .env, usually 0)")
    parser.add_argument("--no-voice", action="store_true", help="disable all speech (focus alerts and the voice assistant)")
    parser.add_argument("--no-phone", action="store_true", help="disable YOLO phone detection (saves CPU)")
    parser.add_argument("--no-hands", action="store_true", help="disable hand tracking")
    parser.add_argument("--no-objects", action="store_true", help="disable object recognition")
    parser.add_argument("--no-landmarks", action="store_true", help="do not draw the face mesh")
    parser.add_argument("--quiet-check", action="store_true", help="with --check: do not speak a test sentence")
    return parser.parse_args(argv)


def apply_cli_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    """Layer command-line flags on top of the loaded settings."""
    if args.camera is not None:
        settings = settings.updated("camera", index=args.camera)
    if args.no_voice:
        settings = settings.updated("alerts", enabled=False).updated("assistant", voice_enabled=False)
    if args.no_phone:
        settings = settings.updated("phone", enabled=False)
    if args.no_hands:
        settings = settings.updated("hands", enabled=False)
    if args.no_objects:
        settings = settings.updated("objects", enabled=False)
    if args.no_landmarks:
        settings = settings.updated("face", draw_landmarks=False)
    return settings


def toggled(settings: Settings, key: int) -> Settings | None:
    """The settings after pressing ``key`` in the live window, or ``None`` if the key switches nothing."""
    target = TOGGLE_KEYS.get(key)
    if target is None:
        return None
    section, field_name = target
    return settings.updated(section, **{field_name: not getattr(getattr(settings, section), field_name)})


def run_check(settings: Settings, speak: bool) -> int:
    """Run the diagnostics and print a report.  Returns the process exit code."""
    from src.utils.diagnostics import exit_code, format_result, run_diagnostics

    print_banner()  # only in an interactive terminal
    print("Smart Desk Focus Assistant - self check\n")
    results = run_diagnostics(settings, speak=speak, report=lambda r: print(format_result(r), flush=True))
    code = exit_code(results)
    print("\nAll critical checks passed." if code == 0 else "\nSome checks FAILED - see the messages above and the README troubleshooting section.")
    return code


def run_live(settings: Settings) -> int:
    """Open the webcam window and monitor until the user quits."""
    pipeline = MonitoringPipeline(settings)
    print_banner()  # only in an interactive terminal
    print("Loading models and opening the camera (the first run downloads ~18 MB of models)...", flush=True)
    try:
        for warning in pipeline.start():
            print(f"WARNING: {warning}")
        print("Running. Press q or Esc in the video window to quit.", flush=True)

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        while True:
            result = pipeline.step()
            cv2.imshow(WINDOW_NAME, result.frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:  # window closed with the X button
                break
            if key == ord("c"):
                pipeline.recalibrate()
            else:
                changed = toggled(settings, key)
                if changed is not None:
                    settings = changed
                    pipeline.apply_settings(settings)
        return 0
    except CameraError as exc:
        print(f"\nCamera problem: {exc}", file=sys.stderr)
        return 2
    except FaceModelError as exc:
        print(f"\nModel problem: {exc}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 0
    finally:
        stats = pipeline.stop()  # always releases the camera, voice engine and models
        cv2.destroyAllWindows()
        if stats.duration_s > 0:
            print(
                f"Session: {stats.duration_s:.0f}s, focus {stats.focus_percent:.0f}%, "
                f"{stats.distraction_events} distraction event(s). Summary saved to logs/sessions.jsonl"
            )


def main(argv: list[str] | None = None) -> int:
    """Program entry point."""
    args = parse_args(argv)
    configure_logging()
    try:
        settings = apply_cli_overrides(load_settings(), args)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    if args.check:
        return run_check(settings, speak=not args.quiet_check)
    return run_live(settings)


if __name__ == "__main__":
    sys.exit(main())

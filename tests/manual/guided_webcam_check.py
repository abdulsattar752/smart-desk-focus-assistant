"""Guided real-webcam test of hand & object recognition and the voice assistant.

This is the test that needs YOU: eight short scenarios, each with a real object in a real
hand in front of the real camera.  Nothing is simulated: it runs the same ``MonitoringPipeline``
as the app (real camera, MediaPipe hands, YOLOv8, pyttsx3), writes down what it actually
observed, and applies the pass/fail rules printed with each result.

    python tests/manual/guided_webcam_check.py                # all eight scenarios
    python tests/manual/guided_webcam_check.py --only 2,3,4   # only some of them
    python tests/manual/guided_webcam_check.py --mute         # run silently (voice volume 0)

Objects you need: a mobile phone, a water bottle and a book (scenario 6 and 8 swap between two
of them; ``--swap phone,book`` picks others).  A preview window shows what the camera sees with
the detections drawn on it.  Keys in the window:  SPACE = start,  S = skip scenario,  Q / Esc = quit.

Privacy: no image or video is saved anywhere.  Frames live in memory for one loop iteration; the
only output is numbers and sentences on the console (and in the file given to ``--report``).

Focus-alert speech is switched off during this test so the only voice you hear is the assistant's.
A FAIL is a real observation (for example "recognised, but judged near, not held"), not a script
error: the details under each verdict say what was seen.  INCONCLUSIVE means the situation the
scenario needs did not happen (no hand in view, object already visible at the start, ...); fix
that and re-run just that scenario with ``--only``.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":  # allow `python tests/manual/guided_webcam_check.py` from the project root
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.runtime import configure_runtime

configure_runtime()  # must run before torch / mediapipe are imported

import argparse  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from typing import Callable, Sequence  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.detection.object_catalog import display_name, spoken_name, with_article  # noqa: E402
from src.utils.config import Settings, load_settings  # noqa: E402

PASS, FAIL, INCONCLUSIVE, SKIPPED = "PASS", "FAIL", "INCONCLUSIVE", "SKIPPED"

# Pass/fail thresholds (printed in the report so nothing is hidden).
HAND_SHARE_MIN = 0.30  # a hand must be visible in this share of frames, or the setup was wrong
SEEN_SHARE_MIN = 0.10  # an object counts as "recognised" if it was reported in this share of frames
HELD_SHARE_MIN = 0.25  # ... and as "held" if it was judged held in this share of frames
SHOW_SHARE_MIN = 0.25  # a resting object must be reported in at least this share of frames
MAX_SENTENCES_PER_PHASE = 3  # near -> held upgrades are allowed; continuous repetition is not
SWAP_ANNOUNCE_WITHIN_S = 5.0  # a swapped-in object must be announced within this time
COOLDOWN_TOLERANCE_S = 0.3

FRIENDLY = {
    "phone": "cell phone",
    "bottle": "bottle",
    "book": "book",
    "cup": "cup",
    "laptop": "laptop",
    "keyboard": "keyboard",
    "mouse": "mouse",
    "remote": "remote",
}


def coco_label(name: str) -> str:
    """``phone`` -> ``cell phone``; COCO names are accepted as they are."""
    return FRIENDLY.get(name.strip().lower(), name.strip().lower())


def holding_sentence(label: str) -> str:
    """The sentence the assistant must speak when ``label`` is held."""
    return f"You are holding {with_article(spoken_name(label))}."


# --------------------------------------------------------------------------- #
# What was observed
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Sample:
    """One frame: how many hands, and the main confirmed object (if any)."""

    t: float  # seconds since the phase started
    hands: int
    label: str | None = None
    association: str | None = None  # "held" | "near" | "none"
    confidence: float = 0.0


@dataclass(frozen=True)
class Spoken:
    """One sentence the assistant queued for speech."""

    t: float
    text: str


@dataclass
class PhaseResult:
    samples: list[Sample] = field(default_factory=list)
    spoken: list[Spoken] = field(default_factory=list)
    spoken_before: list[Spoken] = field(default_factory=list)  # during the get-ready countdown (invalidates the run)
    seconds: float = 0.0


@dataclass(frozen=True)
class Verdict:
    status: str
    summary: str
    details: tuple[str, ...] = ()


def share(samples: Sequence[Sample], predicate: Callable[[Sample], bool]) -> float:
    return sum(1 for s in samples if predicate(s)) / len(samples) if samples else 0.0


def describe(result: PhaseResult) -> list[str]:
    """Numbers for the report: frames, hands, objects reported, and every sentence spoken."""
    samples = result.samples
    lines = [f"{len(samples)} frames; a hand was visible in {share(samples, lambda s: s.hands >= 1):.0%}"]
    labels = Counter(s.label for s in samples if s.label)
    if labels:
        parts = [f"{name} {count / len(samples):.0%}" for name, count in labels.most_common()]
        lines.append("objects reported: " + ", ".join(parts))
        links = Counter((s.label, s.association) for s in samples if s.label)
        lines.append("hand link: " + ", ".join(f"{name}={assoc} {count / len(samples):.0%}" for (name, assoc), count in links.most_common()))
    else:
        lines.append("no object was reported")
    lines.append("spoken: " + ("; ".join(f'"{x.text}" at {x.t:.1f}s' for x in result.spoken) if result.spoken else "nothing"))
    return lines


# --------------------------------------------------------------------------- #
# The eight scenarios: what to do, and the rules that decide PASS / FAIL
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PhaseSpec:
    title: str
    instruction: str
    seconds: float
    voice: bool | None = None  # switch the voice assistant ON/OFF at the start of this phase (None = leave)


@dataclass(frozen=True)
class Scenario:
    number: int
    name: str
    phases: tuple[PhaseSpec, ...]
    evaluate: Callable[[list[PhaseResult]], Verdict]


def _hand_visible(s: Sample) -> bool:
    return s.hands >= 1


def _setup_problem(results: list[PhaseResult]) -> Verdict | None:
    """An announcement during the get-ready countdown means the object was already in view."""
    for result in results:
        if result.spoken_before:
            first = result.spoken_before[0].text
            return Verdict(
                INCONCLUSIVE,
                f'the assistant already spoke before recording started ("{first}")',
                ("Keep the object out of view until the red RECORDING bar appears, then bring it in. Re-run this scenario.",),
            )
    return None


def evaluate_empty_hand(results: list[PhaseResult]) -> Verdict:
    r = results[0]
    details = tuple(describe(r))
    if (problem := _setup_problem(results)) is not None:
        return problem
    if share(r.samples, _hand_visible) < HAND_SHARE_MIN:
        return Verdict(INCONCLUSIVE, f"no hand was visible in at least {HAND_SHARE_MIN:.0%} of the frames", details + ("Hold your open hand up to the camera and re-run.",))
    if r.spoken:
        return Verdict(FAIL, "the assistant spoke although the hand was empty", details)
    reported = share(r.samples, lambda s: s.label is not None)
    if reported > SEEN_SHARE_MIN:
        return Verdict(FAIL, f"an object was reported in {reported:.0%} of the frames although the hand was empty", details)
    return Verdict(PASS, "hand tracked, no object reported, nothing announced", details)


def evaluate_hold(label: str) -> Callable[[list[PhaseResult]], Verdict]:
    expected = holding_sentence(label)

    def evaluate(results: list[PhaseResult]) -> Verdict:
        r = results[0]
        details = tuple(describe(r))
        if (problem := _setup_problem(results)) is not None:
            return problem
        if share(r.samples, _hand_visible) < HAND_SHARE_MIN:
            return Verdict(INCONCLUSIVE, "no hand was visible in most frames", details + ("Hold the object in front of the camera with your hand in view.",))
        seen = share(r.samples, lambda s: s.label == label)
        held = share(r.samples, lambda s: s.label == label and s.association == "held")
        if seen < SEEN_SHARE_MIN:
            return Verdict(FAIL, f"the {display_name(label).lower()} was not recognised (reported in {seen:.0%} of frames)", details)
        if held < HELD_SHARE_MIN:
            return Verdict(FAIL, f"recognised ({seen:.0%}) but judged 'held' in only {held:.0%} of frames (needs {HELD_SHARE_MIN:.0%})", details)
        if not any(x.text == expected for x in r.spoken):
            return Verdict(FAIL, f'judged held ({held:.0%}) but "{expected}" was never spoken', details)
        if len(r.spoken) > MAX_SENTENCES_PER_PHASE:
            return Verdict(FAIL, f"{len(r.spoken)} sentences in one phase: repeated too often", details)
        return Verdict(PASS, f'recognised ({seen:.0%}), judged held ({held:.0%}) and announced: "{expected}"', details)

    return evaluate


def evaluate_show_only(label: str) -> Callable[[list[PhaseResult]], Verdict]:
    def evaluate(results: list[PhaseResult]) -> Verdict:
        r = results[0]
        details = tuple(describe(r))
        if (problem := _setup_problem(results)) is not None:
            return problem
        seen = share(r.samples, lambda s: s.label == label)
        held = share(r.samples, lambda s: s.label == label and s.association == "held")
        if seen < SHOW_SHARE_MIN:
            return Verdict(FAIL, f"the {display_name(label).lower()} on the desk was not recognised (reported in {seen:.0%} of frames)", details)
        if held > 0.05 or any("holding" in x.text for x in r.spoken):
            return Verdict(FAIL, "it claimed you were holding an object that no hand was touching", details)
        if not r.spoken:
            return Verdict(FAIL, "the object was recognised but its name was never announced", details)
        return Verdict(PASS, f'recognised ({seen:.0%}), never called held, announced: "{r.spoken[0].text}"', details)

    return evaluate


def evaluate_change(first: str, second: str) -> Callable[[list[PhaseResult]], Verdict]:
    def evaluate(results: list[PhaseResult]) -> Verdict:
        a, b = results
        details = tuple(f"first object: {line}" for line in describe(a)) + tuple(f"second object: {line}" for line in describe(b))
        if (problem := _setup_problem(results)) is not None:
            return problem
        if share(a.samples + b.samples, _hand_visible) < HAND_SHARE_MIN:
            return Verdict(INCONCLUSIVE, "no hand was visible in most frames", details)
        if not any(x.text == holding_sentence(first) for x in a.spoken):
            return Verdict(FAIL, f'the first object was not announced ("{holding_sentence(first)}")', details)
        said = [x for x in b.spoken if x.text == holding_sentence(second)]
        if not said:
            return Verdict(FAIL, f'after the swap "{holding_sentence(second)}" was never spoken', details)
        if said[0].t > SWAP_ANNOUNCE_WITHIN_S:
            return Verdict(FAIL, f"the new object was announced only {said[0].t:.1f}s after the swap (limit {SWAP_ANNOUNCE_WITHIN_S:.0f}s)", details)
        return Verdict(PASS, f"the change was announced {said[0].t:.1f}s after the swap", details)

    return evaluate


def appearances(samples: Sequence[Sample], label: str) -> list[float]:
    """Times at which ``label`` (re)appeared as a confirmed object."""
    times, present = [], False
    for s in samples:
        now = s.label == label
        if now and not present:
            times.append(s.t)
        present = now
    return times


def evaluate_cooldown(label: str, cooldown: float) -> Callable[[list[PhaseResult]], Verdict]:
    def evaluate(results: list[PhaseResult]) -> Verdict:
        r = results[0]
        details = tuple(describe(r))
        if (problem := _setup_problem(results)) is not None:
            return problem
        shows = appearances(r.samples, label)
        details += (f"the object appeared {len(shows)} time(s) at {', '.join(f'{t:.0f}s' for t in shows) or '-'}; cool-down is {cooldown:.0f}s",)
        if len(shows) < 3:
            return Verdict(INCONCLUSIVE, f"the object appeared only {len(shows)} time(s); show it, hide it for ~2 s, and repeat at least 3 times", details)
        if not r.spoken:
            return Verdict(FAIL, "the object appeared repeatedly but nothing was ever announced", details)
        by_text: dict[str, list[float]] = {}
        for x in r.spoken:
            by_text.setdefault(x.text, []).append(x.t)
        gaps = [b - a for times in by_text.values() for a, b in zip(times, times[1:])]
        tested = any(
            0 <= show - previous < cooldown
            for show in shows
            for previous in [x.t for x in r.spoken if x.t <= show]
        )
        if gaps and min(gaps) < cooldown - COOLDOWN_TOLERANCE_S:
            return Verdict(FAIL, f"the same sentence was repeated after only {min(gaps):.1f}s (cool-down {cooldown:.0f}s)", details)
        if not tested:
            return Verdict(INCONCLUSIVE, "the object never reappeared within the cool-down of an announcement, so it was not tested; re-show it faster", details)
        shortest = f"{min(gaps):.1f}s" if gaps else "n/a (only one announcement)"
        return Verdict(PASS, f"{len(r.spoken)} announcement(s) for {len(shows)} appearances; shortest repeat gap {shortest} (cool-down {cooldown:.0f}s)", details)

    return evaluate


def evaluate_voice_switch(first: str, second: str) -> Callable[[list[PhaseResult]], Verdict]:
    def evaluate(results: list[PhaseResult]) -> Verdict:
        on, off, back = results
        details = (
            tuple(f"voice ON:  {line}" for line in describe(on))
            + tuple(f"voice OFF: {line}" for line in describe(off))
            + tuple(f"voice ON again: {line}" for line in describe(back))
        )
        if (problem := _setup_problem(results)) is not None:
            return problem
        if not any(x.text == holding_sentence(first) for x in on.spoken):
            return Verdict(FAIL, f'with the voice ON "{holding_sentence(first)}" was not spoken', details)
        if share(off.samples, lambda s: s.label == second) < SHOW_SHARE_MIN:
            return Verdict(INCONCLUSIVE, "the second object was not recognised while the voice was off, so its silence proves nothing", details)
        if off.spoken:
            return Verdict(FAIL, f"the assistant spoke {len(off.spoken)} time(s) while the voice was OFF", details)
        if not any(x.text == holding_sentence(second) for x in back.spoken):
            return Verdict(FAIL, f'after switching the voice back ON "{holding_sentence(second)}" was not spoken', details)
        return Verdict(PASS, "spoke with the voice ON, stayed silent while OFF, and spoke again once ON", details)

    return evaluate


def build_scenarios(hold_seconds: float, show: str, swap: tuple[str, str], cooldown: float) -> list[Scenario]:
    phone, bottle, book = "cell phone", "bottle", "book"
    first, second = swap
    return [
        Scenario(1, "Empty hand", (PhaseSpec("Empty hand", "Hold your EMPTY hand up, fingers spread, and move it slowly. Keep every object out of view.", hold_seconds, True),), evaluate_empty_hand),
        Scenario(2, "Hold a mobile phone", (PhaseSpec("Hold a phone", "Keep the phone out of view until RECORDING starts, then hold it in your hand as if reading it.", hold_seconds, True),), evaluate_hold(phone)),
        Scenario(3, "Hold a water bottle", (PhaseSpec("Hold a bottle", "Keep the bottle out of view until RECORDING starts, then hold it in your hand.", hold_seconds, True),), evaluate_hold(bottle)),
        Scenario(4, "Hold a book", (PhaseSpec("Hold a book", "Keep the book out of view until RECORDING starts, then hold it open or closed in your hand.", hold_seconds, True),), evaluate_hold(book)),
        Scenario(
            5,
            "Object shown, not held",
            (PhaseSpec("Show, don't hold", f"Put the {display_name(show).lower()} on the desk in view of the camera and take BOTH hands away (below the desk or out of frame).", hold_seconds, True),),
            evaluate_show_only(show),
        ),
        Scenario(
            6,
            "Change objects",
            (
                PhaseSpec("First object", f"Hold the {display_name(first).lower()} in your hand.", 7.0, True),
                PhaseSpec("SWAP NOW", f"Swap: hold the {display_name(second).lower()} instead (no need to leave the frame).", 8.0),
            ),
            evaluate_change(first, second),
        ),
        Scenario(
            7,
            "Voice cool-down",
            (PhaseSpec("Show / hide, repeat", f"Hold the {display_name(show).lower()} up ~1.5 s, take it fully out of view ~2 s, show it again. Keep repeating (5+ times).", 16.0, True),),
            evaluate_cooldown(show, cooldown),
        ),
        Scenario(
            8,
            "Voice OFF / ON",
            (
                PhaseSpec("Voice ON", f"Hold the {display_name(first).lower()}.", 7.0, True),
                PhaseSpec("Voice now OFF", f"The voice is switched OFF. Swap to the {display_name(second).lower()} and hold it.", 8.0, False),
                PhaseSpec("Voice ON again", f"The voice is switched back ON. Keep holding the {display_name(second).lower()}.", 8.0, True),
            ),
            evaluate_voice_switch(first, second),
        ),
    ]


# --------------------------------------------------------------------------- #
# Running a scenario against the real camera
# --------------------------------------------------------------------------- #
class Abort(Exception):
    """The user quit (Q / Esc / closed the window)."""


class Skip(Exception):
    """The user skipped the current scenario."""


WINDOW = "Guided webcam check  (SPACE = start, S = skip, Q = quit)"
GREEN, AMBER, RED, SKY = (94, 197, 34), (11, 158, 245), (68, 68, 239), (235, 190, 60)


def draw_banner(frame: np.ndarray, title: str, lines: Sequence[str], color: tuple[int, int, int]) -> np.ndarray:
    from src.utils.drawing import put_text

    out = frame.copy()
    height, width = out.shape[:2]
    top = height - 100
    out[top:height] = cv2.addWeighted(out[top:height], 0.35, np.zeros_like(out[top:height]), 0.65, 0)
    cv2.rectangle(out, (0, top), (width, top + 5), color, -1)
    put_text(out, title, (10, top + 28), 0.65, color, 2)
    for i, line in enumerate(lines[:3]):
        put_text(out, line[:78], (10, top + 52 + 20 * i), 0.48)
    return out


class Session:
    """Owns the real pipeline for the whole run and records what happens in each phase."""

    COUNTDOWN_S = 3.0  # "get ready" time after SPACE, before recording starts

    def __init__(self, settings: Settings, pipeline: object | None = None) -> None:
        from src.core.pipeline import MonitoringPipeline

        self.settings = settings
        self.pipeline = pipeline or MonitoringPipeline(settings)  # tests pass a scripted stand-in
        self._last_announcement_at: float | None = None

    def start(self) -> tuple[list[str], float]:
        started = time.perf_counter()
        warnings = self.pipeline.start()
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        return warnings, time.perf_counter() - started

    def stop(self) -> None:
        self.pipeline.stop()
        cv2.destroyAllWindows()

    def set_voice(self, on: bool) -> None:
        self.settings = self.settings.updated("assistant", voice_enabled=on)
        self.pipeline.apply_settings(self.settings)

    def _step(self, title: str, lines: Sequence[str], color: tuple[int, int, int]):
        result = self.pipeline.step()
        cv2.imshow(WINDOW, draw_banner(result.frame, title, lines, color))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            raise Abort
        return result, key

    def wait_for_space(self, title: str, lines: Sequence[str]) -> None:
        while True:
            _, key = self._step(title, lines, SKY)
            if key == ord(" ") or key == 13:
                return
            if key == ord("s"):
                raise Skip

    def pump(self, seconds: float, title: str, lines_for: Callable[[float], Sequence[str]], color: tuple[int, int, int], record: bool) -> PhaseResult:
        out = PhaseResult(seconds=seconds)
        started = time.monotonic()
        while (elapsed := time.monotonic() - started) < seconds:
            result, key = self._step(title, lines_for(seconds - elapsed), color)
            if key == ord("s"):
                raise Skip
            rec = result.snapshot.recognition
            primary = rec.primary
            if record:
                out.samples.append(
                    Sample(
                        t=elapsed,
                        hands=rec.hands.count,
                        label=primary.label if primary else None,
                        association=primary.association.value if primary else None,
                        confidence=primary.confidence if primary else 0.0,
                    )
                )
            announcement = result.last_announcement
            if announcement is not None and announcement.at != self._last_announcement_at:
                self._last_announcement_at = announcement.at
                (out.spoken if record else out.spoken_before).append(Spoken(announcement.at - started, announcement.text))
        return out

    def run(self, scenario: Scenario) -> Verdict:
        results: list[PhaseResult] = []
        print(f"\n=== Scenario {scenario.number}: {scenario.name} ===", flush=True)
        for index, phase in enumerate(scenario.phases):
            if phase.voice is not None:
                self.set_voice(phase.voice)
            print(f"  -> {phase.instruction}", flush=True)
            title = f"{scenario.number}. {scenario.name}"
            if index == 0:
                self.wait_for_space(title + "  -  press SPACE when ready", [phase.instruction])
                countdown = self.pump(self.COUNTDOWN_S, title, lambda left: [f"Get ready... {left:.0f}", phase.instruction], AMBER, record=False)
            else:
                countdown = PhaseResult()
            recorded = self.pump(phase.seconds, f"RECORDING  {phase.title}", lambda left, p=phase: [f"{left:4.1f} s left", p.instruction], RED, record=True)
            recorded.spoken_before = countdown.spoken_before
            results.append(recorded)
        self.set_voice(True)
        return scenario.evaluate(results)


# --------------------------------------------------------------------------- #
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Guided real-webcam test of hand & object recognition.")
    parser.add_argument("--only", default="", help="comma-separated scenario numbers to run, e.g. 2,3,4 (default: all)")
    parser.add_argument("--seconds", type=float, default=8.0, help="length of the single-phase scenarios (default 8)")
    parser.add_argument("--show", default="phone", help="object for scenarios 5 and 7 (default: phone)")
    parser.add_argument("--swap", default="phone,bottle", help="the two objects for scenarios 6 and 8 (default: phone,bottle)")
    parser.add_argument("--mute", action="store_true", help="run with the speech volume at 0 (the logic is still tested)")
    parser.add_argument("--camera", type=int, default=None, help="camera index (default from .env)")
    parser.add_argument("--report", default=None, help="also write the text report (numbers and sentences only) to this file")
    return parser.parse_args(argv)


def check_camera_released(settings: Settings) -> str:
    """Re-open the camera after the test: proof that the pipeline released it."""
    from src.utils.camera import Camera, CameraError

    try:
        camera = Camera(settings.camera)
        camera.open()
        try:
            camera.read()
        finally:
            camera.release()
        return "camera released correctly (it could be opened again and was released again)"
    except CameraError as exc:
        return f"PROBLEM: the camera could not be re-opened after the test ({exc})"


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    settings = load_settings().updated("alerts", enabled=False).updated("assistant", voice_enabled=True)
    if args.mute:
        settings = settings.updated("alerts", volume=0.0)
    if args.camera is not None:
        settings = settings.updated("camera", index=args.camera)

    pair = [coco_label(p) for p in args.swap.split(",")]
    if len(pair) != 2 or pair[0] == pair[1]:
        print("--swap needs two different objects, e.g. --swap phone,book", file=sys.stderr)
        return 1
    scenarios = build_scenarios(args.seconds, coco_label(args.show), (pair[0], pair[1]), settings.assistant.cooldown_seconds)
    wanted = {int(n) for n in args.only.split(",") if n.strip()} or {s.number for s in scenarios}

    report: list[str] = []

    def say(text: str = "") -> None:
        print(text, flush=True)
        report.append(text)

    say("Guided webcam check - real camera, real models, nothing simulated. No image is saved.")
    say(
        f"settings: object name confidence {settings.objects.known_confidence:.2f}, YOLO every {settings.objects.inference_interval_seconds:.1f}s, "
        f"announcement cool-down {settings.assistant.cooldown_seconds:.0f}s, hands up to {settings.hands.max_hands}"
    )
    session = Session(settings)
    verdicts: dict[int, Verdict] = {}
    try:
        warnings, took = session.start()
        say(f"camera opened and live preview shown after {took:.1f}s (models loaded first)")
        for warning in warnings:
            say(f"WARNING: {warning}")
        for scenario in scenarios:
            if scenario.number not in wanted:
                continue
            try:
                verdicts[scenario.number] = session.run(scenario)
            except Skip:
                verdicts[scenario.number] = Verdict(SKIPPED, "skipped by the user")
                session.set_voice(True)
            v = verdicts[scenario.number]
            say(f"\n[{v.status}] {scenario.number}. {scenario.name}: {v.summary}")
            for line in v.details:
                say(f"      {line}")
    except Abort:
        say("\nStopped by the user.")
    finally:
        session.stop()

    say("\n" + check_camera_released(settings))
    say("\nSummary")
    for scenario in scenarios:
        if scenario.number in verdicts:
            say(f"  {scenario.number}. {scenario.name:<24} {verdicts[scenario.number].status}")
        elif scenario.number in wanted:
            say(f"  {scenario.number}. {scenario.name:<24} not run")
    if args.report:
        Path(args.report).write_text("\n".join(report) + "\n", encoding="utf-8")
        print(f"report written to {args.report}")
    return 1 if any(v.status == FAIL for v in verdicts.values()) else 0


if __name__ == "__main__":
    sys.exit(main())

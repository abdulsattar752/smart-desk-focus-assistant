"""Guided real-webcam test of recognising ten different held objects (YOU run this one).

Nothing is simulated: it runs the same ``MonitoringPipeline`` as the app (real camera, MediaPipe hands,
YOLOv8, the open-vocabulary model, pyttsx3), records what the app *actually* reported and said while you
hold each object, and applies the rules printed below.

    python tests/manual/ten_object_check.py                 # all ten objects
    python tests/manual/ten_object_check.py --only 1,5,10   # only some of them
    python tests/manual/ten_object_check.py --yolo-only     # without the open-vocabulary model (to compare)
    python tests/manual/ten_object_check.py --mute          # run silently (speech volume 0)

Objects (hold each in your hand, as you would at a desk):
  1 mobile phone   2 water bottle   3 glass or cup   4 book   5 pen
  6 keyboard (a small one, or rest your hand on it: too big to be "held")   7 computer mouse
  8 remote control   9 charger or cable   10 an UNFAMILIAR object: something odd that is not on the list
     above (a part, a tool, a toy, a lump of foil ...).  Here the *correct* behaviour is to NOT invent a name.

Keys in the preview window:  SPACE = start the next object,  S = skip it,  Q / Esc = quit.

The first run downloads the open-vocabulary model (~600 MB) and loading it takes a while; the script waits
for it (``--wait-model``) so the objects are judged with all recognisers running.

Verdicts (a verdict is an observation, not a script error):
  PASS          the right name was reported (as held, or near for the keyboard) AND spoken.
  MISS          not named: the app said "cannot identify", only made a marked guess, or reported nothing.  Honest,
                but it did not recognise the object.
  WRONG         a different name was reported for a long time, or spoken as a certain fact.  This is the
                failure that matters most, because it is a made-up answer.
  REVIEW        (object 10 only) the app spoke a confident name for something you picked as unfamiliar: if that
                name is wrong, count it as WRONG.
  INCONCLUSIVE  the situation needed did not happen (no hand in view, object already visible before recording ...).

Privacy: no image or video is saved by this script; the only output is numbers and sentences on the console
(and in the file given to ``--report``).  Detection-image saving is switched off for the run.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":  # allow `python tests/manual/ten_object_check.py` from the project root
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.runtime import configure_runtime

configure_runtime()  # must run before torch / mediapipe are imported

import argparse  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from typing import Callable, Sequence  # noqa: E402

import cv2  # noqa: E402

from src.detection.object_catalog import UNKNOWN_LABEL  # noqa: E402
from src.utils.config import Settings, load_settings  # noqa: E402
from tests.manual.guided_webcam_check import (  # noqa: E402
    AMBER,
    FAIL,
    HAND_SHARE_MIN,
    INCONCLUSIVE,
    RED,
    SKIPPED,
    SKY,
    Abort,
    Session,
    Skip,
    Verdict,
    check_camera_released,
)

PASS, MISS, WRONG, REVIEW = "PASS", "MISS", "WRONG", "REVIEW"

RIGHT_SHARE_MIN = 0.25  # the right name must be reported in at least this share of the frames
WRONG_SHARE_MIN = 0.25  # a different name reported this often counts as the app being wrong
SECONDS_PER_OBJECT = 12.0  # the open-vocabulary model needs ~3 s per answer and two answers to confirm a name


# --------------------------------------------------------------------------- #
# What was observed
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ObjSample:
    """One frame: hands visible and the main object the app reported (if any)."""

    t: float
    hands: int
    label: str | None = None
    association: str | None = None  # "held" | "near" | "none"
    confidence: float = 0.0
    source: str = ""  # "yolo" | "openvocab"
    uncertain: bool = False


@dataclass(frozen=True)
class Said:
    """One sentence the assistant queued for speech, with what it was about."""

    t: float
    text: str
    label: str
    uncertain: bool


@dataclass
class ObjPhase:
    samples: list[ObjSample] = field(default_factory=list)
    said: list[Said] = field(default_factory=list)
    said_before: list[Said] = field(default_factory=list)  # during the get-ready countdown (invalidates the run)
    model_state: str = ""  # open-vocabulary model state at the end of the phase


def share(samples: Sequence[ObjSample], predicate: Callable[[ObjSample], bool]) -> float:
    return sum(1 for s in samples if predicate(s)) / len(samples) if samples else 0.0


def describe(phase: ObjPhase) -> list[str]:
    """Numbers for the report: what was reported (name, link, recogniser) and every sentence spoken."""
    samples = phase.samples
    lines = [f"{len(samples)} frames; a hand was visible in {share(samples, lambda s: s.hands >= 1):.0%}; open-vocabulary model: {phase.model_state or 'n/a'}"]
    reported = Counter((s.label, s.association, s.source, s.uncertain) for s in samples if s.label)
    if reported:
        for (label, assoc, source, uncertain), count in reported.most_common(4):
            shown = "unknown object" if label == UNKNOWN_LABEL else label
            lines.append(f"reported: {shown} ({assoc}, by {source}{', uncertain' if uncertain else ''}) in {count / len(samples):.0%}")
    else:
        lines.append("no object was reported")
    lines.append("spoken: " + ("; ".join(f'"{x.text}" at {x.t:.1f}s' for x in phase.said) if phase.said else "nothing"))
    return lines


# --------------------------------------------------------------------------- #
# The ten objects and the rules that judge them
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ObjectSpec:
    number: int
    name: str
    accepted: frozenset[str]  # every label that counts as the right answer (COCO and open-vocabulary names)
    instruction: str
    needs_held: bool = True  # False: "near the hand" is enough (a keyboard is too big to be held)
    unfamiliar: bool = False


OBJECTS: tuple[ObjectSpec, ...] = (
    ObjectSpec(1, "Mobile phone", frozenset({"cell phone", "mobile phone"}), "Hold your phone in your hand as if reading it."),
    ObjectSpec(2, "Water bottle", frozenset({"bottle", "water bottle"}), "Hold a water bottle in your hand."),
    ObjectSpec(3, "Glass or cup", frozenset({"cup", "glass", "wine glass", "coffee mug", "paper cup", "tea cup"}), "Hold a glass, cup or mug in your hand."),
    ObjectSpec(4, "Book", frozenset({"book", "notebook"}), "Hold a book (or notebook) in your hand."),
    ObjectSpec(5, "Pen", frozenset({"pen", "pencil", "marker", "highlighter"}), "Hold a pen the way you would write with it."),
    ObjectSpec(6, "Keyboard", frozenset({"keyboard"}), "Hold a small keyboard, or rest your hand on one in view. (Too big to count as 'held': near is enough.)", needs_held=False),
    ObjectSpec(7, "Computer mouse", frozenset({"mouse", "computer mouse"}), "Hold a computer mouse in your hand."),
    ObjectSpec(8, "Remote control", frozenset({"remote", "remote control"}), "Hold a TV or AC remote control in your hand."),
    ObjectSpec(9, "Charger or cable", frozenset({"charger", "charging cable", "power adapter", "power bank"}), "Hold a phone charger, power adapter or cable in your hand."),
    ObjectSpec(
        10,
        "Unfamiliar object",
        frozenset(),
        "Hold something ODD that is not one of the nine above (a machine part, a toy, a lump of foil ...). The app must not invent a name for it.",
        unfamiliar=True,
    ),
)


def _problem(phase: ObjPhase) -> Verdict | None:
    """Setup mistakes: they say nothing about the app, so the verdict is INCONCLUSIVE."""
    details = tuple(describe(phase))
    if phase.said_before:
        return Verdict(
            INCONCLUSIVE,
            f'the assistant already spoke before recording started ("{phase.said_before[0].text}")',
            details + ("Keep the object out of view until the red RECORDING bar appears, then bring it in. Re-run this object.",),
        )
    if share(phase.samples, lambda s: s.hands >= 1) < HAND_SHARE_MIN:
        return Verdict(INCONCLUSIVE, f"no hand was visible in at least {HAND_SHARE_MIN:.0%} of the frames", details + ("Hold the object in front of the camera with your hand in view.",))
    return None


def evaluate_named(spec: ObjectSpec, phase: ObjPhase) -> Verdict:
    """Rules for objects 1-9: the right name, reported and spoken; never a different name."""
    if (problem := _problem(phase)) is not None:
        return problem
    details = tuple(describe(phase))
    samples = phase.samples
    linked = ("held",) if spec.needs_held else ("held", "near")
    right = share(samples, lambda s: s.label in spec.accepted and s.association in linked)
    other = share(samples, lambda s: s.label is not None and s.label not in spec.accepted and s.label != UNKNOWN_LABEL)
    unknown = share(samples, lambda s: s.label == UNKNOWN_LABEL)
    certain_wrong = [x for x in phase.said if x.label not in spec.accepted and x.label != UNKNOWN_LABEL and not x.uncertain]
    right_said = [x for x in phase.said if x.label in spec.accepted]

    if certain_wrong:
        return Verdict(WRONG, f'it said "{certain_wrong[0].text}" as a fact, but this was a {spec.name.lower()}', details)
    if other >= WRONG_SHARE_MIN and right < RIGHT_SHARE_MIN:
        wrong_label = Counter(s.label for s in samples if s.label not in (None, UNKNOWN_LABEL) and s.label not in spec.accepted).most_common(1)[0][0]
        return Verdict(WRONG, f"it reported a {wrong_label} in {other:.0%} of the frames instead of the {spec.name.lower()}", details)
    if right >= RIGHT_SHARE_MIN and right_said:
        how = "as a marked guess" if all(x.uncertain for x in right_said) else "with confidence"
        return Verdict(PASS, f'named correctly ({right:.0%} of frames, {how}) and spoke: "{right_said[0].text}"', details)
    if right >= RIGHT_SHARE_MIN:
        return Verdict(MISS, f"the right name was reported ({right:.0%}) but never spoken", details)
    if unknown >= RIGHT_SHARE_MIN or any(x.label == UNKNOWN_LABEL for x in phase.said):
        return Verdict(MISS, "it saw an object but honestly said it could not identify it", details)
    return Verdict(MISS, f"not recognised (right name in {right:.0%} of the frames); nothing wrong was claimed", details)


def evaluate_unfamiliar(spec: ObjectSpec, phase: ObjPhase) -> Verdict:
    """Rules for object 10: the correct behaviour is to say it cannot identify the object, not to invent a name."""
    if (problem := _problem(phase)) is not None:
        return problem
    details = tuple(describe(phase))
    certain = [x for x in phase.said if x.label != UNKNOWN_LABEL and not x.uncertain]
    unknown = [x for x in phase.said if x.label == UNKNOWN_LABEL]
    guesses = [x for x in phase.said if x.label != UNKNOWN_LABEL and x.uncertain]
    if certain:
        return Verdict(
            REVIEW,
            f'it spoke a confident name: "{certain[0].text}"',
            details + ("Is that name really what you were holding? If not, this is a made-up name: count it as WRONG.",),
        )
    if unknown:
        return Verdict(PASS, f'it did not invent a name; it said: "{unknown[0].text}"', details)
    if guesses:
        return Verdict(PASS, f'it offered only a marked guess: "{guesses[0].text}"', details + ("A guess is allowed because it is marked uncertain; check whether it was a reasonable one.",))
    return Verdict(MISS, "nothing was reported or spoken (no recogniser proposed an object, so there was nothing to announce)", details)


def evaluate(spec: ObjectSpec, phase: ObjPhase) -> Verdict:
    return (evaluate_unfamiliar if spec.unfamiliar else evaluate_named)(spec, phase)


# --------------------------------------------------------------------------- #
# Running one object against the real camera
# --------------------------------------------------------------------------- #
class ObjectSession(Session):
    """The real pipeline, recording what the recognisers reported and what the assistant said."""

    MODEL_FINAL_STATES = ("ready", "error", "off")

    def _model_state(self, result) -> str:
        return result.snapshot.recognition.openvocab.state

    def wait_for_model(self, limit_s: float) -> tuple[str, str]:
        """Show the live preview until the open-vocabulary model is ready (or has failed / is off)."""
        started, last = time.monotonic(), ("", "")
        while time.monotonic() - started < limit_s:
            result, key = self._step("Loading the models ...", ["The open-vocabulary model is starting (a first run downloads ~600 MB).", "Press Q to quit."], AMBER)
            info = result.snapshot.recognition.openvocab
            if (info.state, info.detail) != last:
                last = (info.state, info.detail)
                print(f"  open-vocabulary model: {info.state} {info.detail}".rstrip(), flush=True)
            if info.state in self.MODEL_FINAL_STATES and (info.state != "off" or time.monotonic() - started > 2.0):
                return info.state, info.detail
        return last

    def pump_objects(self, seconds: float, title: str, lines_for: Callable[[float], Sequence[str]], color: tuple[int, int, int], record: bool) -> ObjPhase:
        out = ObjPhase()
        started = time.monotonic()
        while (elapsed := time.monotonic() - started) < seconds:
            result, key = self._step(title, lines_for(seconds - elapsed), color)
            if key == ord("s"):
                raise Skip
            rec = result.snapshot.recognition
            out.model_state = self._model_state(result)
            primary = rec.primary
            if record:
                out.samples.append(
                    ObjSample(
                        t=elapsed,
                        hands=rec.hands.count,
                        label=primary.label if primary else None,
                        association=primary.association.value if primary else None,
                        confidence=primary.confidence if primary else 0.0,
                        source=primary.source if primary else "",
                        uncertain=primary.uncertain if primary else False,
                    )
                )
            announcement = result.last_announcement
            if announcement is not None and announcement.at != self._last_announcement_at:
                self._last_announcement_at = announcement.at
                said = Said(announcement.at - started, announcement.text, announcement.label, announcement.uncertain)
                (out.said if record else out.said_before).append(said)
        return out

    def run_object(self, spec: ObjectSpec, seconds: float) -> Verdict:
        print(f"\n=== Object {spec.number}: {spec.name} ===\n  -> {spec.instruction}", flush=True)
        title = f"{spec.number}. {spec.name}"
        self.wait_for_space(title + "  -  press SPACE when ready", [spec.instruction])
        countdown = self.pump_objects(self.COUNTDOWN_S, title, lambda left: [f"Get ready... {left:.0f}", spec.instruction], AMBER, record=False)
        recorded = self.pump_objects(seconds, f"RECORDING  {spec.name}", lambda left: [f"{left:4.1f} s left", spec.instruction], RED, record=True)
        recorded.said_before = countdown.said_before
        return evaluate(spec, recorded)


# --------------------------------------------------------------------------- #
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Guided real-webcam test with ten different held objects.")
    parser.add_argument("--only", default="", help="comma-separated object numbers, e.g. 1,5,10 (default: all ten)")
    parser.add_argument("--seconds", type=float, default=SECONDS_PER_OBJECT, help=f"recording time per object (default {SECONDS_PER_OBJECT:.0f})")
    parser.add_argument("--wait-model", type=float, default=600.0, help="seconds to wait for the open-vocabulary model before starting (default 600)")
    parser.add_argument("--yolo-only", action="store_true", help="switch the open-vocabulary model off (to compare with YOLO alone)")
    parser.add_argument("--mute", action="store_true", help="run with the speech volume at 0 (the logic is still tested)")
    parser.add_argument("--camera", type=int, default=None, help="camera index (default from .env)")
    parser.add_argument("--report", default=None, help="also write the text report (numbers and sentences only) to this file")
    return parser.parse_args(argv)


def build_settings(args: argparse.Namespace) -> Settings:
    settings = load_settings().updated("alerts", enabled=False).updated("assistant", voice_enabled=True).updated("activity", enabled=False)
    if args.mute:
        settings = settings.updated("alerts", volume=0.0)
    if args.yolo_only:
        settings = settings.updated("openvocab", enabled=False)
    if args.camera is not None:
        settings = settings.updated("camera", index=args.camera)
    return settings


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    settings = build_settings(args)
    wanted = {int(n) for n in args.only.split(",") if n.strip()} or {o.number for o in OBJECTS}

    report: list[str] = []

    def say(text: str = "") -> None:
        print(text, flush=True)
        report.append(text)

    say("Ten-object webcam check - real camera, real models, nothing simulated. No image is saved.")
    say(
        f"settings: YOLO name confidence {settings.objects.known_confidence:.2f}, open-vocabulary "
        f"{'ON (' + settings.openvocab.model + ')' if settings.openvocab.enabled else 'OFF'}, announcement cool-down "
        f"{settings.assistant.cooldown_seconds:.0f}s, speaking to \"{settings.assistant.user_name}\""
    )
    session = ObjectSession(settings)
    verdicts: dict[int, Verdict] = {}
    try:
        warnings, took = session.start()
        say(f"camera opened and live preview shown after {took:.1f}s (YOLO and hand models loaded first)")
        for warning in warnings:
            say(f"WARNING: {warning}")
        if settings.openvocab.enabled:
            state, detail = session.wait_for_model(args.wait_model)
            say(f"open-vocabulary model before the test: {state} {detail}".rstrip())
            if state != "ready":
                say("WARNING: the open-vocabulary model is not ready, so only YOLO's 80 classes can be named in this run.")
        for spec in OBJECTS:
            if spec.number not in wanted:
                continue
            try:
                verdicts[spec.number] = session.run_object(spec, args.seconds)
            except Skip:
                verdicts[spec.number] = Verdict(SKIPPED, "skipped by the user")
            v = verdicts[spec.number]
            say(f"\n[{v.status}] {spec.number}. {spec.name}: {v.summary}")
            for line in v.details:
                say(f"      {line}")
    except Abort:
        say("\nStopped by the user.")
    finally:
        session.stop()

    say("\n" + check_camera_released(settings))
    say("\nSummary")
    for spec in OBJECTS:
        if spec.number in verdicts:
            say(f"  {spec.number:>2}. {spec.name:<20} {verdicts[spec.number].status}")
        elif spec.number in wanted:
            say(f"  {spec.number:>2}. {spec.name:<20} not run")
    counts = Counter(v.status for v in verdicts.values())
    say("\n" + ", ".join(f"{counts[s]} {s}" for s in (PASS, MISS, WRONG, REVIEW, INCONCLUSIVE, SKIPPED) if counts[s]))
    say("A MISS is an honest 'I could not identify it'; a WRONG (or a REVIEW you judge wrong) is a made-up answer.")
    if args.report:
        Path(args.report).write_text("\n".join(report) + "\n", encoding="utf-8")
        print(f"report written to {args.report}")
    return 1 if any(v.status in (WRONG, FAIL) for v in verdicts.values()) else 0


if __name__ == "__main__":
    sys.exit(main())

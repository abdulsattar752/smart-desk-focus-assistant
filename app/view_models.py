"""Presentation logic for the dashboard -- everything except the Streamlit calls.

Keeping this module free of ``import streamlit`` means it can be unit-tested
without a browser, and it makes the split of responsibilities obvious:

* ``src/``                -- detects things and decides the focus state (no UI knowledge)
* ``app/view_models.py``  -- turns those results into *labels, colours and numbers*
* ``app/dashboard.py``    -- draws them with Streamlit widgets

Colours are Streamlit colour names (``green``, ``orange``, ``red`` ...).  Every
status is also written out as text, so meaning never depends on colour alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping

from src.alerts.announcer import AnnouncementRecord
from src.chat.brain import SOURCE_MODEL, SOURCE_NONE, SOURCE_RULES
from src.chat.llm import LlmStatus
from src.core.activity import ActivityRecord
from src.core.focus_engine import FocusSnapshot, FocusState
from src.core.session_manager import SessionEvent, SessionStats
from src.core.worker import STATUS_ERROR, STATUS_RUNNING, STATUS_STARTING
from src.detection.hand_object import Association
from src.detection.openvocab_client import STATE_DOWNLOADING, STATE_ERROR, STATE_LOADING, STATE_READY, STATE_STARTING
from src.utils.config import Settings
from src.utils.greeting import HELLO, greeting_word
from src.utils.picture import PictureAdjustment

# --------------------------------------------------------------------------- #
# Page sections
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Section:
    """One numbered section of the dashboard (its ``anchor`` is the target of the sidebar link)."""

    anchor: str
    title: str
    icon: str
    blurb: str = ""  # one line under the heading; empty when the section explains itself


SECTIONS: tuple[Section, ...] = (
    Section("live-ai-vision", "Live AI Vision", ":material/videocam:", "What the camera sees right now, with your hands, objects and the state of each AI model."),
    Section("hand-and-object-recognition", "Hand & Object Recognition", ":material/back_hand:", "Which object is in your hand, how sure the app is, and what it will say."),
    Section("focus-monitoring", "Focus Monitoring", ":material/center_focus_strong:", "Face, eyes and head direction, plus the focus score of this session."),
    Section("voice-assistant", "Voice Assistant", ":material/record_voice_over:", "The spoken voice: who it addresses, how fast it speaks, and a test button."),
    Section(
        "talk-to-the-assistant", "Talk to the Assistant", ":material/forum:",
        "Press the button, ask a question out loud, and the assistant answers in words and in its voice.",
    ),
    Section("screen-recording", "Screen Recording", ":material/screen_record:"),
    Section("detection-history", "Detection History", ":material/history:", "Every object the app saved a picture of, newest first."),
    Section("captured-images-gallery", "Captured Images Gallery", ":material/photo_library:"),
    Section("settings", "Settings", ":material/settings:", "Switches and thresholds. Changes apply straight away."),
)


# --------------------------------------------------------------------------- #
# Talk to the assistant
# --------------------------------------------------------------------------- #
CHAT_EXAMPLES = (
    "What do you see?",
    "Am I focused?",
    "How long have I been focused?",
    "How many times was I distracted?",
    "What time is it?",
)

_SOURCE_LABELS = {
    SOURCE_RULES: "Worked out from the live numbers on this page.",
    SOURCE_MODEL: "Written by the local AI model; it can be wrong, and it only sees the numbers, never the picture.",
    SOURCE_NONE: "No answer was possible.",
}


def chat_source_label(source: str) -> str:
    """One line saying where an answer came from, so a guess is never mistaken for a measurement."""
    return _SOURCE_LABELS.get(source, "")


def chat_model_line(status: LlmStatus) -> str:
    """What the local AI model can do right now, for the line under the buttons."""
    if status.ready:
        return f":material/check_circle: Open questions: {status.detail}"
    if status.kind == "off":
        return ":material/info: Open questions: the local AI model is switched off, so only the built-in answers work."
    return f":material/info: Open questions need the free Ollama app on this computer. {status.detail}"


def chat_privacy_note(whisper_auto_download: bool) -> str:
    """The plain-words privacy note under the conversation."""
    first_time = (
        "The first voice question downloads the speech model once (about 280 MB); after that everything works offline. "
        if whisper_auto_download
        else "The speech model is not downloaded automatically (`CHAT_WHISPER_AUTO_DOWNLOAD=false`), so it must already be on this computer. "
    )
    return (
        "The microphone is open only while you press *Ask by voice*, for at most about 12 seconds. The sound is turned "
        "into text on this computer and thrown away: it is not saved, recorded or sent anywhere. The conversation stays "
        "in memory until you press *Clear conversation* or restart the app. English only. " + first_time
        + "Spoken answers are written to the local log like every other spoken sentence."
    )


# --------------------------------------------------------------------------- #
# Overall focus state
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class StateStyle:
    """How one :class:`FocusState` is presented."""

    color: str
    icon: str
    headline: str


STATE_STYLES: dict[FocusState, StateStyle] = {
    FocusState.FOCUSED: StateStyle("green", ":material/check_circle:", "Head is facing the screen and eyes are open."),
    FocusState.DISTRACTED: StateStyle("orange", ":material/visibility_off:", "Head has been turned away from the screen."),
    FocusState.DROWSY: StateStyle("red", ":material/bedtime:", "Eyes have been closed for a prolonged time."),
    FocusState.PHONE_DETECTED: StateStyle("red", ":material/smartphone:", "A phone is visible in the camera view."),
    FocusState.NO_FACE: StateStyle("gray", ":material/person_off:", "No face is visible to the camera."),
}

# The order used for the "time in each state" chart (matches the chart colours in config.toml).
STATE_ORDER: tuple[FocusState, ...] = (
    FocusState.FOCUSED,
    FocusState.DISTRACTED,
    FocusState.DROWSY,
    FocusState.PHONE_DETECTED,
    FocusState.NO_FACE,
)


def format_duration(seconds: float) -> str:
    """Format seconds as ``MM:SS`` (or ``H:MM:SS`` from one hour on)."""
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


# --------------------------------------------------------------------------- #
# Status tiles (face / eyes / head direction / phone)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class StatusTile:
    """One small status card."""

    label: str
    value: str
    detail: str
    color: str
    icon: str


def _signed(value: float | None, unit: str = "°") -> str:
    return "n/a" if value is None else f"{value:+.0f}{unit}"


def build_status_tiles(snapshot: FocusSnapshot, phone_enabled: bool) -> tuple[StatusTile, ...]:
    """Build the four status tiles for the latest frame.

    Args:
        snapshot: The engine output for the latest frame.
        phone_enabled: Whether phone detection is switched on in the settings.
    """
    return (
        _face_tile(snapshot),
        _eyes_tile(snapshot),
        _head_tile(snapshot),
        _phone_tile(snapshot, phone_enabled),
    )


def _face_tile(snapshot: FocusSnapshot) -> StatusTile:
    if snapshot.face_present:
        return StatusTile("Face", "Detected", "Face is in view", "green", ":material/face:")
    missing = snapshot.attention.face_missing_s
    detail = f"Missing for {missing:.0f} s" if missing >= 1 else "Searching..."
    return StatusTile("Face", "Not found", detail, "gray", ":material/person_off:")


def _eyes_tile(snapshot: FocusSnapshot) -> StatusTile:
    eyes = snapshot.eyes
    if not snapshot.face_present or eyes.ear is None:
        return StatusTile("Eyes", "Unknown", "Needs a visible face", "gray", ":material/visibility:")
    detail = f"EAR {eyes.ear:.2f}"
    if eyes.prolonged_closure:
        return StatusTile("Eyes", "Closed too long", f"{eyes.closed_duration_s:.1f} s - {detail}", "red", ":material/bedtime:")
    if eyes.eyes_closed:
        return StatusTile("Eyes", "Closed", f"{eyes.closed_duration_s:.1f} s - {detail}", "orange", ":material/visibility_off:")
    return StatusTile("Eyes", "Open", detail, "green", ":material/visibility:")


def _head_tile(snapshot: FocusSnapshot) -> StatusTile:
    attention = snapshot.attention
    icon = ":material/screen_rotation:"
    if not snapshot.face_present or attention.yaw is None:
        return StatusTile("Looking away", "Unknown", "Needs a visible face", "gray", icon)
    if attention.calibrating:
        return StatusTile("Looking away", "Calibrating", "Look at the screen", "blue", icon)
    angles = f"yaw {_signed(attention.yaw)}, pitch {_signed(attention.pitch)}"
    if attention.facing_screen:
        return StatusTile("Looking away", "No", angles, "green", icon)
    return StatusTile("Looking away", "Yes", f"{attention.away_duration_s:.1f} s - {angles}", "orange", icon)


def _phone_tile(snapshot: FocusSnapshot, phone_enabled: bool) -> StatusTile:
    icon = ":material/smartphone:"
    if not phone_enabled:
        return StatusTile("Phone", "Off", "Detection switched off", "gray", icon)
    if snapshot.phone_error:
        return StatusTile("Phone", "Unavailable", "See the warning above", "gray", icon)
    phone = snapshot.phone
    if phone.confirmed:
        return StatusTile("Phone", "Detected", f"Confidence {phone.confidence:.0%}", "red", icon)
    if phone.boxes:
        return StatusTile("Phone", "Checking", f"Possible, {phone.confidence:.0%} - confirming", "orange", icon)
    return StatusTile("Phone", "None", "Nothing detected", "green", icon)


# --------------------------------------------------------------------------- #
# Live Hand & Object Recognition
# --------------------------------------------------------------------------- #

_ASSOCIATION_TEXT: dict[Association, tuple[str, str, str]] = {
    # association -> (value, colour, icon)
    Association.HELD: ("Holding", "green", ":material/back_hand:"),
    Association.NEAR: ("Near your hand", "orange", ":material/pan_tool:"),
    Association.NONE: ("Not near a hand", "blue", ":material/do_not_touch:"),
}


def build_recognition_tiles(snapshot: FocusSnapshot, settings: Settings, voice_available: bool) -> tuple[StatusTile, ...]:
    """Six tiles for the "Live Hand & Object Recognition" section.

    Hand status, number of hands, object name, object confidence, hand/object association and the
    voice assistant switch.  Every value is text, so meaning never depends on colour alone.
    """
    return (
        _hand_status_tile(snapshot, settings),
        _hand_count_tile(snapshot, settings),
        _object_tile(snapshot, settings),
        _confidence_tile(snapshot, settings),
        _association_tile(snapshot, settings),
        _assistant_tile(settings, voice_available),
    )


def _hand_status_tile(snapshot: FocusSnapshot, settings: Settings) -> StatusTile:
    icon = ":material/back_hand:"
    hands = snapshot.recognition.hands
    if not settings.hands.enabled:
        return StatusTile("Hand detection", "Off", "Switched off in the sidebar", "gray", icon)
    if not hands.enabled:
        return StatusTile("Hand detection", "Unavailable", hands.error or "See the warning above", "gray", icon)
    if hands.count:
        return StatusTile("Hand detection", "Hand detected", "Tracking in real time", "green", icon)
    return StatusTile("Hand detection", "No hand in view", "Show a hand to the camera", "gray", icon)


def _hand_count_tile(snapshot: FocusSnapshot, settings: Settings) -> StatusTile:
    hands = snapshot.recognition.hands
    icon = ":material/pan_tool:"
    if not settings.hands.enabled or not hands.enabled:
        return StatusTile("Hands detected", "0", "Hand tracking is not running", "gray", icon)
    return StatusTile(
        "Hands detected", str(hands.count), f"up to {settings.hands.max_hands} tracked", "green" if hands.count else "gray", icon
    )


def _object_tile(snapshot: FocusSnapshot, settings: Settings) -> StatusTile:
    icon = ":material/category:"
    rec = snapshot.recognition
    if not settings.objects.enabled:
        return StatusTile("Detected object", "Off", "Object recognition is switched off", "gray", icon)
    if not rec.objects_enabled:
        return StatusTile("Detected object", "Unavailable", rec.error or "See the warning above", "gray", icon)
    if rec.primary is not None:
        color = "orange" if rec.primary.is_unknown else "green"
        extra = f" +{len(rec.objects) - 1} more" if len(rec.objects) > 1 else ""
        if rec.primary.is_unknown:
            detail = "Low confidence: name not shown"
        elif rec.primary.source == "openvocab":
            detail = "Open-vocabulary guess" if rec.primary.uncertain else "Open-vocabulary name"
        else:
            detail = f"COCO class: {rec.primary.label}"
        return StatusTile("Detected object", rec.primary.display_name, detail + extra, color, icon)
    if rec.candidates:
        best = rec.candidates[0]
        return StatusTile("Detected object", "Checking...", f"Possibly {best.display_name.lower()}, confirming", "orange", icon)
    return StatusTile("Detected object", "None", "No known object in view", "gray", icon)


def _confidence_tile(snapshot: FocusSnapshot, settings: Settings) -> StatusTile:
    icon = ":material/percent:"
    primary = snapshot.recognition.primary
    if primary is None:
        return StatusTile("Object confidence", "n/a", f"Names are shown from {settings.objects.known_confidence:.0%}", "gray", icon)
    color = "green" if primary.confidence >= 0.6 else "orange"
    return StatusTile("Object confidence", f"{primary.confidence:.0%}", "model certainty, not a guarantee", color, icon)


def _association_tile(snapshot: FocusSnapshot, settings: Settings) -> StatusTile:
    primary = snapshot.recognition.primary
    if not settings.hands.enabled:
        return StatusTile("Hand-object link", "n/a", "Needs hand tracking", "gray", ":material/link_off:")
    if primary is None:
        return StatusTile("Hand-object link", "n/a", "No object to link", "gray", ":material/link_off:")
    value, color, icon = _ASSOCIATION_TEXT[primary.association]
    return StatusTile("Hand-object link", value, primary.evidence or "", color, icon)


def _assistant_tile(settings: Settings, voice_available: bool) -> StatusTile:
    if not settings.assistant.voice_enabled:
        return StatusTile("Voice assistant", "OFF", "Announcements are muted", "gray", ":material/volume_off:")
    if not voice_available:
        return StatusTile("Voice assistant", "ON (no speech engine)", "No voice found on this PC", "orange", ":material/volume_off:")
    return StatusTile("Voice assistant", "ON", f"{settings.assistant.cooldown_seconds:.0f} s cool-down", "green", ":material/volume_up:")


def announcement_line(record: AnnouncementRecord | None, settings: Settings, voice_available: bool, now: float) -> str:
    """The "last voice announcement" caption.

    Args:
        record: The most recent announcement that was queued for speech, or ``None``.
        settings: Current settings (for the voice switch).
        voice_available: Whether a speech engine is running.
        now: Monotonic time, the same clock the pipeline used for ``record.at``.
    """
    if record is None:
        if not settings.assistant.voice_enabled:
            return ":material/volume_off: Voice assistant is off. Nothing has been announced yet."
        if not voice_available:
            return ":material/volume_off: No speech engine is available, so nothing can be announced."
        return ":material/volume_up: Nothing announced yet. Hold up an object to hear it."
    ago = max(0.0, now - record.at)
    return f":material/volume_up: Last announcement: \u201c{record.text}\u201d ({ago:.0f} s ago)"


# --------------------------------------------------------------------------- #
# Welcome, recognition status badges, AI status, detection activity
# --------------------------------------------------------------------------- #
AUTHOR_NAME = "Abdul Sattar"
AUTHOR_ROLE = "AI Full-Stack Engineer \u2192 Applied AI / LLM Engineer"


def author_credit() -> str:
    """``"Prepared by Abdul Sattar - AI Full-Stack Engineer -> Applied AI / LLM Engineer"`` (one line)."""
    return f"Prepared by {AUTHOR_NAME} \u00b7 {AUTHOR_ROLE}"


_GREETING_ICONS = {
    "Good morning": ":material/wb_sunny:",
    "Good afternoon": ":material/partly_cloudy_day:",
    "Good evening": ":material/wb_twilight:",
}


@dataclass(frozen=True)
class Greeting:
    """A time-of-day greeting: the words, a Material icon, and an optional gentle note."""

    text: str
    icon: str
    note: str = ""


def time_greeting(now: datetime) -> Greeting:
    """``Good morning`` / ``Good afternoon`` / ``Good evening`` by the local hour; a plain ``Hello`` at night.

    05:00-11:59 morning, 12:00-16:59 afternoon, 17:00-21:59 evening.  From 22:00 to 04:59 "Good evening" or
    "Good morning" would both be wrong, so it is just "Hello", with a reminder to rest (this is a focus and
    tiredness app).
    """
    word = greeting_word(now.hour)
    if word == HELLO:
        return Greeting(word, ":material/bedtime:", "It is late. Take a break if your eyes feel tired.")
    return Greeting(word, _GREETING_ICONS[word])


def greeting_title(user_name: str, now: datetime) -> str:
    """``"Good afternoon, Abdul Sattar"`` (just ``"Good afternoon"`` when no name is configured)."""
    text = time_greeting(now).text
    name = user_name.strip()
    return f"{text}, {name}" if name else text


def date_line(now: datetime) -> str:
    """``"Monday, 22 December 2026 \u00b7 16:25"`` (no zero-padded day)."""
    return f"{now:%A}, {now.day} {now:%B %Y} \u00b7 {now:%H:%M}"


def hero_chips(status: str, settings: Settings) -> tuple[Badge, ...]:
    """At-a-glance state chips for the page header: camera, privacy, picture saving and voice."""
    if status == STATUS_RUNNING:
        camera = Badge(":material/videocam: Camera on", "green")
    elif status == STATUS_STARTING:
        camera = Badge(":material/hourglass_top: Camera starting", "orange")
    elif status == STATUS_ERROR:
        camera = Badge(":material/error: Camera problem", "red")
    else:
        camera = Badge(":material/videocam_off: Camera off", "gray")
    saving = Badge(":material/photo_camera: Picture saving on", "blue") if settings.activity.enabled else Badge(":material/photo_camera: Picture saving off", "gray")
    voice = Badge(":material/volume_up: Voice on", "green") if settings.assistant.voice_enabled else Badge(":material/volume_off: Voice off", "gray")
    return (camera, Badge(":material/lock: Runs on this computer", "green"), saving, voice)


@dataclass(frozen=True)
class Badge:
    """A status badge: text (always shown, so colour is never the only signal) and a Streamlit colour."""

    text: str
    color: str

    @property
    def markdown(self) -> str:
        return f":{self.color}-badge[{self.text}]"


HAND_DETECTED = "HAND DETECTED"
OBJECT_DETECTED = "OBJECT DETECTED"
OBJECT_IN_HAND = "OBJECT IN HAND"
OBJECT_NOT_ASSOCIATED = "OBJECT NOT ASSOCIATED WITH HAND"
UNKNOWN_OBJECT = "UNKNOWN OBJECT"
RECOGNITION_STATUSES = (HAND_DETECTED, OBJECT_DETECTED, OBJECT_IN_HAND, OBJECT_NOT_ASSOCIATED, UNKNOWN_OBJECT)


def recognition_badges(snapshot: FocusSnapshot, settings: Settings) -> tuple[Badge, ...]:
    """Which of the five recognition statuses apply right now (several can be true at once).

    * ``HAND DETECTED``: at least one hand is tracked.
    * ``OBJECT DETECTED``: at least one confirmed, named object is in view.
    * ``OBJECT IN HAND``: the main object is held (fingertips inside it and hand-sized).
    * ``OBJECT NOT ASSOCIATED WITH HAND``: an object is in view but it is neither held nor near a hand.
    * ``UNKNOWN OBJECT``: something is in or near the hand that the app cannot name confidently.

    A hand with nothing in it gives only ``HAND DETECTED``; an empty scene gives no badge.
    """
    rec = snapshot.recognition
    badges: list[Badge] = []
    if settings.hands.enabled and rec.hands.enabled and rec.hands.count:
        badges.append(Badge(HAND_DETECTED, "green"))
    named = [obj for obj in rec.objects if not obj.is_unknown]
    if named:
        badges.append(Badge(OBJECT_DETECTED, "green"))
    primary = rec.primary
    if primary is not None:
        if primary.association is Association.HELD:
            badges.append(Badge(OBJECT_IN_HAND, "green"))
        elif primary.association is Association.NONE and not primary.is_unknown:
            badges.append(Badge(OBJECT_NOT_ASSOCIATED, "blue"))
        if primary.is_unknown:
            badges.append(Badge(UNKNOWN_OBJECT, "violet"))
    return tuple(badges)


def detection_activity_line(snapshot: FocusSnapshot, settings: Settings) -> str:
    """One sentence on what the detectors currently see: ``"1 hand, 2 objects (1 held)"``."""
    rec = snapshot.recognition
    hands = rec.hands.count if settings.hands.enabled and rec.hands.enabled else 0
    objects = len(rec.objects)
    held = sum(1 for obj in rec.objects if obj.association is Association.HELD)
    near = sum(1 for obj in rec.objects if obj.association is Association.NEAR)
    parts = [f"{hands} hand{'s' if hands != 1 else ''}", f"{objects} object{'s' if objects != 1 else ''}"]
    extras = [text for text in (f"{held} held" if held else "", f"{near} near a hand" if near else "") if text]
    line = ", ".join(parts)
    if extras:
        line += f" ({', '.join(extras)})"
    if rec.candidates:
        line += f"; confirming {len(rec.candidates)} more"
    return line


def last_capture_line(record: ActivityRecord | None, settings: Settings) -> str:
    """The "last saved picture" caption for the live view."""
    if not settings.activity.enabled:
        return ":material/photo_camera: Automatic picture capture is off."
    if record is None:
        return ":material/photo_camera: No picture saved yet. A new object in your hand is saved to the gallery."
    return (
        f":material/photo_camera: Last picture saved: {record_title(record)} {record.confidence:.0%} "
        f"at {record.time_text} ({record_status_text(record).lower()})."
    )


@dataclass(frozen=True)
class AiStatusItem:
    """The health of one part of the AI pipeline."""

    name: str
    state: str
    color: str
    detail: str = ""


def openvocab_status(snapshot: FocusSnapshot, settings: Settings) -> AiStatusItem:
    """The state of the optional "any object" model (it loads in the background and may need a download)."""
    name = "Open vocabulary"
    if not settings.openvocab.enabled:
        return AiStatusItem(name, "off", "gray", "Switched off: only the 80 YOLO classes can be named.")
    if not (settings.objects.enabled and settings.hands.enabled):
        return AiStatusItem(name, "off", "gray", "Needs hand tracking and object recognition.")
    info = snapshot.recognition.openvocab
    if info.state == STATE_READY:
        return AiStatusItem(name, "ready", "green", info.detail)
    if info.state == STATE_DOWNLOADING:
        return AiStatusItem(name, "downloading", "orange", info.detail)
    if info.state in (STATE_STARTING, STATE_LOADING):
        return AiStatusItem(name, "loading", "orange", info.detail)
    if info.state == STATE_ERROR:
        return AiStatusItem(name, "unavailable", "red", info.detail)
    return AiStatusItem(name, "waiting", "gray", "")


def recognition_note(snapshot: FocusSnapshot, settings: Settings) -> str:
    """The honesty note under the recognition tiles: what can and cannot be named right now."""
    state = openvocab_status(snapshot, settings).state
    if state == "ready":
        names = (
            "YOLOv8 names the 80 COCO classes (phone, bottle, cup, book ...). A second model can also guess other "
            "objects in your hand; a name followed by \u201c?\u201d is such a guess, not a certainty."
        )
    elif state in ("loading", "downloading"):
        names = (
            "YOLOv8 names the 80 COCO classes. The second model for other objects is still "
            + ("downloading (one time only)" if state == "downloading" else "loading")
            + ", so until it is ready only those 80 classes can be named."
        )
    else:
        names = "Only the 80 COCO classes of YOLOv8 can be named right now; the second model for other objects is not running."
    return (
        names + " Anything that cannot be named confidently is shown as *Unknown Object*. "
        "\u201cHolding\u201d is estimated from where your fingertips are in the image, not measured."
    )


def ai_status_items(snapshot: FocusSnapshot, settings: Settings, voice_available: bool) -> tuple[AiStatusItem, ...]:
    """Ready / off / unavailable for the face, hand, object and voice parts of the pipeline."""
    rec = snapshot.recognition
    items = [AiStatusItem("Face & focus", "ready", "green")]

    if not settings.hands.enabled:
        items.append(AiStatusItem("Hands", "off", "gray"))
    elif not rec.hands.enabled:
        items.append(AiStatusItem("Hands", "unavailable", "red"))
    else:
        items.append(AiStatusItem("Hands", "ready", "green"))

    if not settings.objects.enabled:
        items.append(AiStatusItem("Objects", "off", "gray"))
    elif not rec.objects_enabled:
        items.append(AiStatusItem("Objects", "unavailable", "red"))
    else:
        items.append(AiStatusItem("Objects", "ready", "green"))
    items.append(openvocab_status(snapshot, settings))

    if not settings.assistant.voice_enabled and not settings.alerts.enabled:
        items.append(AiStatusItem("Voice", "off", "gray"))
    elif not voice_available:
        items.append(AiStatusItem("Voice", "unavailable", "red"))
    else:
        items.append(AiStatusItem("Voice", "ready", "green"))
    return tuple(items)


# --------------------------------------------------------------------------- #
# Detection history and the captured-images gallery
# --------------------------------------------------------------------------- #
STATUS_WORDS = {"confirmed": "Confirmed", "uncertain": "Uncertain guess", "unknown": "Unknown object"}
STATUS_COLORS = {"confirmed": "green", "uncertain": "orange", "unknown": "violet"}
ASSOCIATION_WORDS = {"held": "Held in hand", "near": "Near the hand", "none": "Not near a hand"}


def record_title(record: ActivityRecord) -> str:
    """``"Mobile Phone"`` -- the name as it was spoken, capitalised for display."""
    return record.label.title() if record.label else "Object"


def record_status_text(record: ActivityRecord) -> str:
    return STATUS_WORDS.get(record.status, record.status.title())


def record_hand_text(record: ActivityRecord) -> str:
    return ASSOCIATION_WORDS.get(record.association, "Not near a hand")


def picture_note(adjustment: PictureAdjustment | None) -> str:
    """A short line under the preview when the picture is being auto-corrected ("" when it is not)."""
    if adjustment is None:
        return ""
    parts = []
    if adjustment.lift_percent >= 5:
        parts.append(f"brightened by about {adjustment.lift_percent}%")
    if max(abs(g - 1.0) for g in adjustment.gains_bgr) >= 0.03:
        parts.append("colour cast reduced")
    return "Picture auto-adjusted: " + ", ".join(parts) + "." if parts else ""


def record_caption(record: ActivityRecord) -> str:
    """The text under a gallery picture: name and confidence, time, a status badge and the hand link.

    Four short lines instead of one long one, so no line wraps and every card in a row has the same height.
    """
    color = STATUS_COLORS.get(record.status, "gray")
    return (
        f"**{record_title(record)}** \u00b7 {record.confidence:.0%}\n\n"
        f":gray[{record.date_text} {record.time_text}]\n\n"
        f":{color}-badge[{record_status_text(record)}]\n\n"
        f"{record_hand_text(record)}"
    )


def history_rows(records: Iterable[ActivityRecord], limit: int = 200) -> list[dict[str, Any]]:
    """Table rows for "Detection History" (newest first, at most ``limit``)."""
    rows: list[dict[str, Any]] = []
    for record in records:
        rows.append(
            {
                "Date": record.date_text,
                "Time": record.time_text,
                "Object": record_title(record),
                "Confidence": f"{record.confidence:.0%}",
                "Status": record_status_text(record),
                "Hand": record_hand_text(record),
                "Recognised by": "Open-vocabulary model" if record.source == "openvocab" else "YOLOv8",
            }
        )
        if len(rows) >= limit:
            break
    return rows


def format_bytes(size: int) -> str:
    """``1536`` -> ``"1.5 KB"``."""
    value = float(max(0, size))
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"  # pragma: no cover - the loop always returns


def storage_summary(count: int, total_bytes: int, max_images: int) -> str:
    """``"3 pictures \u00b7 412.0 KB on disk (the oldest are removed beyond 200)"``."""
    noun = "picture" if count == 1 else "pictures"
    return f"{count} {noun} \u00b7 {format_bytes(total_bytes)} on disk (the oldest are removed beyond {max_images})"


# --------------------------------------------------------------------------- #
# Session statistics
# --------------------------------------------------------------------------- #


def time_by_state_rows(stats: SessionStats) -> list[dict[str, Any]]:
    """Rows ``{"State", "Seconds"}`` for the chart, always in :data:`STATE_ORDER`."""
    return [{"State": state.value.title(), "Seconds": round(stats.time_by_state.get(state.value, 0.0))} for state in STATE_ORDER]


def event_line(event: SessionEvent) -> str:
    """One markdown line for the recent-events list."""
    when = format_duration(event.offset_s)
    if event.kind == "distraction":
        return f":orange[:material/warning:] **{when}** - focus lost ({event.state.title()})"
    detail = f" {event.detail}" if event.detail else ""
    return f":green[:material/check_circle:] **{when}** - back to focused{detail}"


def recent_event_lines(stats: SessionStats, limit: int = 20) -> list[str]:
    """Newest-first markdown lines for the latest ``limit`` events."""
    return [event_line(event) for event in reversed(stats.recent_events[-limit:])]


def distraction_breakdown(stats: SessionStats) -> str:
    """Short text such as ``"2 distracted, 1 phone detected"`` (empty when there were none)."""
    parts = [f"{count} {name.lower()}" for name, count in sorted(stats.events_by_state.items(), key=lambda item: -item[1])]
    return ", ".join(parts)


# --------------------------------------------------------------------------- #
# Settings controls (sidebar) <-> Settings
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SliderSpec:
    """Definition of one threshold slider."""

    key: str
    label: str
    minimum: float
    maximum: float
    step: float
    help: str
    fmt: str | None = None


# Each control maps onto exactly one field of one Settings section.
CONTROL_FIELDS: dict[str, tuple[str, str]] = {
    "camera_index": ("camera", "index"),
    "chat_speak_replies": ("chat", "speak_replies"),
    "picture_enabled": ("picture", "enabled"),
    "picture_white_balance": ("picture", "white_balance"),
    "picture_brightness": ("picture", "brightness"),
    "picture_color": ("picture", "color"),
    "picture_denoise": ("picture", "denoise"),
    "picture_sharpen": ("picture", "sharpen"),
    "voice_enabled": ("alerts", "enabled"),
    "phone_enabled": ("phone", "enabled"),
    "hands_enabled": ("hands", "enabled"),
    "objects_enabled": ("objects", "enabled"),
    "openvocab_enabled": ("openvocab", "enabled"),
    "assistant_voice_enabled": ("assistant", "voice_enabled"),
    "assistant_welcome_enabled": ("assistant", "welcome_enabled"),
    "user_name": ("assistant", "user_name"),
    "speech_rate": ("alerts", "speech_rate"),
    "speech_volume": ("alerts", "volume"),
    "activity_enabled": ("activity", "enabled"),
    "activity_only_in_hand": ("activity", "only_in_hand"),
    "activity_cooldown_s": ("activity", "capture_cooldown_seconds"),
    "ear_threshold": ("eyes", "ear_threshold"),
    "prolonged_closure_s": ("eyes", "prolonged_closure_seconds"),
    "yaw_threshold_deg": ("attention", "yaw_threshold_deg"),
    "pitch_threshold_deg": ("attention", "pitch_threshold_deg"),
    "look_away_s": ("attention", "look_away_seconds"),
    "phone_confidence": ("phone", "confidence"),
    "phone_confirm": ("phone", "confirm_detections"),
    "alert_cooldown_s": ("alerts", "cooldown_seconds"),
    "object_confidence": ("objects", "known_confidence"),
    "object_interval_s": ("objects", "inference_interval_seconds"),
    "assistant_cooldown_s": ("assistant", "cooldown_seconds"),
}

SLIDERS: tuple[SliderSpec, ...] = (
    SliderSpec(
        "ear_threshold", "Eye-closure threshold (EAR)", 0.10, 0.35, 0.01,
        "Eye Aspect Ratio below this value counts as 'eyes closed'. Raise it if closed eyes are missed; "
        "lower it if you wear glasses or have narrow eyes and get false alarms.", "%.2f",
    ),
    SliderSpec(
        "prolonged_closure_s", "Drowsy after eyes closed for (s)", 0.8, 5.0, 0.1,
        "Closures shorter than 0.4 s are normal blinks. Eyes closed at least this long count as drowsy.", "%.1f",
    ),
    SliderSpec(
        "yaw_threshold_deg", "Head turn limit, left/right (°)", 15.0, 60.0, 1.0,
        "How far you may turn your head sideways before it counts as looking away.", "%d",
    ),
    SliderSpec(
        "pitch_threshold_deg", "Head tilt limit, up/down (°)", 10.0, 50.0, 1.0,
        "How far you may tilt your head up or down before it counts as looking away.", "%d",
    ),
    SliderSpec(
        "look_away_s", "Distracted after looking away for (s)", 0.5, 10.0, 0.5,
        "Short glances are ignored; only head turns lasting at least this long count as distraction.", "%.1f",
    ),
    SliderSpec(
        "phone_confidence", "Phone detection confidence", 0.20, 0.90, 0.05,
        "Minimum YOLO confidence for a detection to count. Lower finds more phones but adds false positives.", "%.2f",
    ),
    SliderSpec(
        "phone_confirm", "Detections needed to confirm a phone", 1, 8, 1,
        "A phone must be seen in this many consecutive checks (about 0.3 s apart) before it is reported.", "%d",
    ),
    SliderSpec(
        "alert_cooldown_s", "Voice alert cool-down (s)", 5.0, 120.0, 5.0,
        "Minimum time before the same voice alert may repeat.", "%d",
    ),
    SliderSpec(
        "object_confidence", "Object name confidence", 0.25, 0.90, 0.05,
        "An object's name is shown from this YOLO confidence upwards. Between 0.25 and this value an object "
        "in or near your hand is shown as 'Unknown Object'.", "%.2f",
    ),
    SliderSpec(
        "object_interval_s", "Object check interval (s)", 0.1, 2.0, 0.1,
        "How often YOLO looks for objects (phone detection shares it; the faster of the two settings wins). "
        "Larger values use less CPU but react more slowly.", "%.1f",
    ),
    SliderSpec(
        "assistant_cooldown_s", "Announcement cool-down (s)", 1.0, 30.0, 1.0,
        "The same spoken announcement is not repeated within this time. A different object is announced at once.",
        "%d",
    ),
    SliderSpec(
        "speech_rate", "Speech rate (words per minute)", 100, 260, 10,
        "How fast the offline voice speaks. Applies to focus reminders and object announcements.", "%d",
    ),
    SliderSpec(
        "speech_volume", "Speech volume", 0.1, 1.0, 0.05,
        "Volume of the offline voice, relative to your system volume.", "%.2f",
    ),
    SliderSpec(
        "picture_brightness", "Picture brightness", 0.30, 0.65, 0.01,
        "How bright the middle of the picture should be. A dark webcam picture is lifted toward this; a picture "
        "that is already brighter is left alone. Raise it for a brighter face, lower it if the picture looks washed out.", "%.2f",
    ),
    SliderSpec(
        "picture_color", "Colour strength", 0.8, 1.5, 0.02,
        "1.00 leaves the colours as the camera made them; more makes them more vivid.", "%.2f",
    ),
    SliderSpec(
        "picture_denoise", "Grain reduction", 0.0, 0.9, 0.05,
        "Averages the grain of a dark room away in the parts of the picture that are not moving. A part that moves "
        "is never smoothed, so nothing smears. 0 = off.", "%.2f",
    ),
    SliderSpec(
        "picture_sharpen", "Sharpness (preview only)", 0.0, 1.5, 0.05,
        "Makes edges in the picture shown here crisper. It changes only what you see in this page: detection and the "
        "saved pictures are not affected. Above 1 it starts to look harsh. 0 = as captured.", "%.2f",
    ),
    SliderSpec(
        "activity_cooldown_s", "Same object saved again after (s)", 2.0, 120.0, 1.0,
        "A snapshot of the same object is not saved again within this time.", "%d",
    ),
)

# Which sliders belong to which part of the "Settings" section.
SLIDER_GROUPS: dict[str, tuple[str, ...]] = {
    "focus": (
        "ear_threshold", "prolonged_closure_s", "yaw_threshold_deg", "pitch_threshold_deg",
        "look_away_s", "phone_confidence", "phone_confirm", "alert_cooldown_s",
    ),
    "recognition": ("object_confidence", "object_interval_s"),
    "picture": ("picture_brightness", "picture_color", "picture_denoise", "picture_sharpen"),
    "voice": ("assistant_cooldown_s", "speech_rate", "speech_volume"),
    "gallery": ("activity_cooldown_s",),
}

_SLIDER_BY_KEY = {spec.key: spec for spec in SLIDERS}


def sliders_for(group: str) -> tuple[SliderSpec, ...]:
    """The slider definitions of one settings group (see :data:`SLIDER_GROUPS`)."""
    return tuple(_SLIDER_BY_KEY[key] for key in SLIDER_GROUPS[group])


def _clamp(value: float, spec: SliderSpec) -> float:
    return min(max(value, spec.minimum), spec.maximum)


def controls_from_settings(settings: Settings) -> dict[str, Any]:
    """Initial widget values for ``settings`` (numbers are clamped into their slider's range)."""
    values: dict[str, Any] = {}
    for key, (section, field_name) in CONTROL_FIELDS.items():
        value = getattr(getattr(settings, section), field_name)
        spec = _SLIDER_BY_KEY.get(key)
        if spec is not None:
            value = _clamp(value, spec)
            # Streamlit sliders need value/min/max/step to share one numeric type.
            is_integer_slider = all(isinstance(n, int) for n in (spec.minimum, spec.maximum, spec.step))
            value = int(value) if is_integer_slider else float(value)
        values[key] = value
    return values


def settings_from_controls(base: Settings, values: Mapping[str, Any]) -> Settings:
    """Apply widget ``values`` on top of ``base`` and return validated :class:`Settings`.

    Raises:
        ConfigError: if the combination is invalid (e.g. a blink limit longer than the drowsy limit).
    """
    changes: dict[str, dict[str, Any]] = {}
    for key, (section, field_name) in CONTROL_FIELDS.items():
        if key in values:
            changes.setdefault(section, {})[field_name] = values[key]
    result = base
    for section, section_changes in changes.items():
        result = result.updated(section, **section_changes)
    return result

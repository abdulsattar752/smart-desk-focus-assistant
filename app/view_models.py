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
from typing import Any, Mapping

from src.alerts.announcer import AnnouncementRecord
from src.core.focus_engine import FocusSnapshot, FocusState
from src.core.session_manager import SessionEvent, SessionStats
from src.detection.hand_object import Association
from src.utils.config import Settings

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
        detail = "Low confidence: name not shown" if rec.primary.is_unknown else f"COCO class: {rec.primary.label}"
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
    "voice_enabled": ("alerts", "enabled"),
    "phone_enabled": ("phone", "enabled"),
    "hands_enabled": ("hands", "enabled"),
    "objects_enabled": ("objects", "enabled"),
    "assistant_voice_enabled": ("assistant", "voice_enabled"),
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
)

_SLIDER_BY_KEY = {spec.key: spec for spec in SLIDERS}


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

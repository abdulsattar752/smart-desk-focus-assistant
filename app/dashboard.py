"""Smart Desk Focus Assistant -- Streamlit dashboard.

Run it with::

    streamlit run app/dashboard.py

How the pieces fit together
---------------------------
Streamlit re-executes this script from top to bottom whenever you touch a widget,
so the webcam loop can NOT live in the script.  Instead:

* ``VisionWorker`` (``src/core/worker.py``) runs the camera + detectors on ONE
  background thread and publishes an immutable ``WorkerState`` (the *producer*).
* The ``@st.fragment(run_every=...)`` functions below only *read* that state
  a few times per second and draw it (the *consumers*).  Fragments refresh just
  their own part of the page, so moving a slider never restarts the camera.
* Settings flow the other way through ``worker.update_settings`` and commands
  such as "recalibrate" or "test voice" through ``worker.request_*``.
* The screen recorder is a browser component (``app/components/``): it records in the
  browser tab and never sends video to this server.

The page has nine sections: Live AI Vision, Hand & Object Recognition, Focus Monitoring,
Voice Assistant, Talk to the Assistant, Screen Recording, Detection History, Captured Images Gallery
and Settings.

The worker is created once per server process with ``st.cache_resource`` so
every rerun talks to the same camera owner.  If the browser tab is closed the
worker notices (no more heartbeats) and releases the camera by itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit puts only ``app/`` on sys.path; the ``src`` package lives one level up.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.runtime import configure_runtime  # noqa: E402

configure_runtime()  # must run before torch / mediapipe are imported

import atexit  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.stale_guard import stop_if_stale  # noqa: E402

stop_if_stale()  # a server that started before the code changed would crash below with ImportError / AttributeError

from app.branding import ICON, MOTION_HELP, apply_branding, render_ticker  # noqa: E402
from app.components.screen_recorder import screen_recorder  # noqa: E402
from app.view_models import (  # noqa: E402
    AUTHOR_NAME,
    AUTHOR_ROLE,
    CHAT_EXAMPLES,
    SECTIONS,
    STATE_STYLES,
    ai_status_items,
    announcement_line,
    author_credit,
    build_recognition_tiles,
    build_status_tiles,
    chat_model_line,
    chat_privacy_note,
    chat_source_label,
    controls_from_settings,
    date_line,
    detection_activity_line,
    distraction_breakdown,
    format_duration,
    greeting_title,
    hero_chips,
    history_rows,
    last_capture_line,
    picture_note,
    recent_event_lines,
    recognition_badges,
    recognition_note,
    record_caption,
    settings_from_controls,
    sliders_for,
    storage_summary,
    time_by_state_rows,
    time_greeting,
)
from src.alerts.announcer import voice_test_sentence  # noqa: E402
from src.alerts.voice_alert import VoiceAlertManager, speak_test  # noqa: E402
from src.chat.brain import ChatBrain  # noqa: E402
from src.chat.context import context_from_state  # noqa: E402
from src.chat.listener import MicListener  # noqa: E402
from src.chat.llm import OllamaClient  # noqa: E402
from src.chat.service import LISTENING, THINKING, ChatService, ChatState  # noqa: E402
from src.chat.transcriber import WhisperTranscriber  # noqa: E402
from src.core.activity import ActivityStore, shared_store  # noqa: E402
from src.core.session_manager import SessionStats  # noqa: E402
from src.core.worker import (  # noqa: E402
    STATUS_ERROR,
    STATUS_IDLE,
    STATUS_RUNNING,
    STATUS_STARTING,
    VisionWorker,
    WorkerState,
)
from src.utils.config import ConfigError, Settings, load_settings  # noqa: E402
from src.utils.picture import prepare_preview  # noqa: E402
from src.utils.logger import configure_logging  # noqa: E402
from src.utils.media import DEFAULT_PRESET, PRESETS, convert_to_mp4, find_ffmpeg  # noqa: E402

logger = logging.getLogger("dashboard")

APP_TITLE = "Smart Desk Focus Assistant"
LIVE_REFRESH_S = 0.2  # preview / status refresh while running (about 5 updates per second)
PANEL_REFRESH_S = 0.5  # tiles beside the preview
STARTING_REFRESH_S = 0.5  # polling while models load and the camera opens
SESSION_REFRESH_S = 1.0  # statistics panel
GALLERY_REFRESH_S = 3.0  # the gallery and the history pick up new snapshots at this pace
GALLERY_PAGE = 12  # pictures shown at first; "Show more" adds this many
GALLERY_COLUMNS = 4
# Browsers throttle timers in hidden tabs (about one tick per minute after a few minutes), so the
# watchdog must be generous: it only exists to release the camera if the tab was really closed.
HEARTBEAT_TIMEOUT_S = 180.0

# Screen recorder (runs in the browser; see app/components/screen_recorder.py).
RECORDING_FPS = 30
RECORDING_MAX_MINUTES = 30
RECORDING_BITRATE_MBPS = 2.5

ATTENTION_CAVEAT = (
    "Attention is *estimated* from head direction and eye openness. It is not true eye-gaze tracking: "
    "the app cannot tell which part of the screen you look at, only whether your head faces it."
)


# --------------------------------------------------------------------------- #
# Process-wide resources
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_base_settings() -> Settings:
    """Settings from defaults, ``.env`` and environment variables (read once per server process)."""
    configure_logging()
    return load_settings()


@st.cache_resource(show_spinner=False)
def get_worker() -> VisionWorker:
    """The single background vision worker (one webcam => one owner)."""
    worker = VisionWorker(get_base_settings(), heartbeat_timeout_s=HEARTBEAT_TIMEOUT_S)
    atexit.register(worker.stop)  # release the camera if the server is shut down
    return worker


def build_chat_service(base: Settings, worker: VisionWorker) -> ChatService:
    """Wire the listener, the speech model, the answers and the voice together.

    Building it opens nothing: the microphone is touched only when a question is asked, and the speech model is
    loaded on the first voice question.
    """
    service = ChatService(
        base.chat,
        context=lambda: context_from_state(worker.read(), service.user_name, datetime.now()),
        brain=ChatBrain(base.chat, OllamaClient(base.chat)),
        listener=MicListener(base.chat),
        transcriber=WhisperTranscriber(base.chat),
        speaker=VoiceAlertManager(base.alerts),  # its own voice, so a long answer never delays a focus reminder queue
        hold_voice=worker.set_voice_hold,  # the camera's own spoken alerts stay quiet during a turn
    )
    service.user_name = base.assistant.user_name
    return service


@st.cache_resource(show_spinner=False)
def get_chat_service() -> ChatService:
    """The one conversation: a single microphone, a single speech model and a single chat history per server process."""
    service = build_chat_service(get_base_settings(), get_worker())
    atexit.register(service.close)
    return service


@st.cache_resource(show_spinner=False)
def get_runtime_flags() -> dict[str, bool]:
    """Per-server-process flags (shared by every browser session and rerun)."""
    return {"auto_started": False}


def get_now() -> datetime:
    """The local time used for the greeting (a function so tests can fix it)."""
    return datetime.now()


def get_store(settings: Settings) -> ActivityStore:
    """The gallery's store: the very object the worker saves into (so deletes and saves cannot race)."""
    return shared_store(settings.activity)


def maybe_auto_start(worker: VisionWorker, base: Settings, settings: Settings) -> None:
    """Switch the camera on the first time the page opens after the server started.

    This happens **once per server process**: after you press *Stop monitoring*, reloading the
    page or opening a second tab does not turn the camera back on.  Set ``CAMERA_AUTO_START=false``
    (``.env``) to require the *Start monitoring* button every time.
    """
    flags = get_runtime_flags()
    if flags["auto_started"] or not base.camera.auto_start:
        return
    flags["auto_started"] = True
    if not worker.is_active and worker.read().status == STATUS_IDLE:
        logger.info("Auto-starting the camera (CAMERA_AUTO_START is on).")
        worker.start(settings)
        st.session_state["applied_settings"] = settings


# --------------------------------------------------------------------------- #
# Controls <-> settings
# --------------------------------------------------------------------------- #
def init_controls(base: Settings) -> None:
    """Give every widget its starting value (once per browser session)."""
    for key, value in controls_from_settings(base).items():
        st.session_state.setdefault(key, value)


def reset_controls(base: Settings) -> None:
    """Callback for the "Reset to defaults" button."""
    st.session_state.update(controls_from_settings(base))


def current_settings(base: Settings) -> Settings:
    """Combine the widget values with the base settings; keep the last good value if invalid."""
    values = {key: st.session_state[key] for key in controls_from_settings(base)}
    try:
        settings = settings_from_controls(base, values)
    except ConfigError as exc:
        st.sidebar.error(f"Invalid settings, keeping the previous ones: {exc}")
        settings = st.session_state.get("applied_settings", base)
    return settings


def sync_settings_to_worker(worker: VisionWorker, settings: Settings) -> None:
    """Send changed thresholds to a running worker (they apply from the next frame).

    Only *changes made in this browser session* are sent: a session that has nothing applied yet
    (for example a second tab opened while monitoring runs) just adopts its current values, so it
    cannot overwrite the thresholds of the session that started the worker.
    """
    applied = st.session_state.get("applied_settings")
    if worker.is_active and applied is not None and applied != settings:
        worker.update_settings(settings)
    st.session_state["applied_settings"] = settings


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def render_sidebar(worker: VisionWorker, base: Settings, status: str) -> None:
    """Start/stop, recalibrate, camera choice, the section index and the privacy notes."""
    active = worker.is_active
    with st.sidebar:
        st.markdown("### :material/tune: Controls")

        if not active:
            if st.button(
                "Start monitoring", key="start_btn", type="primary", icon=":material/play_arrow:", width="stretch"
            ):
                worker.start(current_settings(base))
                st.session_state["applied_settings"] = current_settings(base)
                st.rerun()
        else:
            if st.button("Stop monitoring", key="stop_btn", icon=":material/stop:", width="stretch"):
                with st.spinner("Stopping and releasing the camera..."):
                    worker.stop()
                st.rerun()

        st.button(
            "Recalibrate head position",
            key="recalibrate_btn",
            icon=":material/center_focus_weak:",
            width="stretch",
            disabled=status != STATUS_RUNNING,
            on_click=worker.request_recalibration,
            help="Look straight at your screen, then press this. It re-learns what 'facing the screen' means "
            "for your seating position and camera angle.",
        )
        st.number_input(
            "Camera index",
            min_value=0,
            max_value=9,
            step=1,
            key="camera_index",
            disabled=active,
            help="0 is the default webcam. Change it only while monitoring is stopped.",
        )
        st.toggle("Animated effects", key="ui_motion", help=MOTION_HELP)

        st.markdown("### :material/list: Sections")
        st.markdown("\n".join(f"- {section.icon} [{section.title}](#{section.anchor})" for section in SECTIONS))

        with st.expander("Privacy", icon=":material/lock:"):
            st.caption(
                "Everything runs on this computer. The camera video is never recorded or uploaded. "
                "Only numeric session summaries are written to `logs/sessions.jsonl`, and detection snapshots "
                "(if switched on) stay in the local `activity/` folder."
            )
            if base.camera.auto_start:
                st.caption(
                    "The camera switches on automatically when the page first opens. "
                    "Set `CAMERA_AUTO_START=false` in `.env` to start it only with the button."
                )
        st.caption(f":material/badge: {author_credit()}")


def rerun_if_status_changed(status: str) -> None:
    """Refresh the whole page (sidebar buttons, refresh rates) when the worker changes status.

    The status can change without a click -- models finished loading, the camera failed,
    the watchdog stopped the worker -- so the live fragment watches for it.
    """
    previous = st.session_state.get("seen_status")
    st.session_state["seen_status"] = status
    if previous is not None and previous != status:
        st.rerun()


def section_header(index: int) -> None:
    """The numbered header of one of the nine sections (it carries the anchor the sidebar links to)."""
    section = SECTIONS[index]
    with st.container(key=f"hx_section_{index}"):  # the key is how the stylesheet finds the section headings
        st.header(f"{section.icon} {section.title}", anchor=section.anchor)
        if section.blurb:
            st.caption(section.blurb)


# --------------------------------------------------------------------------- #
# Page header: greeting, state chips and the author credit
# --------------------------------------------------------------------------- #
def render_hero(settings: Settings, status: str, now: datetime) -> None:
    """A time-of-day greeting, the welcome, what is on right now, and who prepared the app."""
    greeting = time_greeting(now)
    with st.container(border=True, key="hx_hero"):
        left, right = st.columns([3, 2], gap="large", vertical_alignment="center")
        with left:
            st.caption(f"{greeting.icon} Welcome \u00b7 {date_line(now)}")
            st.markdown(f"## :green[{greeting_title(settings.assistant.user_name, now)}]")
            st.write("Real-time focus monitoring with your webcam. Everything runs on this computer: no cloud, no uploads.")
            if greeting.note:
                st.caption(f":material/self_improvement: {greeting.note}")
            st.markdown(" ".join(chip.markdown for chip in hero_chips(status, settings)))
        with right, st.container(border=True, key="hx_whoami"):
            st.caption(":material/badge: Prepared by")
            st.markdown(f"#### {AUTHOR_NAME}")
            st.caption(AUTHOR_ROLE)


# --------------------------------------------------------------------------- #
# Section 1: Live AI Vision
# --------------------------------------------------------------------------- #
IDLE_STEPS: tuple[tuple[str, str, str], ...] = (
    (":material/play_circle:", "1. Start monitoring", "Press the button in the sidebar. The models load in about 10-15 seconds."),
    (":material/center_focus_weak:", "2. Look at the screen", "For about 3 seconds, so the app learns how you sit."),
    (":material/front_hand:", "3. Hold an object", "Hold something in your hand to see it named, spoken and saved."),
)


def render_idle() -> None:
    with st.container(border=True):
        st.markdown("### :material/videocam_off: Camera is off")
        st.write(
            "Press **Start monitoring** in the sidebar. The first start loads the models and opens the "
            "webcam, which can take 10-15 seconds."
        )
        steps = st.grid(3, gap="small", border=True)
        for icon, title, text in IDLE_STEPS:
            with steps.cell():
                st.markdown(f"**{icon} {title}**")
                st.caption(text)
        st.caption(ATTENTION_CAVEAT)
        st.caption("**Hand & Object Recognition** appears below as soon as the camera is on.")


def render_starting() -> None:
    with st.container(border=True):
        st.markdown("### :material/hourglass_top: Starting...")
        st.write("Loading the face, hand and object models and opening the camera. This takes about 10-15 seconds.")
        st.caption("The very first run also downloads about 10 MB of model files (one time only).")
        st.skeleton(height=240)


def render_error(state: WorkerState) -> None:
    st.error(state.error or "Monitoring stopped unexpectedly.", icon=":material/error:")
    with st.expander("Troubleshooting", icon=":material/build:", expanded=True):
        st.markdown(
            "- Close other apps that may be using the webcam (Teams, Zoom, browser tabs).\n"
            "- Windows: *Settings > Privacy & security > Camera* must allow desktop apps.\n"
            "- Try another **Camera index** in the sidebar (external webcams are often 1).\n"
            "- Run `python main.py --check` in a terminal for a full self-test."
        )


def frame_to_jpeg(frame_bgr: np.ndarray, quality: int = 90) -> bytes:
    """Encode a BGR frame as JPEG in memory.

    Doing it with OpenCV is several times faster than letting Streamlit convert the
    array through Pillow on every refresh.  The bytes live only in memory and are
    replaced on the next refresh; nothing is written to disk.
    """
    ok, encoded = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Could not encode the preview frame")
    return encoded.tobytes()


def frame_to_png(frame_bgr: np.ndarray) -> bytes:
    """Encode a BGR frame as PNG (the "download camera snapshot" button)."""
    ok, encoded = cv2.imencode(".png", frame_bgr)
    if not ok:
        raise RuntimeError("Could not encode the snapshot")
    return encoded.tobytes()


def voice_caption(settings: Settings, state: WorkerState) -> str:
    result = state.result
    if not settings.alerts.enabled:
        return ":material/volume_off: Voice alerts are off."
    if result is None or not result.voice_available:
        return ":material/volume_off: Voice alerts are unavailable (no speech engine found)."
    if result.last_alert is None:
        return ":material/volume_up: Voice alerts are on. Nothing has been spoken yet."
    ago = max(0.0, time.monotonic() - result.last_alert.at)
    return f":material/volume_up: Last voice alert: \u201c{result.last_alert.message}\u201d ({ago:.0f} s ago)"


def render_vision(settings: Settings, state: WorkerState) -> None:
    """The camera picture with its overlay, the focus state, the AI status and what was last said and saved."""
    result = state.result
    assert result is not None
    snapshot = result.snapshot
    style = STATE_STYLES[snapshot.state]

    for warning in state.warnings:
        st.warning(warning, icon=":material/warning:")

    if snapshot.attention.calibrating:
        st.info(
            "Calibrating: look at your screen naturally for a few seconds. Head direction is not judged yet.",
            icon=":material/center_focus_strong:",
        )
    elif snapshot.attention.calibration_failed:
        st.warning(
            "Calibration was skipped because your head was turned away. Look at the screen and press "
            "**Recalibrate head position**.",
            icon=":material/warning:",
        )

    preview, details = st.columns([3, 2], gap="large")
    with preview:
        with st.container(key="hx_preview"):  # the page's scan-line effect is kept off the camera picture
            st.image(
                # Shrunk and sharpened for the eye only: detection and the saved pictures use the full frame.
                frame_to_jpeg(prepare_preview(result.frame, sharpen=settings.picture.sharpen if settings.picture.enabled else 0.0)),
                width="stretch",
                alt=f"Live webcam preview with detection overlay. Current state: {snapshot.state.value.lower()}.",
            )
        st.caption(
            "Colours: **green** face and held objects \u00b7 **cyan** hands \u00b7 **amber** near a hand "
            "\u00b7 **violet** unknown object \u00b7 **gray** still confirming. A trailing ? marks a guess."
        )
        note = picture_note(result.picture)
        if note:
            st.caption(f":material/photo_camera: {note}")
    with details:
        with st.container(border=True):
            st.markdown(f"## :{style.color}[{style.icon} {snapshot.state.value}]")
            st.caption(f"{style.headline} In this state for {format_duration(snapshot.state_duration_s)}.")

        st.markdown(
            "**AI status** "
            + " ".join(f":{item.color}-badge[{item.name}: {item.state}]" for item in ai_status_items(snapshot, settings, result.voice_available))
        )
        st.caption(f"Detection activity: {detection_activity_line(snapshot, settings)}")
        st.caption(announcement_line(result.last_announcement, settings, result.voice_available, time.monotonic()))
        st.caption(last_capture_line(result.last_capture, settings))
        st.caption(f"{result.fps:.0f} fps \u00b7 {snapshot.processing_ms:.0f} ms/frame")


def vision_view(settings: Settings) -> None:
    """Fragment body: banner, webcam preview and AI status (refreshed several times per second)."""
    state = get_worker().read()  # reading is also the "UI is still here" heartbeat
    rerun_if_status_changed(state.status)

    if state.status == STATUS_ERROR:
        render_error(state)
    elif state.status == STATUS_STARTING or (state.status == STATUS_RUNNING and state.result is None):
        render_starting()
    elif state.status == STATUS_RUNNING:
        render_vision(settings, state)
    else:
        render_idle()


# --------------------------------------------------------------------------- #
# Section 2: Hand & Object Recognition
# --------------------------------------------------------------------------- #
def render_recognition(settings: Settings, state: WorkerState) -> None:
    """Status badges, hand/object tiles, the hand link and the voice assistant switch."""
    result = state.result
    assert result is not None

    badges = recognition_badges(result.snapshot, settings)
    if badges:
        st.markdown(" ".join(badge.markdown for badge in badges))
    else:
        st.caption("Nothing to report yet: show a hand or an object to the camera.")

    grid = st.grid(3, min_column_width=170, gap="small", border=True)
    for tile in build_recognition_tiles(result.snapshot, settings, result.voice_available):
        with grid.cell():
            st.caption(tile.label)
            st.markdown(f"**:{tile.color}[{tile.icon} {tile.value}]**")
            st.caption(tile.detail)

    st.caption(recognition_note(result.snapshot, settings))


def recognition_view(settings: Settings) -> None:
    state = get_worker().read()
    if state.status == STATUS_RUNNING and state.result is not None:
        render_recognition(settings, state)
    else:
        st.caption("Hand and object recognition starts with the camera.")


# --------------------------------------------------------------------------- #
# Section 3: Focus Monitoring
# --------------------------------------------------------------------------- #
def render_focus_tiles(settings: Settings, state: WorkerState) -> None:
    result = state.result
    assert result is not None
    snapshot = result.snapshot

    tiles = build_status_tiles(snapshot, settings.phone.enabled)
    grid = st.grid(4, min_column_width=140, gap="small", border=True)
    for tile in tiles:
        with grid.cell():
            st.caption(tile.label)
            st.markdown(f"**:{tile.color}[{tile.icon} {tile.value}]**")
            st.caption(tile.detail)

    eyes, attention = snapshot.eyes, snapshot.attention
    ear = "n/a" if eyes.ear is None else f"{eyes.ear:.2f}"
    yaw = "n/a" if attention.yaw is None else f"{attention.yaw:+.0f}\u00b0"
    pitch = "n/a" if attention.pitch is None else f"{attention.pitch:+.0f}\u00b0"
    st.caption(f"Signals: EAR {ear} \u00b7 yaw {yaw} \u00b7 pitch {pitch} \u00b7 blinks {eyes.blink_count}")
    st.caption(voice_caption(settings, state))


def focus_view(settings: Settings) -> None:
    state = get_worker().read()
    if state.status == STATUS_RUNNING and state.result is not None:
        render_focus_tiles(settings, state)
    else:
        st.caption("Face, eye, head-direction and phone status appear here while the camera is on.")


def render_stats(stats: SessionStats, live: bool) -> None:
    st.subheader("Current session" if live else "Last session", anchor=False)

    with st.container(horizontal=True):
        st.metric("Session time", format_duration(stats.duration_s), border=True)
        st.metric(
            "Focus score",
            f"{stats.focus_percent:.0f}%",
            border=True,
            help="Time spent FOCUSED divided by all tracked time. The time before you were first seen "
            "focused (camera start-up, calibration) is not counted.",
        )
        st.metric(
            "Distraction events",
            stats.distraction_events,
            border=True,
            help="How many times focus was lost. A distraction that turns into a different one "
            "(e.g. looking away, then picking up a phone) counts once.",
        )
        st.metric("Focused time", format_duration(stats.focused_s), border=True)

    breakdown = distraction_breakdown(stats)
    st.caption(f"Distractions by cause: {breakdown}." if breakdown else "No distraction events yet.")

    chart_col, events_col = st.columns(2)
    with chart_col, st.container(border=True):
        st.markdown("**Time in each state** (seconds)")
        rows = time_by_state_rows(stats)
        tracked = sum(row["Seconds"] for row in rows)
        st.echarts_chart(
            {
                "tooltip": {"valueFormatter": "%d s"},
                "grid": {"left": 8, "right": 24, "top": 8, "bottom": 8, "containLabel": True},
                "dataset": {"source": pd.DataFrame(rows)},
                "xAxis": {"type": "value", "minInterval": 1},
                "yAxis": {"type": "category", "inverse": True},
                "series": [{"type": "bar", "colorBy": "data", "encode": {"x": "Seconds", "y": "State"}}],
            },
            height=230,
            alt=f"Seconds spent in each focus state; {rows[0]['Seconds']} of {tracked} tracked seconds were focused.",
        )
    with events_col, st.container(border=True, height=300):
        st.markdown("**Recent events**")
        lines = recent_event_lines(stats)
        if lines:
            for line in lines:
                st.markdown(line)
        else:
            st.caption("Events appear here when focus is lost or regained.")


def session_panel() -> None:
    """Fragment body: session statistics (refreshed once per second)."""
    state = get_worker().read()
    live = state.status == STATUS_RUNNING and state.result is not None
    stats = state.result.stats if live and state.result is not None else state.final_stats

    if stats is None or stats.duration_s <= 0:
        st.caption("Session statistics appear here once monitoring has started.")
        return
    render_stats(stats, live)


# --------------------------------------------------------------------------- #
# Section 4: Voice Assistant
# --------------------------------------------------------------------------- #
def run_voice_test(worker: VisionWorker, settings: Settings) -> None:
    """Say the test sentence: through the running session, or with a short-lived speaker when monitoring is off."""
    sentence = voice_test_sentence(settings.assistant.user_name)
    if worker.is_active:
        worker.request_voice_test()
        st.toast("Voice test sent. You should hear it in a moment.", icon=":material/volume_up:")
        return
    with st.spinner("Speaking..."):
        ok, message = speak_test(settings.alerts, sentence)
    if ok:
        st.toast(message, icon=":material/volume_up:")
    else:
        st.error(message, icon=":material/volume_off:")


def render_voice_controls(worker: VisionWorker, settings: Settings) -> None:
    left, right = st.columns(2, gap="large")
    with left:
        st.toggle(
            "Voice assistant",
            key="assistant_voice_enabled",
            help="Speaks what it recognises, e.g. \u201cYou are holding a book.\u201d Separate from the focus "
            "reminders below.",
        )
        st.toggle(
            "Spoken welcome",
            key="assistant_welcome_enabled",
            help="Says \u201cGood afternoon, <your name>. Welcome. Are you ready to focus?\u201d each time monitoring "
            "starts, then names what you hold. It only speaks; to talk to the assistant use the next section. Takes effect at the next start.",
        )
        st.toggle("Voice alerts", key="voice_enabled", help="Speak short focus reminders (offline text-to-speech).")
        st.text_input(
            "Your name",
            key="user_name",
            max_chars=60,
            help="The assistant addresses you by this name. Leave it empty to be addressed without a name.",
        )
    with right:
        for spec in sliders_for("voice"):
            st.slider(
                spec.label,
                min_value=spec.minimum,
                max_value=spec.maximum,
                step=spec.step,
                key=spec.key,
                format=spec.fmt,
                help=spec.help,
            )
    st.button(
        "Test voice",
        key="test_voice_btn",
        icon=":material/record_voice_over:",
        on_click=run_voice_test,
        args=(worker, settings),
        help="Speaks a short sentence with the current name, speed and volume. Works with the camera on or off.",
    )


def voice_status_view(settings: Settings) -> None:
    """Fragment body: the last thing the assistant said (refreshed once per second)."""
    state = get_worker().read()
    result = state.result if state.status == STATUS_RUNNING else None
    if result is None:
        st.caption(announcement_line(None, settings, True, time.monotonic()))
        return
    st.caption(announcement_line(result.last_announcement, settings, result.voice_available, time.monotonic()))
    st.caption(voice_caption(settings, state))


# --------------------------------------------------------------------------- #
# Section 5: Talk to the Assistant
# --------------------------------------------------------------------------- #
CHAT_POLL_S = 0.5  # how often the conversation is redrawn while a question is being answered


def submit_chat_text(service: ChatService) -> None:
    """Callback of the typed-question form."""
    service.ask_text(st.session_state.get("chat_text", ""))


def sync_chat_service(service: ChatService, settings: Settings) -> None:
    """Hand changed chat or voice settings to the service (only when something differs from what it was given)."""
    if st.session_state.get("applied_chat") != settings.chat:
        service.update_config(settings.chat)
        st.session_state["applied_chat"] = settings.chat
    if st.session_state.get("applied_chat_voice") != settings.alerts:
        service.update_voice(settings.alerts)
        st.session_state["applied_chat_voice"] = settings.alerts
    service.user_name = settings.assistant.user_name


def render_chat_controls(service: ChatService, settings: Settings) -> ChatState:
    """The buttons, the typed-question box and the notes.  Returns the state they were drawn for."""
    state = service.state()
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.button(
            "Ask by voice",
            key="chat_voice_btn",
            type="primary",
            icon=":material/mic:",
            width="stretch",
            disabled=state.busy,
            on_click=service.ask_by_voice,
            help="Press it, then speak your question in English. It listens until you stop talking (at most about "
            "12 seconds). The first time it also has to load the speech model, which takes a while.",
        )
        st.button(
            "Cancel",
            key="chat_cancel_btn",
            icon=":material/stop:",
            width="stretch",
            disabled=not state.busy,
            on_click=service.cancel,
            help="Stop listening. A sentence that is already being spoken is finished.",
        )
        st.toggle(
            "Speak the answers",
            key="chat_speak_replies",
            help="Read each answer aloud as well as showing it. Turn it off to get text only.",
        )
        st.button(
            "Clear conversation",
            key="chat_clear_btn",
            icon=":material/delete_sweep:",
            width="stretch",
            disabled=state.busy or not state.turns,
            on_click=service.clear,
        )
    with right:
        with st.form("chat_form", clear_on_submit=True, border=False):
            st.text_input(
                "Or type a question",
                key="chat_text",
                max_chars=300,
                placeholder="For example: what do you see?",
                disabled=state.busy,
            )
            st.form_submit_button(
                "Ask", key="chat_ask_btn", icon=":material/send:", disabled=state.busy, on_click=submit_chat_text, args=(service,)
            )
        st.caption(
            "Built-in answers, worked out from the live numbers: " + " \u00b7 ".join(f"\u201c{q}\u201d" for q in CHAT_EXAMPLES) + "."
        )
        st.caption(chat_model_line(service.llm_status()))
    return state


def chat_view(service: ChatService) -> None:
    """Fragment body: what is happening now and the conversation so far (redrawn while a question is running)."""
    state = service.state()
    was_busy = st.session_state.get("chat_was_busy", False)
    st.session_state["chat_was_busy"] = state.busy
    if was_busy and not state.busy:
        st.rerun()  # the answer is ready: redraw the whole page so the buttons come back and the polling stops

    if state.phase == LISTENING:
        st.info(state.detail, icon=":material/mic:")
    elif state.busy:
        st.info(state.detail, icon=":material/hourglass_top:")
    if state.notice and not state.busy:
        st.warning(state.notice, icon=":material/hearing_disabled:")
    if state.error and not state.busy:
        st.error(state.error, icon=":material/error:")

    pending = state.phase == THINKING and bool(state.heard)
    if not state.turns and not pending:
        return
    with st.container(border=True, height=360):
        for turn in state.turns:
            with st.chat_message("user", avatar=":material/person:"):
                st.write(turn.question)
            with st.chat_message("assistant", avatar=":material/smart_toy:"):
                st.write(turn.answer)
                st.caption(chat_source_label(turn.source))
        if pending:
            with st.chat_message("user", avatar=":material/person:"):
                st.write(state.heard)
            with st.chat_message("assistant", avatar=":material/smart_toy:"):
                st.caption("Thinking...")


def render_chat(service: ChatService, settings: Settings) -> None:
    if not settings.chat.enabled:
        st.info("Talking to the assistant is switched off (`CHAT_ENABLED=false` in `.env`).", icon=":material/mic_off:")
        return
    sync_chat_service(service, settings)
    state = render_chat_controls(service, settings)
    st.session_state["chat_was_busy"] = state.busy
    st.fragment(chat_view, run_every=CHAT_POLL_S if state.busy else None)(service)
    st.caption(chat_privacy_note(settings.chat.whisper_auto_download))


# --------------------------------------------------------------------------- #
# Section 6: Screen Recording
# --------------------------------------------------------------------------- #
def render_recording(worker: VisionWorker) -> None:
    st.caption(
        "Records this whole dashboard (camera view, boxes, status, charts) using your browser's screen capture. "
        "The video stays in this browser tab until you press **Download recording**; nothing is uploaded or "
        "saved by the app. To share it on WhatsApp, Google Drive or social apps, run it through "
        "**Make a shareable MP4** below first."
    )
    screen_recorder(
        key="screen_recorder",
        fps=RECORDING_FPS,
        max_minutes=RECORDING_MAX_MINUTES,
        bitrate_mbps=RECORDING_BITRATE_MBPS,
    )

    state = worker.read()
    snapshot_ready = state.status == STATUS_RUNNING and state.result is not None
    st.download_button(
        "Download camera snapshot (PNG)",
        data=lambda: frame_to_png(worker.read().result.frame) if worker.read().result is not None else b"",
        file_name=f"smart-desk-focus-camera-{datetime.now():%Y-%m-%d_%H-%M-%S}.png",
        mime="image/png",
        key="camera_snapshot_btn",
        icon=":material/photo_camera:",
        on_click="ignore",
        disabled=not snapshot_ready,
        help="The current camera picture with the detection overlay. It is created when you click and is not stored.",
    )

    with st.expander(
        "Make a shareable MP4 (for WhatsApp, Google Drive, Instagram, YouTube ...)", icon=":material/share:", expanded=True
    ):
        render_conversion()

    with st.expander("About recordings: audio, file type, MP4 and OBS Studio", icon=":material/info:"):
        st.markdown(
            f"""
- **Permission.** Your browser asks what to share (this tab, a window or the entire screen) and shows its own
  \u201csharing\u201d indicator. Pick **this browser tab** to record just the dashboard.
- **Audio.** The voice assistant speaks through your speakers, not through the browser. It is only in the
  recording if you choose **Entire screen** and tick **Also share system audio**. After each recording the
  panel says whether an audio track was really captured; it never claims audio that is not there.
- **File type.** Chrome and Edge record **MP4** when the browser supports it and **WebM** otherwise. The
  panel shows which one you got. Both are made for playing on your own computer: WhatsApp, Google Drive and
  social apps often refuse them, so run the file through **Make a shareable MP4** first.
- **Length.** The recording is held in memory until you download it, so it stops by itself after
  {RECORDING_MAX_MINUTES} minutes. Use **OBS Studio** for long sessions.
- **No microphone.** The microphone is never used.
"""
        )

    with st.expander("Prefer OBS Studio?", icon=":material/movie:"):
        st.markdown(
            "OBS Studio is a free recorder that writes MP4 files and can include system audio and your "
            "microphone. In OBS: **Sources \u2192 + \u2192 Window Capture** (pick the browser showing this dashboard), "
            "then **Start Recording**. Use it for long sessions or when you need the voice in the file."
        )


def render_conversion() -> None:
    ffmpeg = find_ffmpeg()
    st.caption(
        "A browser's recording is a WebM file or a special \u201cfragmented\u201d MP4, and WhatsApp, Google Drive, Instagram "
        "and other apps often refuse those. Pick the file you downloaded above and get a standard MP4 that they accept. "
        "It is converted on this computer; the video is not uploaded anywhere."
    )
    if ffmpeg is None:
        st.info(
            "FFmpeg is not installed on this computer, so recordings cannot be converted here. Run "
            "`pip install -r requirements.txt` in this project's environment (it adds an FFmpeg that stays inside the "
            "project) or `winget install Gyan.FFmpeg`, then restart the dashboard. Or record with OBS Studio, "
            "which writes MP4 directly.",
            icon=":material/info:",
        )
    uploaded = st.file_uploader(
        "Choose the recording you downloaded",
        type=["webm", "mp4", "mkv", "mov"],
        key="recording_upload",
        disabled=ffmpeg is None,
        help="A .webm or .mp4 file from the recorder above (or from any other screen recorder).",
    )
    preset_keys = list(PRESETS)
    st.radio(
        "Size",
        preset_keys,
        key="convert_preset",
        format_func=lambda key: PRESETS[key].label,
        captions=[PRESETS[key].help for key in preset_keys],
        disabled=ffmpeg is None,
    )
    if uploaded is None:
        st.session_state.pop("mp4_result", None)
        return
    if st.button("Make shareable MP4", key="convert_btn", type="primary", icon=":material/transform:"):
        with st.spinner("Converting... this takes roughly as long as the recording lasted, or less."):
            result = convert_to_mp4(
                uploaded.getvalue(), ffmpeg=ffmpeg, preset=st.session_state.get("convert_preset", DEFAULT_PRESET)
            )
        st.session_state["mp4_result"] = (Path(uploaded.name).stem, result)
    stored = st.session_state.get("mp4_result")
    if stored is None:
        return
    stem, result = stored
    if result.ok and result.data is not None:
        st.success(result.message, icon=":material/check_circle:")
        st.download_button(
            "Download MP4",
            data=result.data,
            file_name=f"{stem}-shareable.mp4",
            mime="video/mp4",
            key="mp4_download",
            icon=":material/download:",
            on_click="ignore",
        )
    else:
        st.error(result.message, icon=":material/error:")


# --------------------------------------------------------------------------- #
# Sections 6 and 7: Detection History, Captured Images Gallery
# --------------------------------------------------------------------------- #
def history_view(settings: Settings) -> None:
    """Fragment body: a table of everything the gallery saved, newest first."""
    store = get_store(settings)
    records = store.records()
    if not records:
        st.caption(
            "No detections yet. Hold an object in front of the camera: the first time it is recognised it "
            "appears here and in the gallery."
            if settings.activity.enabled
            else "Automatic capture is off, so no detection history is kept. Switch it on in the gallery section."
        )
        return
    rows = history_rows(records)
    frame = pd.DataFrame(rows)
    st.dataframe(frame, hide_index=True, width="stretch", height=min(420, 40 + 35 * len(rows)))
    st.download_button(
        "Download history (CSV)",
        data=lambda: frame.to_csv(index=False),
        file_name="smart-desk-focus-detections.csv",
        mime="text/csv",
        key="history_csv_btn",
        icon=":material/download:",
        on_click="ignore",
    )


def delete_one(store: ActivityStore, record_id: str) -> None:
    store.delete([record_id])


def ask_delete_all() -> None:
    st.session_state["confirm_delete_all"] = True


def cancel_delete_all() -> None:
    st.session_state["confirm_delete_all"] = False


def confirm_delete_all(store: ActivityStore) -> None:
    store.delete_all()
    st.session_state["confirm_delete_all"] = False
    st.session_state["gallery_limit"] = GALLERY_PAGE


def show_more() -> None:
    st.session_state["gallery_limit"] = st.session_state.get("gallery_limit", GALLERY_PAGE) + GALLERY_PAGE


def render_gallery_controls(settings: Settings) -> None:
    """The capture switches (above the live gallery, so changing them never refreshes the pictures)."""
    cols = st.columns([1, 1, 2], gap="large")
    with cols[0]:
        st.toggle(
            "Automatic capture",
            key="activity_enabled",
            help="Saves a picture when a new object appears in your hand. Off = nothing is saved.",
        )
    with cols[1]:
        st.toggle(
            "Only objects in or near a hand",
            key="activity_only_in_hand",
            help="Off also saves objects that are only seen on the desk.",
        )
    with cols[2]:
        for spec in sliders_for("gallery"):
            st.slider(
                spec.label, min_value=spec.minimum, max_value=spec.maximum, step=spec.step,
                key=spec.key, format=spec.fmt, help=spec.help,
            )
    st.caption(
        "Pictures are a **crop around your hand and the object**, not the whole camera frame"
        + (" (the full frame is saved because `ACTIVITY_FULL_FRAME` is on)." if settings.activity.full_frame else ".")
        + " They are stored only in the local `activity/` folder, which is excluded from git."
    )


def gallery_view(settings: Settings) -> None:
    """Fragment body: the captured pictures with name, time, confidence and status."""
    store = get_store(settings)
    records = store.records()
    count = len(records)

    st.caption(storage_summary(count, store.total_bytes(), settings.activity.max_images))
    actions = st.columns([1, 1, 3])
    with actions[0]:
        st.download_button(
            "Download all (ZIP)",
            data=store.zip_bytes,
            file_name=f"smart-desk-focus-detections-{datetime.now():%Y-%m-%d_%H-%M-%S}.zip",
            mime="application/zip",
            key="zip_btn",
            icon=":material/folder_zip:",
            on_click="ignore",
            disabled=count == 0,
            help="All pictures plus a detections.csv with name, time, confidence and status.",
        )
    with actions[1]:
        st.button(
            "Delete all pictures",
            key="delete_all_btn",
            icon=":material/delete_forever:",
            on_click=ask_delete_all,
            disabled=count == 0,
        )

    if st.session_state.get("confirm_delete_all") and count:
        with st.container(border=True):
            st.warning(f"Permanently delete all {count} saved pictures from this computer?", icon=":material/warning:")
            yes, no, _ = st.columns([1, 1, 3])
            yes.button("Yes, delete all", key="confirm_delete_btn", type="primary", on_click=confirm_delete_all, args=(store,))
            no.button("Cancel", key="cancel_delete_btn", on_click=cancel_delete_all)

    if not count:
        st.caption(
            "The gallery is empty. A picture is saved the first time a new object is recognised in your hand."
            if settings.activity.enabled
            else "Automatic capture is off. Switch it on above to build a gallery."
        )
        return

    limit = st.session_state.get("gallery_limit", GALLERY_PAGE)
    for start in range(0, min(limit, count), GALLERY_COLUMNS):
        columns = st.columns(GALLERY_COLUMNS)
        for column, record in zip(columns, records[start : min(start + GALLERY_COLUMNS, limit)]):
            with column, st.container(border=True, height="stretch"):
                data = store.image_bytes(record)
                if data is None:
                    st.caption("The picture file was removed.")
                else:
                    st.image(data, width="stretch", alt=f"Snapshot of {record.label} at {record.time_text}")
                st.markdown(record_caption(record))
                st.download_button(
                    "Download",
                    data=data or b"",
                    file_name=record.image,
                    mime="image/jpeg",
                    key=f"dl_{record.id}",
                    icon=":material/download:",
                    on_click="ignore",
                    disabled=data is None,
                    width="stretch",
                )
                st.button(
                    "Delete",
                    key=f"del_{record.id}",
                    icon=":material/delete:",
                    on_click=delete_one,
                    args=(store, record.id),
                    width="stretch",
                )
    if count > limit:
        st.button(f"Show more ({count - limit} older)", key="show_more_btn", on_click=show_more)


# --------------------------------------------------------------------------- #
# Section 9: Settings
# --------------------------------------------------------------------------- #
def render_settings(base: Settings) -> None:
    detect, thresholds = st.columns([1, 2], gap="large")
    with detect:
        st.markdown("**Detectors**")
        st.toggle(
            "Phone detection",
            key="phone_enabled",
            help="Uses YOLOv8 to look for a phone in the camera view. Turn it off to save CPU.",
        )
        st.toggle(
            "Hand tracking",
            key="hands_enabled",
            help="MediaPipe finds up to two hands and draws their landmarks. Needed to tell whether you are "
            "holding an object. Turn it off to save CPU.",
        )
        st.toggle(
            "Object recognition",
            key="objects_enabled",
            help="Names everyday objects (phone, bottle, book, cup, ...) with YOLOv8, which knows 80 classes.",
        )
        st.toggle(
            "Open vocabulary (other objects)",
            key="openvocab_enabled",
            help="A second model that tries to name objects outside YOLOv8's 80 classes while they are in your "
            "hand. It runs in the background, needs about 1 GB of memory and a one-time ~600 MB download, and "
            "its names are guesses: uncertain ones are marked with \u201c?\u201d. Needs hand tracking.",
        )
        st.markdown("**Picture**")
        st.toggle(
            "Improve picture",
            key="picture_enabled",
            help="Brightens a dark webcam picture, keeps the blacks deep, averages the grain away in still parts and "
            "gives the colours a little more life, before anything is detected. It does not change skin tone on "
            "purpose: it meters the whole middle of the picture, not the face. Turn it off to see the camera's own picture.",
        )
    with thresholds:
        with st.expander("Focus thresholds", icon=":material/tune:"):
            for spec in sliders_for("focus"):
                st.slider(
                    spec.label, min_value=spec.minimum, max_value=spec.maximum, step=spec.step,
                    key=spec.key, format=spec.fmt, help=spec.help,
                )
        with st.expander("Object recognition thresholds", icon=":material/category:"):
            for spec in sliders_for("recognition"):
                st.slider(
                    spec.label, min_value=spec.minimum, max_value=spec.maximum, step=spec.step,
                    key=spec.key, format=spec.fmt, help=spec.help,
                )
        with st.expander("Picture quality", icon=":material/photo_camera:"):
            st.toggle(
                "Reduce a colour cast",
                key="picture_white_balance",
                help="Gently corrects a strong yellow or blue tint (a warm lamp, a bright screen). Small tints "
                "are left to the camera, so faces are not turned grey.",
            )
            for spec in sliders_for("picture"):
                st.slider(
                    spec.label, min_value=spec.minimum, max_value=spec.maximum, step=spec.step,
                    key=spec.key, format=spec.fmt, help=spec.help,
                )
            st.caption("Applies only when *Improve picture* is on.")
        st.button(
            "Reset to defaults",
            key="reset_btn",
            icon=":material/restart_alt:",
            on_click=reset_controls,
            args=(base,),
        )
    st.caption(
        "Changes apply immediately while the camera is running and last until you reload the page. "
        "To change a default for good, edit `.env` (see `.env.example`)."
    )


def render_footer() -> None:
    with st.expander("How the numbers are measured, and what they cannot tell you", icon=":material/info:"):
        st.markdown(
            f"""
- **Face and eyes:** MediaPipe Face Landmarker finds 478 face points. *Eye Aspect Ratio* (EAR) is the
  eye's height divided by its width: it drops towards 0 when the eye closes. Normal blinks (under 0.4 s)
  are ignored; closing your eyes for longer than the limit means *drowsy*.
- **Looking away:** the head's yaw (left/right) and pitch (up/down) are estimated from six face points.
  {ATTENTION_CAVEAT}
- **Phone:** a YOLOv8 model looks for a phone in the frame about three times per second and the phone must
  be seen several times in a row. It means *a phone is visible*, not that you are using it.
- **Hands and objects:** MediaPipe Hand Landmarker tracks up to two hands (21 points each). The same YOLOv8
  model names everyday objects from its 80 COCO classes. An optional second model (OWL-ViT, running in a
  separate background process) tries to name other objects in your hand, once every second or so. Its
  scores are not probabilities, so a name is only used when it clearly beats the alternatives, a name that
  is not certain is marked "?", and an object it cannot name is shown as *Unknown Object* instead of a
  made-up name. An object counts as *held* only when several fingertips lie inside its box and it is about
  hand-sized; *near* means the boxes touch or almost touch. A hand covering an object will be missed.
- **Gallery:** a picture is saved when a new object appears in your hand, as a crop around the hand and
  the object. Each entry stores the name, time, confidence and whether it was in your hand. Delete them any
  time; they never leave this computer.
- **Screen recording:** done by your browser, held in the tab until you download it.
- **Focus score:** the share of tracked time spent in the FOCUSED state.
- **Accuracy:** glasses, low light, an extreme camera angle or a hand covering the face can fool the
  detectors. Treat the result as a helpful estimate, not a measurement.
"""
        )
    st.caption(f":material/badge: {author_credit()}")


# --------------------------------------------------------------------------- #
# Page assembly
# --------------------------------------------------------------------------- #
def refresh_interval(status: str, running: float) -> float | None:
    """How often a fragment should refresh for a given worker status (``None`` = never)."""
    if status == STATUS_RUNNING:
        return running
    if status == STATUS_STARTING:
        return STARTING_REFRESH_S
    return None


def main() -> None:
    # The tab icon is a local file: a ":material/...:" page icon would be fetched from fonts.gstatic.com (Google).
    st.set_page_config(page_title=APP_TITLE, page_icon=str(ICON), layout="wide")
    st.session_state.setdefault("ui_motion", True)
    apply_branding(motion=bool(st.session_state["ui_motion"]))  # logo + the hacker-terminal look (and its motion)

    try:
        base = get_base_settings()
    except ConfigError as exc:
        st.error(f"Configuration error: {exc}", icon=":material/error:")
        st.caption("Fix the value in `.env` (see `.env.example`) or your environment variables and reload.")
        st.stop()

    worker = get_worker()
    init_controls(base)
    settings = current_settings(base)
    sync_settings_to_worker(worker, settings)
    maybe_auto_start(worker, base, settings)

    status = worker.read().status
    st.session_state["seen_status"] = status
    render_sidebar(worker, base, status)

    with st.container(key="hx_title"):
        st.title(APP_TITLE, icon=":material/center_focus_strong:", anchor=False)
    render_ticker()
    render_hero(settings, status, get_now())

    section_header(0)  # Live AI Vision
    st.fragment(vision_view, run_every=refresh_interval(status, LIVE_REFRESH_S))(settings)

    section_header(1)  # Hand & Object Recognition
    st.fragment(recognition_view, run_every=refresh_interval(status, PANEL_REFRESH_S))(settings)

    section_header(2)  # Focus Monitoring
    st.fragment(focus_view, run_every=refresh_interval(status, PANEL_REFRESH_S))(settings)
    st.fragment(session_panel, run_every=refresh_interval(status, SESSION_REFRESH_S))()

    section_header(3)  # Voice Assistant
    render_voice_controls(worker, settings)
    st.fragment(voice_status_view, run_every=refresh_interval(status, SESSION_REFRESH_S))(settings)

    section_header(4)  # Talk to the Assistant
    render_chat(get_chat_service(), settings)

    section_header(5)  # Screen Recording (outside any auto-refreshing fragment: a rerun must never reset it)
    render_recording(worker)

    section_header(6)  # Detection History
    st.fragment(history_view, run_every=refresh_interval(status, GALLERY_REFRESH_S))(settings)

    section_header(7)  # Captured Images Gallery
    render_gallery_controls(settings)
    st.fragment(gallery_view, run_every=refresh_interval(status, GALLERY_REFRESH_S))(settings)

    section_header(8)  # Settings
    render_settings(base)
    render_footer()


if __name__ == "__main__":
    main()

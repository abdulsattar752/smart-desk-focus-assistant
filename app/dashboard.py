"""Smart Desk Focus Assistant -- Streamlit dashboard.

Run it with::

    streamlit run app/dashboard.py

How the pieces fit together
---------------------------
Streamlit re-executes this script from top to bottom whenever you touch a widget,
so the webcam loop can NOT live in the script.  Instead:

* ``VisionWorker`` (``src/core/worker.py``) runs the camera + detectors on ONE
  background thread and publishes an immutable ``WorkerState`` (the *producer*).
* The two ``@st.fragment(run_every=...)`` functions below only *read* that state
  a few times per second and draw it (the *consumers*).  Fragments refresh just
  their own part of the page, so moving a slider never restarts the camera.
* Settings flow the other way through ``worker.update_settings`` and commands
  such as "recalibrate" through ``worker.request_recalibration``.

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

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.view_models import (  # noqa: E402
    SLIDERS,
    STATE_STYLES,
    announcement_line,
    build_recognition_tiles,
    build_status_tiles,
    controls_from_settings,
    distraction_breakdown,
    format_duration,
    recent_event_lines,
    settings_from_controls,
    time_by_state_rows,
)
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
from src.utils.logger import configure_logging  # noqa: E402

logger = logging.getLogger("dashboard")

APP_TITLE = "Smart Desk Focus Assistant"
LIVE_REFRESH_S = 0.2  # preview / status refresh while running (about 5 updates per second)
STARTING_REFRESH_S = 0.5  # polling while models load and the camera opens
SESSION_REFRESH_S = 1.0  # statistics panel
# Browsers throttle timers in hidden tabs (about one tick per minute after a few minutes), so the
# watchdog must be generous: it only exists to release the camera if the tab was really closed.
HEARTBEAT_TIMEOUT_S = 180.0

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


@st.cache_resource(show_spinner=False)
def get_runtime_flags() -> dict[str, bool]:
    """Per-server-process flags (shared by every browser session and rerun)."""
    return {"auto_started": False}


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
# Sidebar: controls
# --------------------------------------------------------------------------- #
def init_controls(base: Settings) -> None:
    """Give every sidebar widget its starting value (once per browser session)."""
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


def render_sidebar(worker: VisionWorker, base: Settings, settings: Settings, status: str) -> None:
    """Start/stop, voice and phone toggles, camera choice and threshold sliders."""
    active = worker.is_active
    with st.sidebar:
        st.markdown("### :material/tune: Controls")

        if not active:
            if st.button(
                "Start monitoring", key="start_btn", type="primary", icon=":material/play_arrow:", width="stretch"
            ):
                worker.start(settings)
                st.session_state["applied_settings"] = settings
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

        st.toggle("Voice alerts", key="voice_enabled", help="Speak short reminders (offline text-to-speech).")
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
            help="Names everyday objects (phone, bottle, book, cup, ...) with YOLOv8. Only the 80 COCO classes "
            "can be named; anything else is not recognised.",
        )
        st.toggle(
            "Voice assistant",
            key="assistant_voice_enabled",
            help="Speaks what it recognises, e.g. \u201cYou are holding a book.\u201d Separate from the focus "
            "reminders above.",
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

        with st.expander("Detection thresholds", icon=":material/tune:"):
            for spec in SLIDERS:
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
                "Reset to defaults",
                key="reset_btn",
                icon=":material/restart_alt:",
                on_click=reset_controls,
                args=(base,),
                width="stretch",
            )

        st.caption(
            ":material/lock: Video stays on this computer. Nothing is recorded or uploaded; only numeric "
            "session summaries are written to `logs/sessions.jsonl`."
        )
        if base.camera.auto_start:
            st.caption(
                ":material/videocam: The camera switches on automatically when the page first opens. "
                "Set `CAMERA_AUTO_START=false` in `.env` to start it only with the button."
            )


# --------------------------------------------------------------------------- #
# Main area: live view
# --------------------------------------------------------------------------- #
def rerun_if_status_changed(status: str) -> None:
    """Refresh the whole page (sidebar buttons, refresh rates) when the worker changes status.

    The status can change without a click -- models finished loading, the camera failed,
    the watchdog stopped the worker -- so the live fragment watches for it.
    """
    previous = st.session_state.get("seen_status")
    st.session_state["seen_status"] = status
    if previous is not None and previous != status:
        st.rerun()


def render_idle() -> None:
    with st.container(border=True):
        st.markdown("### :material/videocam_off: Camera is off")
        st.write(
            "Press **Start monitoring** in the sidebar. The first start loads the models and opens the "
            "webcam, which can take 10-15 seconds."
        )
        st.caption(ATTENTION_CAVEAT)
        st.caption("**Live Hand & Object Recognition** appears here as soon as the camera is on.")


def render_starting() -> None:
    with st.container(border=True):
        st.markdown("### :material/hourglass_top: Starting...")
        st.write("Loading the face and phone models and opening the camera. This takes about 10-15 seconds.")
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


def frame_to_jpeg(frame_bgr: np.ndarray, quality: int = 75) -> bytes:
    """Encode a BGR frame as JPEG in memory.

    Doing it with OpenCV is several times faster than letting Streamlit convert the
    array through Pillow on every refresh.  The bytes live only in memory and are
    replaced on the next refresh; nothing is written to disk.
    """
    ok, encoded = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Could not encode the preview frame")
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


def render_running(settings: Settings, state: WorkerState) -> None:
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
        st.image(
            frame_to_jpeg(result.frame),
            width="stretch",
            alt=f"Live webcam preview with detection overlay. Current state: {snapshot.state.value.lower()}.",
        )
    with details:
        with st.container(border=True):
            st.markdown(f"## :{style.color}[{style.icon} {snapshot.state.value}]")
            st.caption(f"{style.headline} In this state for {format_duration(snapshot.state_duration_s)}.")

        tiles = build_status_tiles(snapshot, settings.phone.enabled)
        grid = st.grid(2, min_column_width=120, gap="small", border=True)
        for tile in tiles:
            with grid.cell():
                st.caption(tile.label)
                st.markdown(f"**:{tile.color}[{tile.icon} {tile.value}]**")
                st.caption(tile.detail)

        eyes, attention = snapshot.eyes, snapshot.attention
        ear = "n/a" if eyes.ear is None else f"{eyes.ear:.2f}"
        yaw = "n/a" if attention.yaw is None else f"{attention.yaw:+.0f}\u00b0"
        pitch = "n/a" if attention.pitch is None else f"{attention.pitch:+.0f}\u00b0"
        st.caption(
            f"Signals: EAR {ear} \u00b7 yaw {yaw} \u00b7 pitch {pitch} \u00b7 blinks {eyes.blink_count}"
            f" \u00b7 {result.fps:.0f} fps \u00b7 {snapshot.processing_ms:.0f} ms/frame"
        )
        st.caption(voice_caption(settings, state))

    render_recognition(settings, state)


def render_recognition(settings: Settings, state: WorkerState) -> None:
    """The "Live Hand & Object Recognition" section: hands, object, hand/object link and the voice assistant."""
    result = state.result
    assert result is not None
    st.subheader("Live Hand & Object Recognition", anchor=False)

    grid = st.grid(3, min_column_width=170, gap="small", border=True)
    for tile in build_recognition_tiles(result.snapshot, settings, result.voice_available):
        with grid.cell():
            st.caption(tile.label)
            st.markdown(f"**:{tile.color}[{tile.icon} {tile.value}]**")
            st.caption(tile.detail)

    st.caption(announcement_line(result.last_announcement, settings, result.voice_available, time.monotonic()))
    st.caption(
        "Only everyday objects from YOLOv8's 80 COCO classes can be named; anything else is not recognised "
        "and a low-confidence object in your hand is shown as *Unknown Object*. \u201cHolding\u201d is estimated "
        "from where your fingertips are in the image, not measured."
    )


def live_view(settings: Settings) -> None:
    """Fragment body: banner, webcam preview and status tiles (refreshed several times per second)."""
    state = get_worker().read()  # reading is also the "UI is still here" heartbeat
    rerun_if_status_changed(state.status)

    if state.status == STATUS_ERROR:
        render_error(state)
    elif state.status == STATUS_STARTING or (state.status == STATUS_RUNNING and state.result is None):
        render_starting()
    elif state.status == STATUS_RUNNING:
        render_running(settings, state)
    else:
        render_idle()


# --------------------------------------------------------------------------- #
# Main area: session statistics
# --------------------------------------------------------------------------- #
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
# Page assembly
# --------------------------------------------------------------------------- #
def refresh_interval(status: str, running: float) -> float | None:
    """How often a fragment should refresh for a given worker status (``None`` = never)."""
    if status == STATUS_RUNNING:
        return running
    if status == STATUS_STARTING:
        return STARTING_REFRESH_S
    return None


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
  model names everyday objects from its 80 COCO classes. An object counts as *held* only when several
  fingertips lie inside its box and it is about hand-sized; *near* means the boxes touch or almost touch.
  A hand covering an object, or an object YOLO was not trained on, will be missed.
- **Focus score:** the share of tracked time spent in the FOCUSED state.
- **Accuracy:** glasses, low light, an extreme camera angle or a hand covering the face can fool the
  detectors. Treat the result as a helpful estimate, not a measurement.
"""
        )


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon=":material/center_focus_strong:", layout="wide")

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
    render_sidebar(worker, base, settings, status)

    st.title(APP_TITLE, icon=":material/center_focus_strong:", anchor=False)
    st.caption("Real-time focus monitoring with your webcam. Everything runs locally: no cloud, no recording.")

    st.fragment(live_view, run_every=refresh_interval(status, LIVE_REFRESH_S))(settings)
    st.fragment(session_panel, run_every=refresh_interval(status, SESSION_REFRESH_S))()
    render_footer()


if __name__ == "__main__":
    main()

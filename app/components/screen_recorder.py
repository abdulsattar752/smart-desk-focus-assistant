"""Browser screen recorder for the dashboard (a Streamlit Custom Component v2).

Why a browser component?  The OpenCV window / the worker thread only ever sees the *camera frame*.
To record the **whole dashboard** (webcam preview, boxes, status, charts, detection events) the
browser's own Screen Capture API is needed.  The component asks the browser for a screen, window or tab
(the browser shows its permission picker and a "sharing" indicator), records it with ``MediaRecorder``
and offers the file for download.  The recording stays in the browser tab's memory; the app never
receives or stores it.

Audio honesty: the voice announcements come out of the computer's speakers (``pyttsx3``), not out of the
browser, so they are only in the recording when the user picks "Entire screen" and ticks "Also share system
audio".  The component reports whether an audio track was captured and says so when it was not.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import streamlit as st

_DIR = Path(__file__).parent


def _read(name: str) -> str:
    return (_DIR / name).read_text(encoding="utf-8")


# Declared once at import time (re-declaring a component name inside a function causes confusing behaviour).
_RECORDER = st.components.v2.component(
    "sdfa_screen_recorder",
    html=_read("screen_recorder.html"),
    css=_read("screen_recorder.css"),
    js=_read("screen_recorder.js"),
)


def screen_recorder(
    *,
    key: str = "screen_recorder",
    fps: int = 30,
    max_minutes: int = 10,
    bitrate_mbps: float = 2.5,
    file_prefix: str = "smart-desk-focus",
    on_change: Callable[[], None] | None = None,
) -> Any:
    """Show the recorder and return its result (``.status`` and ``.recording``).

    Args:
        key: Streamlit widget key.  Keep it stable so a rerun never resets a recording in progress.
        fps: Preferred capture frame rate.
        max_minutes: The recording stops by itself after this long (it is held in the browser's memory).
        bitrate_mbps: Video bitrate; about 19 MB per minute at 2.5 Mbit/s.
        file_prefix: Start of the downloaded file's name.
        on_change: Optional callback when the recording status changes.
    """
    noop = on_change or (lambda: None)
    return _RECORDER(
        key=key,
        data={"fps": fps, "max_minutes": max_minutes, "bitrate_mbps": bitrate_mbps, "file_prefix": file_prefix},
        on_status_change=noop,
        on_recording_change=noop,
    )

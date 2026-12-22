"""Tell the user plainly when the running server holds old code, instead of crashing with a traceback.

Streamlit reloads a changed page file but keeps modules it did not see change (and objects cached with
``st.cache_resource``) in memory.  After the project is updated while the server runs, the page can then fail
with errors such as ``ImportError: cannot import name 'PictureConfig'`` or ``AttributeError: 'AssistantConfig'
object has no attribute 'welcome_enabled'``.  The only reliable cure is to restart the server, so this module
notices that the project's Python files changed after the server started and says exactly that.

It only compares file modification times (a count and the newest one): it reads no file contents.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WATCHED_FOLDERS = ("app", "src")

RESTART_MESSAGE = (
    "This page is still running old code. The project files changed after this server started, so parts of the "
    "page can fail with errors such as ImportError or AttributeError. Stop the server (press Ctrl+C in its "
    "terminal window) and start it again."
)
RESTART_COMMAND = 'cd "<your project folder>"\n.\\.venv\\Scripts\\Activate.ps1\nstreamlit run app/dashboard.py'


def code_fingerprint(root: Path = PROJECT_ROOT) -> tuple[int, int]:
    """``(number of .py files, newest modification time in ns)`` under the watched folders."""
    files = [path for folder in WATCHED_FOLDERS for path in (root / folder).rglob("*.py")]
    newest = max((path.stat().st_mtime_ns for path in files), default=0)
    return len(files), newest


@st.cache_resource(show_spinner=False)
def _fingerprint_at_server_start() -> tuple[int, int]:
    """Taken the first time a page runs, i.e. when this server process first loaded the code."""
    return code_fingerprint()


def code_changed_since_start() -> bool:
    """True when a project ``.py`` file was added, removed or edited after this server first ran the page."""
    return code_fingerprint() != _fingerprint_at_server_start()


def stop_if_stale() -> None:
    """Show the restart message and end this run when the code changed (call before importing project modules)."""
    if code_changed_since_start():
        st.error(RESTART_MESSAGE, icon=":material/restart_alt:")
        st.code(RESTART_COMMAND, language="powershell")
        st.stop()

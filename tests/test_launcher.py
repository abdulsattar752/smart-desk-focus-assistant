"""The double-click start file (``run_dashboard.bat``) points at things that exist and is safe for cmd.exe."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BAT = ROOT / "run_dashboard.bat"


def test_the_start_file_exists_and_is_plain_ascii_with_windows_line_endings() -> None:
    raw = BAT.read_bytes()
    raw.decode("ascii")  # cmd.exe reads it in the console code page, so anything else could be garbled
    assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b""), "a .bat file needs CRLF line endings"


def test_it_starts_the_dashboard_with_the_projects_own_python() -> None:
    text = BAT.read_text(encoding="ascii")
    assert 'cd /d "%~dp0"' in text, "it must work from wherever it is double-clicked"
    assert r'".venv\Scripts\python.exe" -m streamlit run app/dashboard.py' in text
    assert (ROOT / "app" / "dashboard.py").is_file()


def test_it_says_what_to_do_when_the_environment_is_missing_and_keeps_errors_visible() -> None:
    text = BAT.read_text(encoding="ascii")
    assert r'if not exist ".venv\Scripts\python.exe"' in text and "-m venv .venv" in text
    assert text.count("pause") >= 2, "the window must not vanish before the message can be read"


def test_it_does_not_open_the_dashboard_to_other_computers() -> None:
    text = BAT.read_text(encoding="ascii").lower()
    assert "--server.address" not in text and "0.0.0.0" not in text  # the localhost-only setting lives in .streamlit/config.toml

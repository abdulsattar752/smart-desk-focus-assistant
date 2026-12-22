"""The terminal banner (``src/utils/banner.py``): ASCII only, silent when piped, colour only where it works."""

from __future__ import annotations

import io
import re
from types import SimpleNamespace

import pytest

import main
from app.view_models import AUTHOR_NAME, AUTHOR_ROLE
from src.utils import banner as banner_module
from src.utils.camera import CameraError
from src.utils.banner import CREDIT, LOGO, TAGLINE, banner, print_banner, wants_color
from src.utils.config import PROJECT_ROOT, Settings

ANSI = re.compile(r"\x1b\[[0-9;]*m")


class Terminal(io.StringIO):
    """A text stream that says it is an interactive terminal."""

    def isatty(self) -> bool:
        return True


class TestBannerText:
    def test_it_is_plain_ascii_that_fits_an_80_column_window(self) -> None:
        text = banner(color=False)
        assert text.isascii()  # no Windows code page can choke on it
        assert max(len(line) for line in text.splitlines()) <= 80
        assert len(LOGO.strip("\n").splitlines()) == 5

    def test_the_credit_is_the_same_person_and_role_as_the_dashboard(self) -> None:
        assert AUTHOR_NAME in CREDIT
        assert AUTHOR_ROLE.replace("\u2192", "->") in CREDIT  # the arrow is spelled with ASCII here

    def test_the_tagline_makes_only_claims_the_app_makes(self) -> None:
        assert "no cloud" in TAGLINE and "no uploads" in TAGLINE and "runs on this computer" in TAGLINE

    def test_colour_only_adds_escape_codes_around_the_same_text(self) -> None:
        plain, coloured = banner(color=False), banner(color=True)
        assert "\x1b" not in plain and "\x1b" in coloured
        assert ANSI.sub("", coloured) == plain

    def test_the_readme_opens_with_the_same_logo(self) -> None:
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
        assert LOGO.strip("\n") in readme[:2500]


class TestPrintBanner:
    def test_nothing_is_printed_when_the_output_is_piped_or_redirected(self) -> None:
        stream = io.StringIO()  # isatty() is False: a log file, a pipe, a test capture
        assert print_banner(stream, {}) is False
        assert stream.getvalue() == ""

    def test_a_stream_without_isatty_is_treated_as_not_a_terminal(self) -> None:
        class Bare:
            def write(self, text: str) -> None:
                raise AssertionError("must not write")

        assert print_banner(Bare(), {}) is False  # type: ignore[arg-type]

    def test_an_interactive_terminal_gets_the_banner(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(banner_module, "wants_color", lambda environ: False)
        stream = Terminal()
        assert print_banner(stream, {}) is True
        assert LOGO.strip("\n") in stream.getvalue() and CREDIT in stream.getvalue()
        assert "\x1b" not in stream.getvalue()

    def test_no_color_is_respected(self) -> None:
        stream = Terminal()
        print_banner(stream, {"NO_COLOR": "1"})
        assert "\x1b" not in stream.getvalue() and TAGLINE in stream.getvalue()

    def test_colour_is_used_when_the_terminal_can_show_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(banner_module, "wants_color", lambda environ: True)
        stream = Terminal()
        print_banner(stream, {})
        assert "\x1b[92m" in stream.getvalue()


class TestWantsColor:
    def test_no_color_and_a_dumb_terminal_turn_colour_off(self) -> None:
        assert wants_color({"NO_COLOR": ""}) is False
        assert wants_color({"TERM": "dumb"}) is False

    def test_on_windows_colour_depends_on_the_console_accepting_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(banner_module.os, "name", "nt")
        assert wants_color({}, windows_ansi=True) is True
        assert wants_color({}, windows_ansi=False) is False

    def test_elsewhere_colour_is_on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(banner_module.os, "name", "posix")
        assert wants_color({"TERM": "xterm-256color"}) is True


class TestMainShowsIt:
    def test_the_self_check_prints_the_banner_first(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[str] = []
        monkeypatch.setattr(main, "print_banner", lambda *a, **k: calls.append("banner"))
        monkeypatch.setattr(main, "print", lambda *a, **k: calls.append("print"), raising=False)
        monkeypatch.setattr("src.utils.diagnostics.run_diagnostics", lambda *a, **k: [])
        monkeypatch.setattr("src.utils.diagnostics.exit_code", lambda results: 0)
        assert main.run_check(Settings(), speak=False) == 0
        assert calls[0] == "banner"

    def test_the_live_window_prints_the_banner_before_loading_models(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[str] = []

        class FakePipeline:
            def __init__(self, settings: Settings) -> None:
                calls.append("pipeline")

            def start(self) -> list[str]:
                calls.append("start")
                raise CameraError("no camera in this test")

            def stop(self) -> SimpleNamespace:
                return SimpleNamespace(duration_s=0)

        monkeypatch.setattr(main, "MonitoringPipeline", FakePipeline)
        monkeypatch.setattr(main, "print_banner", lambda *a, **k: calls.append("banner"))
        monkeypatch.setattr(main, "print", lambda *a, **k: None, raising=False)
        assert main.run_live(Settings()) == 2  # the camera error path; the banner came first
        assert calls == ["pipeline", "banner", "start"]

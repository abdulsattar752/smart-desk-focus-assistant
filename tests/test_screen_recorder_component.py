"""The browser screen recorder: its JavaScript logic, and guards on what its source may contain.

The JavaScript tests live in ``tests/js`` and run with Node (skipped when Node is not installed).
They use a *scripted* fake browser; the real browser is exercised by the manual checks in the README.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
COMPONENT = ROOT / "app" / "components"
JS = (COMPONENT / "screen_recorder.js").read_text(encoding="utf-8")
HTML = (COMPONENT / "screen_recorder.html").read_text(encoding="utf-8")
CSS = (COMPONENT / "screen_recorder.css").read_text(encoding="utf-8")


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_the_javascript_unit_tests_pass() -> None:
    result = subprocess.run(
        ["node", "--test", str(ROOT / "tests" / "js" / "screen_recorder.test.mjs")],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-1000:]
    assert re.search(r"# pass (\d+)", result.stdout) or "pass" in result.stdout


class TestPrivacyGuards:
    """The recording must never leave the browser tab unless the user downloads it."""

    @pytest.mark.parametrize("pattern", [r"\bfetch\s*\(", r"XMLHttpRequest", r"\bWebSocket\b", r"sendBeacon", r"\bEventSource\b", r"\bimport\s*\("])
    def test_the_component_makes_no_network_calls(self, pattern: str) -> None:
        assert not re.search(pattern, JS), f"screen_recorder.js must not use {pattern}"

    def test_the_only_way_out_is_a_download_link_the_user_clicks(self) -> None:
        assert "createObjectURL" in JS and 'download = buildFileName' in JS
        assert "anchor" not in HTML and 'id="sdfa-download"' in HTML

    def test_it_asks_the_browser_for_permission_through_the_standard_api(self) -> None:
        assert "getDisplayMedia" in JS and "MediaRecorder" in JS


class TestComponentV2Rules:
    @pytest.mark.parametrize(
        "banned",
        ["Streamlit.setComponentValue", "window.Streamlit", "setFrameHeight", "setComponentReady", "postMessage", "streamlit-component-lib"],
    )
    def test_no_legacy_v1_patterns(self, banned: str) -> None:
        assert banned not in JS

    def test_the_python_wrapper_uses_the_v2_api_only(self) -> None:
        source = (COMPONENT / "screen_recorder.py").read_text(encoding="utf-8")
        assert "st.components.v2.component(" in source
        assert "declare_component" not in source and "components.v1" not in source

    def test_the_default_export_is_the_component_function(self) -> None:
        assert re.search(r"export default function\s*\(component\)", JS)


class TestInterface:
    @pytest.mark.parametrize("element_id", ["sdfa-start", "sdfa-stop", "sdfa-download", "sdfa-shot", "sdfa-discard", "sdfa-timer", "sdfa-status", "sdfa-chip"])
    def test_every_required_control_exists_and_is_wired(self, element_id: str) -> None:
        assert f'id="{element_id}"' in HTML
        assert f"#{element_id}" in JS, f"{element_id} is in the HTML but never looked up by the script"

    def test_button_labels_match_the_requirements(self) -> None:
        text = re.sub(r"<[^>]+>|&#\d+;", "", HTML)
        for label in ("Start recording", "Stop recording", "Download recording", "Screenshot"):
            assert label in text

    def test_the_recording_indicator_is_announced_to_screen_readers(self) -> None:
        assert 'role="status"' in HTML and 'aria-live="polite"' in HTML

    def test_motion_respects_the_users_reduced_motion_setting(self) -> None:
        assert "prefers-reduced-motion" in CSS

    def test_the_python_wrapper_is_importable_and_builds_the_component(self) -> None:
        from app.components import screen_recorder as module

        assert callable(module.screen_recorder)

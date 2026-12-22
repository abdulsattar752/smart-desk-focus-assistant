"""The "this server holds old code" guard (``app/stale_guard.py``)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import stale_guard

ROOT = Path(__file__).resolve().parents[1]


def make_project(tmp_path: Path) -> Path:
    for folder in ("app", "src/utils"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "app" / "dashboard.py").write_text("x = 1\n")
    (tmp_path / "src" / "utils" / "config.py").write_text("y = 2\n")
    return tmp_path


class TestFingerprint:
    def test_counts_python_files_in_the_watched_folders_only(self, tmp_path: Path) -> None:
        root = make_project(tmp_path)
        (root / "README.md").write_text("not python")
        (root / "tests").mkdir()
        (root / "tests" / "test_x.py").write_text("ignored = True")
        assert stale_guard.code_fingerprint(root)[0] == 2

    def test_an_edit_changes_it(self, tmp_path: Path) -> None:
        root = make_project(tmp_path)
        before = stale_guard.code_fingerprint(root)
        target = root / "src" / "utils" / "config.py"
        stat = target.stat()
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
        assert stale_guard.code_fingerprint(root) != before

    def test_a_new_or_removed_file_changes_it(self, tmp_path: Path) -> None:
        root = make_project(tmp_path)
        before = stale_guard.code_fingerprint(root)
        added = root / "src" / "utils" / "picture.py"
        added.write_text("z = 3\n")
        with_new = stale_guard.code_fingerprint(root)
        assert with_new != before
        added.unlink()
        assert stale_guard.code_fingerprint(root)[0] == before[0]

    def test_an_unchanged_project_gives_the_same_value(self, tmp_path: Path) -> None:
        root = make_project(tmp_path)
        assert stale_guard.code_fingerprint(root) == stale_guard.code_fingerprint(root)

    def test_a_missing_folder_is_not_an_error(self, tmp_path: Path) -> None:
        assert stale_guard.code_fingerprint(tmp_path) == (0, 0)

    def test_the_real_project_has_files_to_watch(self) -> None:
        assert stale_guard.code_fingerprint()[0] > 20


SCRIPT = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
import streamlit as st
from app import stale_guard

stale_guard.stop_if_stale()
st.write("page ran")
"""


class TestStopIfStale:
    def test_a_current_server_runs_the_page(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.stale_guard.code_changed_since_start", lambda: False)
        at = AppTest.from_string(SCRIPT, default_timeout=30).run()
        assert not at.exception
        assert any(m.value == "page ran" for m in at.markdown) and not at.error

    def test_a_stale_server_says_so_and_stops(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.stale_guard.code_changed_since_start", lambda: True)
        at = AppTest.from_string(SCRIPT, default_timeout=30).run()
        assert not at.exception
        assert not any(m.value == "page ran" for m in at.markdown), "nothing after the message may run"
        assert len(at.error) == 1 and "still running old code" in at.error[0].value
        assert "Ctrl+C" in at.error[0].value
        assert "streamlit run app/dashboard.py" in at.code[0].value

    def test_the_real_check_notices_a_change_after_the_first_run(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        root = make_project(tmp_path)
        real = stale_guard.code_fingerprint
        at_start = real(root)  # what the server saw when it first ran the page
        monkeypatch.setattr(stale_guard, "_fingerprint_at_server_start", lambda: at_start)
        monkeypatch.setattr(stale_guard, "code_fingerprint", lambda: real(root))
        assert stale_guard.code_changed_since_start() is False
        (root / "src" / "utils" / "picture.py").write_text("new = True\n")  # the project is updated while it runs
        assert stale_guard.code_changed_since_start() is True

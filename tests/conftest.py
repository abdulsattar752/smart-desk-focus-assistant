"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _keep_snapshots_out_of_the_real_activity_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that run a pipeline must never write detection snapshots into the user's real ``activity/`` folder.

    Relative folders (the default ``activity``) are redirected to a temporary directory; absolute
    folders (which tests choose on purpose) are left alone.
    """

    def sandboxed(path: str | Path) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else tmp_path / "_activity_sandbox" / candidate

    monkeypatch.setattr("src.core.activity.resolve_path", sandboxed)

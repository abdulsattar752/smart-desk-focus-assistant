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


class _NoModelOpenVocab:
    """Stands in for the real model-process client, so no test can start a process or download a model."""

    labels: tuple[str, ...] = ()
    negatives: frozenset[str] = frozenset()

    def __init__(self, *args, **kwargs) -> None:
        pass

    @property
    def info(self):
        from src.detection.openvocab_client import OpenVocabInfo

        return OpenVocabInfo()

    def start(self) -> None:
        pass

    def submit(self, *args, **kwargs) -> bool:
        return False

    def poll(self):
        return None

    def apply_config(self, config) -> None:
        pass

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def _never_start_the_real_open_vocabulary_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """``OpenVocabConfig.enabled`` is on by default; tests must never spawn the model process or download weights.

    Tests of the recognition engine pass their own fake client (``RecognitionEngine(openvocab=...)``);
    ``tests/test_openvocab_process.py`` builds ``OpenVocabClient`` itself with an injected ``spawn``.
    """
    monkeypatch.setattr("src.core.recognition.OpenVocabClient", _NoModelOpenVocab)

"""WebM -> MP4 conversion: all behaviour except FFmpeg itself, which is replaced by a scripted runner."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from src.utils import media

WEBM = media.WEBM_MAGIC + b"\x00" * 64
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32


class FakeFfmpeg:
    """Stands in for ``subprocess.run``: records the command, writes (or not) the output file."""

    def __init__(self, returncode: int = 0, stderr: bytes = b"", output: bytes | None = b"MP4DATA", raises: Exception | None = None):
        self.returncode, self.stderr, self.output, self.raises = returncode, stderr, output, raises
        self.commands: list[list[str]] = []
        self.kwargs: dict = {}
        self.input_seen: bytes | None = None

    def __call__(self, command, **kwargs):
        self.commands.append(list(command))
        self.kwargs = kwargs
        if self.raises:
            raise self.raises
        source, target = Path(command[command.index("-i") + 1]), Path(command[-1])
        self.input_seen = source.read_bytes()
        if self.output is not None:
            target.write_bytes(self.output)
        return subprocess.CompletedProcess(command, self.returncode, b"", self.stderr)


class TestContainerDetection:
    def test_webm_and_mp4_are_recognised_by_their_first_bytes(self) -> None:
        assert media.container_of(WEBM) == "webm"
        assert media.container_of(MP4) == "mp4"
        assert media.container_of(b"hello world") == "unknown"
        assert media.container_of(b"") == "unknown"


class TestConvert:
    def test_a_webm_is_converted_to_mp4(self) -> None:
        runner = FakeFfmpeg()
        result = media.convert_to_mp4(WEBM, ffmpeg="ffmpeg", runner=runner)
        assert result.ok and result.data == b"MP4DATA"
        assert runner.input_seen == WEBM

    def test_the_command_is_an_argument_list_without_a_shell_and_never_waits_for_input(self) -> None:
        runner = FakeFfmpeg()
        media.convert_to_mp4(WEBM, ffmpeg="ffmpeg", runner=runner)
        command = runner.commands[0]
        assert isinstance(command, list) and command[0] == "ffmpeg"
        assert "-nostdin" in command and "libx264" in command and "aac" in command and "+faststart" in command
        assert "shell" not in runner.kwargs and runner.kwargs["timeout"] == media.CONVERT_TIMEOUT_S

    def test_the_temporary_files_are_removed_afterwards(self) -> None:
        runner = FakeFfmpeg()
        media.convert_to_mp4(WEBM, ffmpeg="ffmpeg", runner=runner)
        assert not Path(runner.commands[0][runner.commands[0].index("-i") + 1]).exists()

    def test_without_ffmpeg_it_says_so_and_does_not_run_anything(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(media.shutil, "which", lambda name: None)
        runner = FakeFfmpeg()
        result = media.convert_to_mp4(WEBM, runner=runner)
        assert not result.ok and "FFmpeg is not installed" in result.message
        assert runner.commands == []

    @pytest.mark.parametrize(
        "data, expected",
        [(b"", "empty"), (MP4, "already an MP4"), (b"not a video", "does not look like a WebM")],
    )
    def test_unsuitable_files_are_refused_before_ffmpeg_sees_them(self, data: bytes, expected: str) -> None:
        runner = FakeFfmpeg()
        result = media.convert_to_mp4(data, ffmpeg="ffmpeg", runner=runner)
        assert not result.ok and expected in result.message
        assert runner.commands == []

    def test_an_oversized_file_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(media, "MAX_INPUT_BYTES", 10)
        assert "larger than 1 GB" in media.convert_to_mp4(WEBM, ffmpeg="ffmpeg", runner=FakeFfmpeg()).message

    def test_ffmpeg_failing_reports_its_last_error_line(self) -> None:
        runner = FakeFfmpeg(returncode=1, stderr=b"header\nInvalid data found when processing input\n")
        result = media.convert_to_mp4(WEBM, ffmpeg="ffmpeg", runner=runner)
        assert not result.ok and result.data is None
        assert "Invalid data found when processing input" in result.message

    def test_ffmpeg_producing_no_file_is_an_error_not_an_empty_download(self) -> None:
        result = media.convert_to_mp4(WEBM, ffmpeg="ffmpeg", runner=FakeFfmpeg(output=None))
        assert not result.ok and "no video" in result.message
        assert not media.convert_to_mp4(WEBM, ffmpeg="ffmpeg", runner=FakeFfmpeg(output=b"")).ok

    def test_a_timeout_is_reported(self) -> None:
        runner = FakeFfmpeg(raises=subprocess.TimeoutExpired("ffmpeg", 1))
        result = media.convert_to_mp4(WEBM, ffmpeg="ffmpeg", runner=runner, timeout=1)
        assert not result.ok and "longer than" in result.message

    def test_an_unstartable_ffmpeg_is_reported(self) -> None:
        result = media.convert_to_mp4(WEBM, ffmpeg="ffmpeg", runner=FakeFfmpeg(raises=PermissionError("denied")))
        assert not result.ok and "could not be started" in result.message


def test_find_ffmpeg_uses_the_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(media.shutil, "which", lambda name: "C:/tools/ffmpeg.exe" if name == "ffmpeg" else None)
    assert media.find_ffmpeg() == "C:/tools/ffmpeg.exe"
    monkeypatch.setattr(media.shutil, "which", lambda name: None)
    assert media.find_ffmpeg() is None

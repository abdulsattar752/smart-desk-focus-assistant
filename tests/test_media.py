"""Making a recording shareable: the converter's behaviour with a scripted FFmpeg, and with the real one.

The scripted runner checks everything around FFmpeg (refusals, messages, temporary files, the exact command).
The ``TestWithRealFfmpeg`` tests run the real FFmpeg on small inputs shaped like what browsers record (odd sizes,
fragmented full-range MP4, WebM with and without sound) and check the *output file*: the plain shape that
WhatsApp, Google Drive and social apps accept.  They are skipped when no FFmpeg is available.
"""

from __future__ import annotations

import re
import struct
import subprocess
import sys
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


def argument_after(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]


class TestContainerDetection:
    def test_webm_and_mp4_are_recognised_by_their_first_bytes(self) -> None:
        assert media.container_of(WEBM) == "webm"
        assert media.container_of(MP4) == "mp4"
        assert media.container_of(b"hello world") == "unknown"
        assert media.container_of(b"") == "unknown"

    def test_quicktime_files_that_start_with_their_index_are_accepted_too(self) -> None:
        for first in (b"moov", b"mdat", b"wide"):
            assert media.container_of(b"\x00\x00\x00\x08" + first + b"\x00" * 16) == "mp4"


class TestConvert:
    def test_a_webm_is_converted_to_mp4(self) -> None:
        runner = FakeFfmpeg()
        result = media.convert_to_mp4(WEBM, ffmpeg="ffmpeg", runner=runner)
        assert result.ok and result.data == b"MP4DATA"
        assert runner.input_seen == WEBM

    def test_the_browsers_own_mp4_is_converted_too_because_it_is_fragmented(self) -> None:
        runner = FakeFfmpeg()
        result = media.convert_to_mp4(MP4, ffmpeg="ffmpeg", runner=runner)
        assert result.ok and runner.input_seen == MP4

    def test_the_message_reports_the_sizes(self) -> None:
        result = media.convert_to_mp4(WEBM + b"\x00" * 2_000_000, ffmpeg="ffmpeg", runner=FakeFfmpeg(output=b"x" * 500_000))
        assert "2.0 MB" in result.message and "500 kB" in result.message

    def test_the_command_is_an_argument_list_without_a_shell_and_never_waits_for_input(self) -> None:
        runner = FakeFfmpeg()
        media.convert_to_mp4(WEBM, ffmpeg="ffmpeg", runner=runner)
        command = runner.commands[0]
        assert isinstance(command, list) and command[0] == "ffmpeg"
        assert "-nostdin" in command and "libx264" in command and "aac" in command and "+faststart" in command
        assert "shell" not in runner.kwargs and runner.kwargs["timeout"] == media.CONVERT_TIMEOUT_S

    def test_the_output_is_the_plain_shape_upload_forms_accept(self) -> None:
        runner = FakeFfmpeg()
        media.convert_to_mp4(WEBM, ffmpeg="ffmpeg", runner=runner)
        command = runner.commands[0]
        video_filter = argument_after(command, "-vf")
        assert f"fps={media.OUTPUT_FPS}" in video_filter, "a constant frame rate (browsers record a variable one)"
        assert "out_range=tv" in video_filter and "format=yuv420p" in video_filter, "limited-range yuv420p, not the browser's yuvj420p"
        assert "setsar=1" in video_filter and "/2)*2" in video_filter, "square pixels and an even width"
        assert "out_color_matrix=bt709" in video_filter
        assert argument_after(command, "-profile:v") == "high"
        assert argument_after(command, "-movflags") == "+faststart" and argument_after(command, "-f") == "mp4"
        assert argument_after(command, "-map_metadata") == "-1"
        assert "0:a:0?" in command, "the sound is used when there is some, and its absence is not an error"
        assert argument_after(command, "-ar") == "48000" and argument_after(command, "-ac") == "2"

    def test_the_two_sizes_differ_in_width_quality_and_bit_rate(self) -> None:
        commands = {}
        for key in media.PRESETS:
            runner = FakeFfmpeg()
            media.convert_to_mp4(WEBM, ffmpeg="ffmpeg", runner=runner, preset=key)
            commands[key] = runner.commands[0]
        standard, small = commands["standard"], commands["small"]
        assert "min(1920,iw)" in argument_after(standard, "-vf") and "min(1280,iw)" in argument_after(small, "-vf")
        assert int(argument_after(small, "-crf")) > int(argument_after(standard, "-crf"))
        assert "-maxrate" not in standard and argument_after(small, "-maxrate") == "1500k"
        assert argument_after(standard, "-b:a") == "128k" and argument_after(small, "-b:a") == "96k"

    def test_the_default_is_the_standard_size_and_an_unknown_size_is_refused(self) -> None:
        runner = FakeFfmpeg()
        media.convert_to_mp4(WEBM, ffmpeg="ffmpeg", runner=runner)
        assert argument_after(runner.commands[0], "-crf") == str(media.PRESETS[media.DEFAULT_PRESET].crf)
        refused = media.convert_to_mp4(WEBM, ffmpeg="ffmpeg", runner=runner, preset="huge")
        assert not refused.ok and "Unknown size" in refused.message and len(runner.commands) == 1

    def test_the_temporary_files_are_removed_afterwards(self) -> None:
        runner = FakeFfmpeg()
        media.convert_to_mp4(WEBM, ffmpeg="ffmpeg", runner=runner)
        assert not Path(runner.commands[0][runner.commands[0].index("-i") + 1]).exists()

    def test_without_ffmpeg_it_says_so_and_how_to_get_it_and_does_not_run_anything(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(media, "find_ffmpeg", lambda: None)
        runner = FakeFfmpeg()
        result = media.convert_to_mp4(WEBM, runner=runner)
        assert not result.ok and "FFmpeg is not installed" in result.message and "requirements.txt" in result.message
        assert runner.commands == []

    @pytest.mark.parametrize(
        "data, expected",
        [(b"", "empty"), (b"not a video", "does not look like a video")],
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


class TestFindingFfmpeg:
    def test_one_on_the_path_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(media.shutil, "which", lambda name: "C:/tools/ffmpeg.exe" if name == "ffmpeg" else None)
        monkeypatch.setattr(media, "bundled_ffmpeg", lambda: "C:/project/bundled.exe")
        assert media.find_ffmpeg() == "C:/tools/ffmpeg.exe"

    def test_otherwise_the_bundled_one_is_used(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(media.shutil, "which", lambda name: None)
        monkeypatch.setattr(media, "bundled_ffmpeg", lambda: "C:/project/bundled.exe")
        assert media.find_ffmpeg() == "C:/project/bundled.exe"

    def test_with_neither_there_is_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(media.shutil, "which", lambda name: None)
        monkeypatch.setattr(media, "bundled_ffmpeg", lambda: None)
        assert media.find_ffmpeg() is None

    def test_the_bundled_one_is_none_when_the_package_is_missing_or_has_no_binary(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)  # "import imageio_ffmpeg" now raises ImportError
        assert media.bundled_ffmpeg() is None

        class NoBinary:
            @staticmethod
            def get_ffmpeg_exe() -> str:
                raise RuntimeError("no binary for this platform")

        monkeypatch.setitem(sys.modules, "imageio_ffmpeg", NoBinary)
        assert media.bundled_ffmpeg() is None

        class Gone:
            @staticmethod
            def get_ffmpeg_exe() -> str:
                return str(tmp_path / "missing.exe")

        monkeypatch.setitem(sys.modules, "imageio_ffmpeg", Gone)
        assert media.bundled_ffmpeg() is None

    def test_a_bundled_binary_that_exists_is_returned(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        exe = tmp_path / "ffmpeg.exe"
        exe.write_bytes(b"x")

        class Fake:
            @staticmethod
            def get_ffmpeg_exe() -> str:
                return str(exe)

        monkeypatch.setitem(sys.modules, "imageio_ffmpeg", Fake)
        assert media.bundled_ffmpeg() == str(exe)


# --------------------------------------------------------------------------- #
# The real FFmpeg
# --------------------------------------------------------------------------- #
FFMPEG = media.find_ffmpeg()
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="no FFmpeg on this computer")


def make_input(tmp_path: Path, name: str, *, size: str, codec_args: list[str], audio: bool, seconds: float = 1.0, extra_in: list[str] | None = None) -> bytes:
    """A small recording shaped like a browser's, made with FFmpeg itself."""
    target = tmp_path / name
    command = [FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30:duration={seconds}"]
    if audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    command += (extra_in or []) + codec_args + [str(target)]
    subprocess.run(command, check=True, capture_output=True)
    return target.read_bytes()


def describe(tmp_path: Path, data: bytes) -> tuple[str, list[str]]:
    """FFmpeg's own description of an MP4 (stream lines as text) and its top-level box names, in order."""
    path = tmp_path / "check.mp4"
    path.write_bytes(data)
    text = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    names, pos = [], 0
    while pos + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[pos : pos + 8])
        header = 8
        if size == 1:
            size, header = struct.unpack(">Q", data[pos + 8 : pos + 16])[0], 16
        names.append(kind.decode("latin1"))
        pos += size or len(data) - pos
        if header > size > 1:
            break
    return text, names


@needs_ffmpeg
class TestWithRealFfmpeg:
    WEBM_ARGS = ["-c:v", "libvpx", "-b:v", "1M", "-deadline", "realtime", "-cpu-used", "8"]

    def test_an_odd_sized_webm_with_sound_becomes_a_plain_mp4(self, tmp_path: Path) -> None:
        source = make_input(tmp_path, "in.webm", size="1281x719", codec_args=self.WEBM_ARGS + ["-c:a", "libopus"], audio=True)
        result = media.convert_to_mp4(source, ffmpeg=FFMPEG)
        assert result.ok and result.data
        text, boxes = describe(tmp_path, result.data)
        assert "h264 (High)" in text and "yuv420p(tv" in text and "bt709" in text
        assert "1280x718" in text and "SAR 1:1" in text, "even size, square pixels"
        assert re.search(r"\b30 fps\b", text), "a constant 30 frames per second"
        assert "Audio: aac (LC)" in text and "48000 Hz, stereo" in text
        assert boxes[0] == "ftyp" and "moov" in boxes and "mdat" in boxes
        assert boxes.index("moov") < boxes.index("mdat"), "the index is at the front of the file"
        assert "moof" not in boxes, "not fragmented"

    def test_the_browsers_fragmented_full_range_mp4_is_repaired(self, tmp_path: Path) -> None:
        fragmented = ["-c:v", "libx264", "-pix_fmt", "yuvj420p", "-profile:v", "baseline", "-movflags", "frag_keyframe+empty_moov+default_base_moof"]
        source = make_input(tmp_path, "edge.mp4", size="1280x720", codec_args=fragmented, audio=False)
        _, source_boxes = describe(tmp_path, source)
        assert "moof" in source_boxes, "the test input really is fragmented, like Edge's"
        result = media.convert_to_mp4(source, ffmpeg=FFMPEG)
        assert result.ok and result.data
        text, boxes = describe(tmp_path, result.data)
        assert "moof" not in boxes and boxes.index("moov") < boxes.index("mdat")
        assert "yuv420p(tv" in text and "yuvj420p" not in text and "h264 (High)" in text

    def test_a_recording_without_sound_stays_without_sound_and_is_not_an_error(self, tmp_path: Path) -> None:
        source = make_input(tmp_path, "silent.webm", size="640x360", codec_args=self.WEBM_ARGS, audio=False)
        result = media.convert_to_mp4(source, ffmpeg=FFMPEG)
        text, _ = describe(tmp_path, result.data or b"")
        assert result.ok and "Video: h264" in text and "Audio:" not in text

    def test_a_wide_screen_is_scaled_down_to_the_size_chosen_and_never_up(self, tmp_path: Path) -> None:
        wide = make_input(tmp_path, "wide.webm", size="2560x1440", codec_args=self.WEBM_ARGS, audio=False, seconds=0.5)
        narrow = make_input(tmp_path, "narrow.webm", size="640x360", codec_args=self.WEBM_ARGS, audio=False, seconds=0.5)
        sizes = {}
        for label, data, preset in (("wide-standard", wide, "standard"), ("wide-small", wide, "small"), ("narrow-small", narrow, "small")):
            result = media.convert_to_mp4(data, ffmpeg=FFMPEG, preset=preset)
            assert result.ok, label
            text, _ = describe(tmp_path, result.data or b"")
            sizes[label] = re.search(r"\b(\d{3,4})x(\d{3,4})\b", text.split("Video:")[1]).groups()
        assert sizes == {"wide-standard": ("1920", "1080"), "wide-small": ("1280", "720"), "narrow-small": ("640", "360")}

    def test_the_small_size_makes_a_smaller_file(self, tmp_path: Path) -> None:
        source = make_input(tmp_path, "busy.webm", size="1920x1080", codec_args=self.WEBM_ARGS + ["-b:v", "4M"], audio=False, seconds=2.0)
        standard = media.convert_to_mp4(source, ffmpeg=FFMPEG, preset="standard")
        small = media.convert_to_mp4(source, ffmpeg=FFMPEG, preset="small")
        assert standard.ok and small.ok and len(small.data or b"") < len(standard.data or b"") * 0.7

    def test_garbage_that_looks_like_a_video_is_a_clear_error_not_a_crash(self, tmp_path: Path) -> None:
        result = media.convert_to_mp4(media.WEBM_MAGIC + b"this is not really a video", ffmpeg=FFMPEG)
        assert not result.ok and result.data is None and "could not convert" in result.message

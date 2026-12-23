"""Turn a browser screen recording into an MP4 that WhatsApp, Google Drive, Instagram, YouTube ... accept.

What the browser records is not what those apps want.  Measured on real Edge recordings: the MP4 is
*fragmented* (many small ``moof``/``mdat`` pieces), uses the full-range pixel format ``yuvj420p`` and a variable
frame rate, and the WebM has no duration in its header.  Players cope; upload forms of messaging apps and
cloud drives often refuse the file ("format not supported", "cannot be processed").

This module re-encodes the recording **on this computer** into the plain, universally accepted shape:
H.264 (High profile, ``yuv420p``, limited range, BT.709 tags), a constant 30 frames per second, AAC audio
when there is any, even width and height, and the index at the front of the file (``+faststart``).  The
video never leaves the computer.

FFmpeg comes from the ``imageio-ffmpeg`` package (it ships an FFmpeg build, so ``pip install -r
requirements.txt`` is enough) or from an FFmpeg already on ``PATH``.  Nothing here is needed for the camera or
for recording itself.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

WEBM_MAGIC = b"\x1a\x45\xdf\xa3"  # EBML header: WebM and Matroska files start with it
_MP4_BOXES = (b"ftyp", b"moov", b"mdat", b"wide")  # what the first box of an MP4 / QuickTime file is called
MAX_INPUT_BYTES = 1_000_000_000  # refuse absurdly large uploads instead of filling the disk
CONVERT_TIMEOUT_S = 3600.0  # a long recording takes about as long as it lasted on a slow laptop
OUTPUT_FPS = 30

Runner = Callable[..., "subprocess.CompletedProcess[bytes]"]


@dataclass(frozen=True)
class Preset:
    """How hard to squeeze the result."""

    key: str
    label: str
    help: str
    max_width: int  # wider pictures are scaled down to this (never up)
    crf: int  # x264 quality: lower = better and bigger
    audio_kbps: int
    maxrate_kbps: int = 0  # 0 = no cap on the bit rate


PRESETS: dict[str, Preset] = {
    "standard": Preset(
        "standard",
        "Standard (WhatsApp, Drive, Instagram, YouTube ...)",
        "Full quality up to 1920 pixels wide. Best for Drive, YouTube and anything you will watch on a big screen.",
        max_width=1920,
        crf=23,
        audio_kbps=128,
    ),
    "small": Preset(
        "small",
        "Small file (short clips for chat or e-mail)",
        "At most 1280 pixels wide and about 1.5 Mbit/s: a much smaller file, a little less sharp text.",
        max_width=1280,
        crf=28,
        audio_kbps=96,
        maxrate_kbps=1500,
    ),
}
DEFAULT_PRESET = "standard"


@dataclass(frozen=True)
class ConversionResult:
    """Outcome of a conversion; ``data`` is the MP4 when ``ok``."""

    ok: bool
    message: str
    data: bytes | None = None


def bundled_ffmpeg() -> str | None:
    """The FFmpeg that ships inside the ``imageio-ffmpeg`` package, or ``None`` when it is not installed."""
    try:
        import imageio_ffmpeg

        path = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # ImportError (not installed) or RuntimeError (no binary for this platform)
        return None
    return path if path and Path(path).is_file() else None


def find_ffmpeg() -> str | None:
    """An FFmpeg executable: one on ``PATH`` first, otherwise the one bundled with ``imageio-ffmpeg``."""
    return shutil.which("ffmpeg") or bundled_ffmpeg()


def container_of(data: bytes) -> str:
    """``"webm"``, ``"mp4"`` or ``"unknown"`` -- decided from the file's first bytes, not its name."""
    if data[:4] == WEBM_MAGIC:
        return "webm"  # WebM and Matroska
    if data[4:8] in _MP4_BOXES:
        return "mp4"  # MP4 and QuickTime
    return "unknown"


def format_size(size: int) -> str:
    """``1.4 MB`` style size for messages."""
    if size >= 1_000_000:
        return f"{size / 1_000_000:.1f} MB"
    return f"{max(1, round(size / 1000))} kB"


def ffmpeg_command(ffmpeg: str, source: Path, target: Path, preset: Preset | None = None) -> list[str]:
    """The FFmpeg arguments (a list, never a shell string); the output file is the last one."""
    preset = preset or PRESETS[DEFAULT_PRESET]
    # fps: constant frame rate (browsers record a variable one).  scale: never wider than the preset, always an
    # even width and height (H.264 needs it; screen captures are often odd), out_color_matrix=bt709 makes the colour tag below
    # true for any input (a no-op for the browser's own, already BT.709, files) and out_range=tv turns the browser's
    # full-range yuvj420p into the normal limited range every player and upload form expects.  setsar=1: square pixels
    # (rounding an odd size to an even one would otherwise leave an odd pixel shape that some upload forms refuse).
    video_filter = (
        f"fps={OUTPUT_FPS},scale=w='trunc(min({preset.max_width},iw)/2)*2':h=-2:out_color_matrix=bt709:out_range=tv,setsar=1,format=yuv420p"
    )
    command = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",  # the sound only if there is any
        "-vf",
        video_filter,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(preset.crf),
        "-profile:v",
        "high",
        "-g",
        str(OUTPUT_FPS * 2),  # a full picture every two seconds, so previews and seeking are quick
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
    ]
    if preset.maxrate_kbps:
        command += ["-maxrate", f"{preset.maxrate_kbps}k", "-bufsize", f"{preset.maxrate_kbps * 2}k"]
    command += [
        "-c:a",
        "aac",
        "-b:a",
        f"{preset.audio_kbps}k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",  # the index first, so the file starts playing (and previews) before it is fully loaded
        "-f",
        "mp4",
        str(target),
    ]
    return command


def convert_to_mp4(
    data: bytes,
    *,
    ffmpeg: str | None = None,
    runner: Runner = subprocess.run,
    timeout: float = CONVERT_TIMEOUT_S,
    preset: str = DEFAULT_PRESET,
) -> ConversionResult:
    """Re-encode a recording (WebM or the browser's own MP4) as a standard, shareable MP4.

    Args:
        data: The recording's bytes.
        ffmpeg: FFmpeg executable; found automatically when omitted.
        runner: ``subprocess.run`` (replaced in tests).
        timeout: Seconds before the conversion is abandoned.
        preset: A key of :data:`PRESETS`.
    """
    if not data:
        return ConversionResult(False, "The file is empty.")
    if len(data) > MAX_INPUT_BYTES:
        return ConversionResult(False, "The file is larger than 1 GB; convert it with FFmpeg or OBS directly.")
    if container_of(data) == "unknown":
        return ConversionResult(False, "This does not look like a video recording (WebM, MP4 or MOV).")
    chosen = PRESETS.get(preset)
    if chosen is None:
        return ConversionResult(False, f"Unknown size option {preset!r}.")

    executable = ffmpeg or find_ffmpeg()
    if executable is None:
        return ConversionResult(
            False,
            "FFmpeg is not installed, so the recording cannot be converted here. "
            "Run `pip install -r requirements.txt` (it adds an FFmpeg that stays inside this project).",
        )

    with tempfile.TemporaryDirectory(prefix="sdfa-convert-") as folder:
        source, target = Path(folder, "input.bin"), Path(folder, "output.mp4")
        source.write_bytes(data)
        try:
            completed = runner(
                ffmpeg_command(executable, source, target, chosen),
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ConversionResult(False, f"The conversion took longer than {timeout:.0f} s and was stopped.")
        except OSError as exc:
            return ConversionResult(False, f"FFmpeg could not be started: {exc}")

        if completed.returncode != 0:
            detail = (completed.stderr or b"").decode("utf-8", "replace").strip().splitlines()
            tail = detail[-1] if detail else "no details"
            logger.warning("FFmpeg failed (exit %s): %s", completed.returncode, tail)
            return ConversionResult(False, f"FFmpeg could not convert this file ({tail}).")
        if not target.is_file() or target.stat().st_size == 0:
            return ConversionResult(False, "FFmpeg finished but produced no video.")
        result = target.read_bytes()
        return ConversionResult(
            True,
            f"Ready: {format_size(len(data))} \u2192 {format_size(len(result))}. A standard H.264 MP4, converted on this computer.",
            result,
        )

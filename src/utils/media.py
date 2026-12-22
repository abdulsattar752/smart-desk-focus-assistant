"""Optional WebM -> MP4 conversion for screen recordings (needs FFmpeg on this computer).

Browsers record with ``MediaRecorder``; Chrome and Edge usually produce WebM, which most video
editors and phones open poorly.  If FFmpeg is installed this module re-encodes the file to MP4
(H.264 + AAC) **locally**: the video never leaves the computer.

FFmpeg is *not* a Python dependency of this project.  When it is missing the dashboard says so and
points to OBS Studio instead (which records straight to MP4).  Nothing here is required for the
camera or the screen recorder to work.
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
MAX_INPUT_BYTES = 1_000_000_000  # refuse absurdly large uploads instead of filling the disk
CONVERT_TIMEOUT_S = 900.0

Runner = Callable[..., "subprocess.CompletedProcess[bytes]"]


@dataclass(frozen=True)
class ConversionResult:
    """Outcome of a conversion; ``data`` is the MP4 when ``ok``."""

    ok: bool
    message: str
    data: bytes | None = None


def find_ffmpeg() -> str | None:
    """Path of an FFmpeg executable (on ``PATH``), or ``None``."""
    return shutil.which("ffmpeg")


def container_of(data: bytes) -> str:
    """``"webm"``, ``"mp4"`` or ``"unknown"`` -- decided from the file's first bytes, not its name."""
    if data[:4] == WEBM_MAGIC:
        return "webm"
    if data[4:8] == b"ftyp":
        return "mp4"
    return "unknown"


def ffmpeg_command(ffmpeg: str, source: Path, target: Path) -> list[str]:
    """The FFmpeg arguments (a list, never a shell string)."""
    return [
        ffmpeg,
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        # Round the width and height down to even numbers: H.264 requires it and screen captures are often odd.
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(target),
    ]


def convert_to_mp4(
    data: bytes,
    *,
    ffmpeg: str | None = None,
    runner: Runner = subprocess.run,
    timeout: float = CONVERT_TIMEOUT_S,
) -> ConversionResult:
    """Re-encode a WebM recording as MP4.

    Args:
        data: The WebM file's bytes.
        ffmpeg: FFmpeg executable; found on ``PATH`` when omitted.
        runner: ``subprocess.run`` (replaced in tests).
        timeout: Seconds before the conversion is abandoned.
    """
    if not data:
        return ConversionResult(False, "The file is empty.")
    if len(data) > MAX_INPUT_BYTES:
        return ConversionResult(False, "The file is larger than 1 GB; convert it with FFmpeg or OBS directly.")
    kind = container_of(data)
    if kind == "mp4":
        return ConversionResult(False, "This file is already an MP4; there is nothing to convert.")
    if kind != "webm":
        return ConversionResult(False, "This does not look like a WebM recording from the screen recorder.")

    executable = ffmpeg or find_ffmpeg()
    if executable is None:
        return ConversionResult(False, "FFmpeg is not installed, so the recording cannot be converted here.")

    with tempfile.TemporaryDirectory(prefix="sdfa-convert-") as folder:
        source, target = Path(folder, "input.webm"), Path(folder, "output.mp4")
        source.write_bytes(data)
        try:
            completed = runner(
                ffmpeg_command(executable, source, target),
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
        return ConversionResult(True, "Converted to MP4 on this computer.", target.read_bytes())

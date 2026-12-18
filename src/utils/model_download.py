"""One-time download of MediaPipe ``.task`` model files (face and hand landmarkers).

The models are not bundled with the pip package.  They are fetched once from
Google's public MediaPipe bucket into ``models/`` and reused offline afterwards.
The download is written to a ``.part`` file first and renamed on success, so an
interrupted download can never leave a corrupt model behind.
"""

from __future__ import annotations

import logging
import os
import urllib.error
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

MIN_MODEL_BYTES = 1_000_000  # sanity check: a truncated download is far smaller


def model_is_present(path: Path, min_bytes: int = MIN_MODEL_BYTES) -> bool:
    """True if ``path`` exists and is not obviously truncated."""
    return path.is_file() and path.stat().st_size >= min_bytes


def download_model(url: str, path: Path, label: str, error_cls: type[Exception], min_bytes: int = MIN_MODEL_BYTES) -> Path:
    """Download ``url`` to ``path`` atomically.

    Args:
        url: Where to fetch the file from.
        path: Final location (its folder is created if needed).
        label: Human-readable model name for log and error messages.
        error_cls: Exception type to raise on failure (e.g. ``FaceModelError``).
        min_bytes: Anything smaller is treated as a cut-off download.

    Raises:
        error_cls: if the download fails or the file is too small.
    """
    logger.info("%s not found at %s - downloading (one-time)...", label, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "smart-desk-focus-assistant"})
        with urllib.request.urlopen(request, timeout=30) as response, open(partial, "wb") as out:
            while chunk := response.read(1 << 16):
                out.write(chunk)
        if partial.stat().st_size < min_bytes:
            raise error_cls(f"Downloaded {label.lower()} is too small; the download was probably cut off.")
        os.replace(partial, path)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        partial.unlink(missing_ok=True)
        raise error_cls(
            f"Could not download the {label.lower()} from {url} ({exc}). Download it manually and save it as {path}."
        ) from exc
    except error_cls:
        partial.unlink(missing_ok=True)
        raise

    logger.info("%s saved to %s", label, path)
    return path

"""Process-wide runtime tuning that must happen *before* torch / MediaPipe / OpenCV load.

Call :func:`configure_runtime` as the very first thing in every entry point
(``main.py``, ``app/dashboard.py``).  Values already present in the environment
are never overwritten, so you can still override any of them yourself.
"""

from __future__ import annotations

import os
import sys

_RUNTIME_DEFAULTS: dict[str, str] = {
    # PyTorch (YOLO) uses OpenMP.  By default its worker threads *spin-wait* for ~200 ms
    # after every inference.  We run inference every ~0.3 s, so they would spin almost
    # continuously.  Measured on a 2-core laptop: ~130 % -> ~68 % of one core, same latency.
    "KMP_BLOCKTIME": "0",
    "OMP_WAIT_POLICY": "PASSIVE",
    # Windows: the Media Foundation capture backend can take ~30 s to open a webcam
    # unless its hardware transforms are disabled (only matters if DirectShow fails).
    "OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS": "0",
}


def configure_runtime() -> None:
    """Apply :data:`_RUNTIME_DEFAULTS` to ``os.environ`` (without overriding existing values)."""
    for key, value in _RUNTIME_DEFAULTS.items():
        os.environ.setdefault(key, value)
    if "torch" in sys.modules:  # too late for the OpenMP settings; not an error, just less efficient
        import logging

        logging.getLogger(__name__).debug("torch was imported before configure_runtime(); CPU tuning may not apply.")

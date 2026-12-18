"""Application-wide logging setup (console + rotating file in ``logs/``)."""

from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

from src.utils.config import LOGS_DIR

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_configured = False


def configure_logging(level: int = logging.INFO, log_dir: Path = LOGS_DIR) -> None:
    """Configure the root logger once; later calls are no-ops.

    Logs go to the console and to ``logs/app.log`` (1 MB x 3 rotating files).
    Only text events are logged -- never frames or images.
    """
    global _configured
    if _configured:
        return

    root = logging.getLogger()
    root.setLevel(level)
    formatter = logging.Formatter(_LOG_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_dir / "app.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    except OSError as exc:  # read-only disk etc. -- keep running with console logging only
        root.warning("File logging disabled: %s", exc)

    # Third-party libraries are chatty at INFO/DEBUG.
    for noisy in ("matplotlib", "PIL", "urllib3", "asyncio", "watchdog", "fsevents", "comtypes"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True

"""An ASCII banner for the terminal, shown by ``python main.py`` in an interactive window.

It is branding only: a logo, the tagline and the author credit.  It is **not** printed when the output
is piped or redirected (so logs, tests and ``| more`` stay clean), it is plain ASCII (no console code page
can choke on it) and colours are skipped when ``NO_COLOR`` is set or the terminal cannot show them.
The README starts with the same logo (``tests/test_banner.py`` keeps the two identical).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from typing import TextIO

LOGO = r""" ____   __  __     _     ____   _____     ____   _____  ____   _  __
/ ___| |  \/  |   / \   |  _ \ |_   _|   |  _ \ | ____|/ ___| | |/ /
\___ \ | |\/| |  / _ \  | |_) |  | |     | | | ||  _|  \___ \ | ' /
 ___) || |  | | / ___ \ |  _ <   | |     | |_| || |___  ___) || . \
|____/ |_|  |_|/_/   \_\|_| \_\  |_|     |____/ |_____||____/ |_|\_\
"""
TAGLINE = "FOCUS//ASSISTANT  ::  runs on this computer  ::  no cloud  ::  no uploads"
CREDIT = "prepared by Abdul Sattar // AI Full-Stack Engineer -> Applied AI / LLM Engineer"

_GREEN, _CYAN, _DIM, _RESET = "\x1b[92m", "\x1b[96m", "\x1b[2m", "\x1b[0m"


def banner(color: bool = False) -> str:
    """The banner as text (with ANSI colour codes when ``color`` is true)."""
    logo = LOGO.rstrip("\n")
    if not color:
        return f"\n{logo}\n{TAGLINE}\n{CREDIT}\n"
    return f"\n{_GREEN}{logo}{_RESET}\n{_CYAN}{TAGLINE}{_RESET}\n{_DIM}{CREDIT}{_RESET}\n"


def _enable_windows_ansi() -> bool:
    """Ask the Windows console to understand colour codes (it does not unless asked)."""
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(-11)  # standard output
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:  # not a Windows console, or no ctypes: just go without colour
        return False


def wants_color(environ: Mapping[str, str], windows_ansi: bool | None = None) -> bool:
    """Colour is on unless ``NO_COLOR`` is set, the terminal is ``dumb``, or Windows would not show it."""
    if "NO_COLOR" in environ or environ.get("TERM") == "dumb":
        return False
    if os.name == "nt":
        return _enable_windows_ansi() if windows_ansi is None else windows_ansi
    return True


def print_banner(stream: TextIO | None = None, environ: Mapping[str, str] | None = None) -> bool:
    """Print the banner if ``stream`` is an interactive terminal.  Returns whether it was printed."""
    stream = stream if stream is not None else sys.stdout
    if not getattr(stream, "isatty", lambda: False)():
        return False
    color = wants_color(os.environ if environ is None else environ)
    stream.write(banner(color) + "\n")
    stream.flush()
    return True

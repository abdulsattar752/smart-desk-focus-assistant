"""The dashboard's "hacker terminal" brand: stylesheet, logo, status ticker and the digital-rain texture.

Colours, the monospace font and the sharp corners live in ``.streamlit/config.toml`` so that every
Streamlit widget follows them.  A theme cannot do glow, scan-lines or animation, so those live here, in
two plain CSS files that are injected with ``st.html``:

* ``hacker.css`` -- the *look*: glow, headings, the ticker, the digital-rain texture (all still).
* ``hacker_motion.css`` -- the *motion*: scan beam, glitching title, typing greeting, falling rain,
  scrolling ticker.  It is wrapped in ``prefers-reduced-motion: no-preference`` and it is left out
  completely when the "Animated effects" switch in the sidebar is off.

Rules this module keeps (``tests/test_branding.py`` checks them):

* **Private.**  Nothing is fetched: no web fonts, no remote images, no ``@import``.  The rain texture is
  generated here as an inline SVG.
* **Honest.**  The effects are decoration around the page.  Nothing animates over the camera picture,
  and the ticker only states things that are true of this app.
* **Readable and safe.**  Text keeps its contrast, nothing flashes more than three times a second, and
  the ASCII-art style decoration is hidden from screen readers.
* **Cheap.**  Every animation moves a layer with ``transform`` or touches a 2 px line, so the browser
  does not repaint the page (this machine's CPU is busy with the vision pipeline).
"""

from __future__ import annotations

import random
from functools import lru_cache
from html import escape
from pathlib import Path

import streamlit as st

from app.view_models import AUTHOR_NAME, AUTHOR_ROLE

APP_DIR = Path(__file__).resolve().parent
LOOK_CSS = APP_DIR / "hacker.css"
MOTION_CSS = APP_DIR / "hacker_motion.css"
LOGO = APP_DIR / "assets" / "logo.svg"
ICON = APP_DIR / "assets" / "icon.svg"

# Everything in the ticker is a statement the app can stand behind (see the README "Privacy" section).
TICKER_LEAD = "System online"
TICKER_ITEMS: tuple[str, ...] = (
    "Runs on this computer",
    "No cloud, no uploads",
    "Camera video is never recorded or sent anywhere",
    "Watches face, eyes, hands, objects and phone",
    "Attention is estimated from head pose, not eye-gaze tracking",
    "Voice alerts work offline",
    f"Prepared by {AUTHOR_NAME} \u00b7 {AUTHOR_ROLE}",
)

MOTION_HELP = (
    "Scan-lines, a glitching title, a typing greeting, falling code and a scrolling ticker. "
    "Turn this off if you want the page calmer or the computer is busy. The page also stays still "
    "automatically when your system's \"reduce motion\" setting is on."
)


def ticker_html() -> str:
    """The status ticker.

    The moving strip is hidden from screen readers (it repeats itself so it can loop); one visually hidden
    sentence carries the same facts once.
    """
    items = "".join(f'<span class="hx-ticker__item">{escape(item)}</span>' for item in TICKER_ITEMS)
    spoken = escape(". ".join((TICKER_LEAD, *TICKER_ITEMS)) + ".")
    return (
        '<div class="hx-ticker" role="note">'
        f'<span class="hx-ticker__lead" aria-hidden="true">{escape(TICKER_LEAD)}</span>'
        '<div class="hx-ticker__viewport" aria-hidden="true"><div class="hx-ticker__track">'
        f'<div class="hx-ticker__copy">{items}</div><div class="hx-ticker__copy">{items}</div>'
        "</div></div>"
        f'<span class="hx-sr">{spoken}</span>'
        "</div>"
    )


# --------------------------------------------------------------------------- #
# Digital rain: a tile of green characters, as an inline SVG (no file, no request)
# --------------------------------------------------------------------------- #
# ASCII only, so every monospace font has all of them (no empty "tofu" boxes).
_RAIN_CHARS = "0123456789ABCDEF<>/{}[];:=+*#$%"
_RAIN_HEAD = "#d8ffe4"
_RAIN_BODY = "#00ff41"


def rain_svg(width: int, height: int, columns: int, font_px: int, seed: int) -> str:
    """One seamless vertical tile of falling characters.

    Each column holds a short run of characters whose brightness grows towards a bright "head".  Rows wrap
    around the top and bottom edge, so stacking the tile repeats without a seam.
    """
    rng = random.Random(seed)
    row_h = font_px * 1.2
    rows = int(height // row_h)
    column_w = width / columns
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}' "
        f"font-family='Consolas,Courier New,monospace' font-size='{font_px}' fill='{_RAIN_BODY}'>"
    ]
    for column in range(columns):
        length = rng.randint(5, 13)
        start = rng.randrange(rows)
        x = round(column * column_w + column_w / 2 - font_px * 0.3, 1)
        for index in range(length):
            y = round(((start + index) % rows + 1) * row_h, 1)
            glyph = escape(rng.choice(_RAIN_CHARS))
            if index == length - 1:  # the head of the run
                parts.append(f"<text x='{x}' y='{y}' fill='{_RAIN_HEAD}'>{glyph}</text>")
            else:
                opacity = 0.1 + 0.8 * (index / (length - 1)) ** 2
                parts.append(f"<text x='{x}' y='{y}' fill-opacity='{opacity:.2f}'>{glyph}</text>")
    parts.append("</svg>")
    return "".join(parts)


def svg_data_uri(svg: str) -> str:
    """``url("data:image/svg+xml,...")`` for use in CSS (only the characters CSS cannot take are escaped)."""
    escaped = svg.replace("%", "%25").replace("#", "%23").replace("<", "%3C").replace(">", "%3E")
    return f'url("data:image/svg+xml,{escaped}")'


@lru_cache(maxsize=1)
def rain_variables() -> str:
    """The two CSS variables that hold the near (bright, small) and far (dim, large) rain layers."""
    near = svg_data_uri(rain_svg(320, 420, columns=16, font_px=14, seed=11))
    far = svg_data_uri(rain_svg(400, 520, columns=10, font_px=20, seed=29))
    return f":root{{--hx-rain-a:{near};--hx-rain-b:{far};}}"


def stylesheet(motion: bool = True) -> str:
    """The whole stylesheet as one ``<style>`` element (read on every call, so edits show on the next rerun)."""
    css = [rain_variables(), LOOK_CSS.read_text(encoding="utf-8")]
    if motion:
        css.append(MOTION_CSS.read_text(encoding="utf-8"))
    return "<style>\n" + "\n".join(css) + "\n</style>"


def apply_branding(motion: bool = True) -> None:
    """Add the logo and the stylesheet to the page (call once per run, near the top)."""
    st.logo(str(LOGO), icon_image=str(ICON), size="large")
    st.html(stylesheet(motion))


def render_ticker() -> None:
    st.html(ticker_html())

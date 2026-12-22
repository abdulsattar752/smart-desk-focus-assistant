"""The hacker-terminal brand: stylesheet, ticker, logo and the digital-rain texture (``app/branding.py``).

These tests guard the promises the brand makes: it never contacts the internet, it only targets elements
the dashboard really creates, nothing animates unless motion is allowed, nothing flashes fast, and the
decoration stays off the camera picture and out of the screen-reader text.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote

import pytest

from app import branding
from app.branding import (
    ICON,
    LOGO,
    LOOK_CSS,
    MOTION_CSS,
    TICKER_ITEMS,
    rain_svg,
    rain_variables,
    stylesheet,
    svg_data_uri,
    ticker_html,
)
from app.view_models import AUTHOR_NAME
from src.utils.config import PROJECT_ROOT

DASHBOARD_SOURCE = (PROJECT_ROOT / "app" / "dashboard.py").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def look() -> str:
    return LOOK_CSS.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def motion() -> str:
    return MOTION_CSS.read_text(encoding="utf-8")


def strip_comments(css: str) -> str:
    return re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)


def outside_urls(css: str) -> list[str]:
    """Every ``url(...)`` in ``css`` that is not an inline ``data:`` image."""
    urls = [u.strip() for u in re.findall(r"url\(([^)]*)\)", css)]
    return [u for u in urls if not u.strip("\"'").startswith("data:")]


class TestStylesheet:
    def test_both_stylesheets_have_balanced_braces(self, look: str, motion: str) -> None:
        for css in (look, motion):
            code = strip_comments(css)
            assert code.count("{") == code.count("}") > 0

    def test_the_look_is_included_always_and_the_motion_only_when_asked(self) -> None:
        with_motion, without = stylesheet(motion=True), stylesheet(motion=False)
        assert "hx-ticker" in with_motion and "hx-ticker" in without
        assert "@keyframes" in with_motion and "@keyframes" not in without
        assert "hx-marquee" in with_motion and "hx-marquee" not in without

    def test_it_is_one_style_element_that_takes_no_layout_space(self) -> None:
        css = stylesheet()
        assert css.startswith("<style>") and css.rstrip().endswith("</style>")
        assert css.count("<style") == 1  # st.html puts a style-only block in the hidden event container

    def test_the_still_stylesheet_does_not_animate_anything(self, look: str) -> None:
        code = strip_comments(look)
        assert "@keyframes" not in code and "animation" not in code

    def test_every_animation_lives_inside_the_no_motion_preference_query(self, motion: str) -> None:
        code = strip_comments(motion).strip()
        assert code.startswith("@media (prefers-reduced-motion: no-preference) {")
        assert code.endswith("}")
        # one top-level block only: after the opening line the braces never return to depth zero before the end
        depth, opened = 0, False
        for index, char in enumerate(code):
            depth += char == "{"
            depth -= char == "}"
            opened = opened or depth > 0
            if opened and depth == 0:
                assert index == len(code) - 1, "something sits outside the reduced-motion media query"

    def test_nothing_flashes_faster_than_three_times_a_second(self, motion: str) -> None:
        durations = [float(d) for d in re.findall(r"animation:\s*[\w-]+\s+([\d.]+)s", strip_comments(motion))]
        assert len(durations) >= 8
        assert min(durations) >= 1.0  # the fastest effect is the caret, one blink per 1.1 s

    def test_the_scan_lines_stay_faint(self, look: str) -> None:
        rule = re.search(r"body::after\s*{(.*?)}", strip_comments(look), flags=re.DOTALL)
        assert rule is not None
        alphas = [float(a) for a in re.findall(r"rgba\(0,\s*255,\s*65,\s*([\d.]+)\)", rule.group(1))]
        assert alphas and max(alphas) <= 0.04

    def test_the_camera_picture_is_lifted_above_the_scan_lines(self, look: str) -> None:
        assert 'key="hx_preview"' in DASHBOARD_SOURCE
        overlay = int(re.search(r"body::after\s*{[^}]*z-index:\s*(\d+)", look).group(1))
        lifted = int(re.search(r"\.st-key-hx_preview\s*{[^}]*z-index:\s*(\d+)", look).group(1))
        assert lifted > overlay


class TestStylesheetTouchesOnlyWhatTheAppCreates:
    def test_every_named_container_in_the_css_exists_in_the_dashboard(self, look: str, motion: str) -> None:
        css = strip_comments(look + motion)
        keys = set(re.findall(r"\.st-key-([A-Za-z0-9_]+)", css))
        assert {"hx_title", "hx_hero", "hx_whoami", "hx_preview", "start_btn", "stop_btn"} <= keys
        for key in keys:
            assert f'key="{key}"' in DASHBOARD_SOURCE or f'key=f"{key}' in DASHBOARD_SOURCE, f"no container named {key}"

    def test_the_section_headings_are_found_by_the_name_prefix_the_dashboard_uses(self, look: str) -> None:
        assert '[class*="st-key-hx_section_"]' in look
        assert 'key=f"hx_section_{index}"' in DASHBOARD_SOURCE

    def test_no_private_streamlit_class_or_test_id_is_used(self, look: str, motion: str) -> None:
        css = strip_comments(look + motion)
        for private in ("data-testid", "emotion", "stApp", "stMain", "stSidebar", "stVerticalBlock", "stMarkdown"):
            assert private not in css, private


class TestPrivacy:
    def test_the_css_never_reaches_the_internet(self, look: str, motion: str) -> None:
        css = strip_comments(look + motion)
        assert "@import" not in css and "@font-face" not in css
        assert "http" not in css and "//fonts" not in css
        assert outside_urls(css) == [], "every url() must be an inline data: image"

    def test_the_url_checker_itself_catches_remote_images(self) -> None:
        assert outside_urls('a{background:url("https://x.test/a.png")}') == ['"https://x.test/a.png"']
        assert outside_urls("a{background:url( /local/file.png )}") == ["/local/file.png"]
        assert outside_urls('a{background:url("data:image/svg+xml,%3Csvg%3E")}') == []

    def test_the_injected_stylesheet_only_loads_inline_images(self) -> None:
        for url in re.findall(r"url\(([^)]{0,40})", stylesheet()):
            assert url.strip("\"' ").startswith("data:image/svg+xml,"), url

    def test_the_tab_icon_is_a_local_file_not_a_material_icon_fetched_from_google(self) -> None:
        assert "page_icon=str(ICON)" in DASHBOARD_SOURCE
        assert 'page_icon=":material' not in DASHBOARD_SOURCE
        assert ICON.is_file()

    @pytest.mark.parametrize("path", [LOGO, ICON])
    def test_the_logo_files_are_plain_svg_without_scripts_or_links(self, path: Path) -> None:
        root = ET.fromstring(path.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg")
        text = path.read_text(encoding="utf-8").lower()
        for forbidden in ("<script", "<image", "href", "http://www.w3.org/1999/xlink", "@import", "url("):
            assert forbidden not in text, forbidden


class TestDigitalRain:
    def test_the_tile_is_valid_svg_made_of_plain_text_only(self) -> None:
        root = ET.fromstring(rain_svg(320, 420, columns=16, font_px=14, seed=11))
        assert root.tag.endswith("svg") and root.get("width") == "320" and root.get("height") == "420"
        children = {child.tag.split("}")[-1] for child in root}
        assert children == {"text"}  # no image, script or link can hide in it

    def test_it_is_the_same_every_time(self) -> None:
        assert rain_svg(320, 420, 16, 14, seed=11) == rain_svg(320, 420, 16, 14, seed=11)
        assert rain_svg(320, 420, 16, 14, seed=11) != rain_svg(320, 420, 16, 14, seed=12)

    def test_it_only_uses_characters_every_font_has(self) -> None:
        root = ET.fromstring(rain_svg(400, 520, columns=10, font_px=20, seed=29))
        glyphs = "".join(text.text or "" for text in root)
        assert glyphs and glyphs.isascii() and glyphs.isprintable()

    def test_every_run_has_a_bright_head_and_a_fading_tail(self) -> None:
        root = ET.fromstring(rain_svg(320, 420, columns=16, font_px=14, seed=11))
        heads = [t for t in root if t.get("fill") == "#d8ffe4"]
        tails = [float(t.get("fill-opacity")) for t in root if t.get("fill-opacity")]
        assert len(heads) == 16  # one per column
        assert min(tails) >= 0.1 and max(tails) < 1.0

    def test_it_stays_small(self) -> None:
        assert len(rain_variables()) < 40_000  # it is re-sent whenever the whole page reruns

    def test_the_css_data_uri_is_a_safe_single_token_that_decodes_back_to_the_svg(self) -> None:
        svg = rain_svg(320, 420, 16, 14, seed=11)
        uri = svg_data_uri(svg)
        inner = uri[len('url("data:image/svg+xml,') : -2]
        assert uri.startswith('url("data:image/svg+xml,') and uri.endswith('")')
        assert not any(char in inner for char in '<>#"\n')
        assert unquote(inner) == svg

    def test_the_two_layers_are_defined_as_css_variables(self) -> None:
        variables = rain_variables()
        assert variables.startswith(":root{") and "--hx-rain-a:" in variables and "--hx-rain-b:" in variables


class TestTicker:
    def test_every_statement_is_in_the_markup_once_per_copy(self) -> None:
        html = ticker_html()
        for item in TICKER_ITEMS:
            assert html.count(item.replace("&", "&amp;")) == 3  # two moving copies and one for screen readers

    def test_the_moving_strip_is_hidden_from_screen_readers_and_the_text_is_read_once(self) -> None:
        html = ticker_html()
        assert 'class="hx-ticker__viewport" aria-hidden="true"' in html
        assert 'class="hx-ticker__lead" aria-hidden="true"' in html
        assert html.count('class="hx-sr"') == 1

    def test_it_makes_only_claims_the_readme_and_privacy_notes_make(self) -> None:
        text = " ".join(TICKER_ITEMS).lower()
        for claim in ("runs on this computer", "no cloud, no uploads", "never recorded or sent anywhere"):
            assert claim in text
        assert "eye-gaze tracking" in text  # the honest caveat about attention is part of the brand
        assert AUTHOR_NAME in text.title() or AUTHOR_NAME.lower() in text

    def test_it_has_no_links_scripts_or_images(self) -> None:
        html = ticker_html().lower()
        for forbidden in ("<a ", "href", "<script", "<img", "src="):
            assert forbidden not in html, forbidden

    def test_text_is_escaped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(branding, "TICKER_ITEMS", ("a <b> & c",))
        html = ticker_html()
        assert "<b>" not in html and "a &lt;b&gt; &amp; c" in html


class TestMotionHelp:
    def test_the_switch_tells_the_user_that_reduced_motion_is_respected(self) -> None:
        assert "reduce motion" in branding.MOTION_HELP

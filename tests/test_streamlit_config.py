"""Guard the privacy-relevant and performance-relevant dashboard settings in ``.streamlit/config.toml``."""

from __future__ import annotations

import pytest

from src.utils.config import PROJECT_ROOT

tomllib = pytest.importorskip("tomllib", reason="needs Python 3.11+ (standard-library TOML parser)")

CONFIG = PROJECT_ROOT / ".streamlit" / "config.toml"


@pytest.fixture(scope="module")
def config() -> dict:
    return tomllib.loads(CONFIG.read_text(encoding="utf-8"))


def test_dashboard_is_only_served_to_this_computer(config: dict) -> None:
    # Streamlit's default is to listen on every interface, which would expose the live webcam preview on the LAN.
    assert config["server"]["address"] == "127.0.0.1"


def test_usage_statistics_are_disabled(config: dict) -> None:
    assert config["browser"]["gatherUsageStats"] is False


def test_forced_garbage_collection_after_every_rerun_is_off(config: dict) -> None:
    # Fragments rerun several times a second; a full gc.collect() each time dominated the CPU use.
    assert config["runner"]["postScriptGC"] is False


def test_theme_is_dark_with_a_green_primary(config: dict) -> None:
    theme = config["theme"]
    assert theme["base"] == "dark"
    primary = theme["primaryColor"].lstrip("#")
    red, green, blue = (int(primary[i : i + 2], 16) for i in (0, 2, 4))
    assert green > red and green > blue


def test_chart_palette_has_one_colour_per_focus_state(config: dict) -> None:
    from app.view_models import STATE_ORDER

    assert len(config["theme"]["chartCategoricalColors"]) == len(STATE_ORDER)


# --------------------------------------------------------------------------- #
# The "hacker terminal" brand: it must stay readable and must not call out to the internet
# --------------------------------------------------------------------------- #
def _luminance(color: str) -> float:
    channels = [int(color.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(foreground: str, background: str) -> float:
    """WCAG contrast ratio of two ``#rrggbb`` colours (1 to 21)."""
    lighter, darker = sorted((_luminance(foreground), _luminance(background)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


class TestHackerBrandContrast:
    def test_the_contrast_helper_matches_the_known_extremes(self) -> None:
        assert contrast("#000000", "#ffffff") == pytest.approx(21.0)
        assert contrast("#777777", "#777777") == pytest.approx(1.0)

    @pytest.mark.parametrize("surface", ["backgroundColor", "secondaryBackgroundColor"])
    def test_body_text_and_the_neon_accents_are_easy_to_read_on_the_page(self, config: dict, surface: str) -> None:
        theme = config["theme"]
        for key in ("textColor", "greenTextColor", "linkColor", "blueTextColor", "codeTextColor"):
            assert contrast(theme[key], theme[surface]) >= 7, f"{key} on {surface}"

    def test_the_sidebar_is_just_as_readable(self, config: dict) -> None:
        sidebar = config["theme"]["sidebar"]
        for key in ("textColor", "linkColor", "codeTextColor"):
            assert contrast(sidebar[key], sidebar["backgroundColor"]) >= 7, key
            assert contrast(sidebar[key], sidebar["secondaryBackgroundColor"]) >= 7, key

    def test_the_white_label_on_a_primary_button_is_readable(self, config: dict) -> None:
        assert contrast("#ffffff", config["theme"]["primaryColor"]) >= 4.5

    def test_widget_borders_can_be_seen_against_the_page(self, config: dict) -> None:
        theme = config["theme"]
        assert contrast(theme["borderColor"], theme["backgroundColor"]) >= 3
        assert contrast(theme["borderColor"], theme["secondaryBackgroundColor"]) >= 3

    def test_every_chart_colour_is_readable_on_the_page(self, config: dict) -> None:
        theme = config["theme"]
        for color in theme["chartCategoricalColors"]:
            assert contrast(color, theme["backgroundColor"]) >= 4.5, color

    def test_the_status_colours_keep_their_meaning(self, config: dict) -> None:
        theme = config["theme"]
        for key in ("redColor", "orangeColor", "yellowColor", "violetColor", "grayColor"):
            assert contrast(theme[key], theme["backgroundColor"]) >= 4.5, key
        palette = theme["chartCategoricalColors"]
        assert palette[0] == theme["greenColor"]  # focused is the brand green
        assert palette[3] == theme["redColor"]  # a phone is the alarm colour


class TestHackerBrandPrivacy:
    def test_the_theme_uses_the_font_that_ships_with_streamlit_not_a_web_font(self, config: dict) -> None:
        theme = config["theme"]
        assert "fontFaces" not in theme
        for key in ("font", "headingFont", "codeFont"):
            assert theme[key] == "monospace", key  # a "Name:https://fonts..." value would contact Google Fonts

    def test_the_config_file_contains_no_web_address_outside_comments(self) -> None:
        lines = [line.split("#", 1)[0] for line in CONFIG.read_text(encoding="utf-8").splitlines()]
        assert not [line for line in lines if "http" in line]

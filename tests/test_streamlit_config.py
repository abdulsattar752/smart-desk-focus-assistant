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

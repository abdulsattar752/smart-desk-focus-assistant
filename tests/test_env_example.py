"""Keep ``.env.example`` honest: it must document every setting and show only default values."""

from __future__ import annotations

from dataclasses import fields

from src.utils.config import PROJECT_ROOT, Settings, load_settings, parse_env_file

EXAMPLE = PROJECT_ROOT / ".env.example"


def test_example_parses_and_equals_the_defaults() -> None:
    assert load_settings(env_file=EXAMPLE, environ={}) == Settings()


def test_every_setting_is_documented_and_nothing_unknown_is_listed() -> None:
    documented = set(parse_env_file(EXAMPLE))
    defaults = Settings()
    expected = {
        f"{section.name}_{field.name}".upper()
        for section in fields(defaults)
        for field in fields(getattr(defaults, section.name))
    }
    assert documented == expected, {"missing": expected - documented, "unknown": documented - expected}

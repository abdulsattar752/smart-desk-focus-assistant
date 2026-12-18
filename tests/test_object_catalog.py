"""Class lists, spoken names and articles: the words the assistant uses."""

from __future__ import annotations

import pytest

from src.detection.object_catalog import (
    UNKNOWN_LABEL,
    display_name,
    parse_class_list,
    spoken_name,
    with_article,
)
from src.utils.config import DEFAULT_OBJECT_CLASSES

COCO_SAMPLE = ["person", "cell phone", "bottle", "book", "cup", "laptop", "keyboard", "mouse", "remote", "chair", "tv"]


class TestClassList:
    def test_default_list_selects_the_handheld_classes_and_skips_furniture(self) -> None:
        selected, unknown = parse_class_list(DEFAULT_OBJECT_CLASSES, COCO_SAMPLE + ["scissors", "clock"])
        for expected in ("cell phone", "bottle", "book", "cup", "laptop", "keyboard", "mouse", "remote"):
            assert expected in selected
        assert "chair" not in selected and "tv" not in selected
        assert "person" not in selected
        assert "wine glass" in DEFAULT_OBJECT_CLASSES and "wine glass" in unknown  # not in this tiny sample

    def test_all_means_every_class_except_person(self) -> None:
        selected, unknown = parse_class_list("all", COCO_SAMPLE)
        assert selected == frozenset(COCO_SAMPLE) - {"person"}
        assert unknown == []

    def test_person_can_never_be_selected_explicitly(self) -> None:
        selected, unknown = parse_class_list("person, cup", COCO_SAMPLE)
        assert selected == {"cup"}
        assert unknown == ["person"]

    def test_unknown_names_are_reported_not_silently_dropped(self) -> None:
        selected, unknown = parse_class_list("cup, unicorn ,BOOK", COCO_SAMPLE)
        assert selected == {"cup", "book"}  # case and spaces are forgiven
        assert unknown == ["unicorn"]


class TestNames:
    @pytest.mark.parametrize(
        "label, spoken, shown",
        [
            ("cell phone", "mobile phone", "Mobile Phone"),
            ("bottle", "bottle", "Bottle"),
            ("book", "book", "Book"),
            ("cup", "cup", "Cup"),
            ("mouse", "computer mouse", "Computer Mouse"),
            ("remote", "remote control", "Remote Control"),
            ("laptop", "laptop", "Laptop"),
            ("keyboard", "keyboard", "Keyboard"),
            (UNKNOWN_LABEL, "unknown object", "Unknown Object"),
        ],
    )
    def test_spoken_and_displayed_names(self, label: str, spoken: str, shown: str) -> None:
        assert spoken_name(label) == spoken
        assert display_name(label) == shown

    @pytest.mark.parametrize(
        "name, expected",
        [
            ("mobile phone", "a mobile phone"),
            ("apple", "an apple"),
            ("orange", "an orange"),
            ("umbrella", "an umbrella"),
            ("pair of scissors", "a pair of scissors"),
            ("book", "a book"),
        ],
    )
    def test_articles(self, name: str, expected: str) -> None:
        assert with_article(name) == expected

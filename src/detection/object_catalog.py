"""Which objects we recognise, and how their names are shown and spoken.

YOLOv8 is trained on the 80 COCO classes.  That is the *only* set of things this app can
name: anything else is simply not in the model's vocabulary, and the app says so
("Unknown Object") instead of guessing.

This module is pure text handling (no models, no cameras) so it is trivial to test.
"""

from __future__ import annotations

from typing import Iterable

UNKNOWN_LABEL = "unknown object"  # internal label used for low-confidence objects in/near a hand
PERSON_CLASS_NAME = "person"

# COCO name -> the words we say / show.  Anything not listed is used as-is ("book", "cup", "laptop").
# "bottle" stays "bottle": the model cannot tell a water bottle from a shampoo bottle, and we only
# claim what it can see.  Change the text here if you prefer "water bottle".
SPOKEN_NAMES: dict[str, str] = {
    "cell phone": "mobile phone",
    "mouse": "computer mouse",
    "remote": "remote control",
    "hair drier": "hair dryer",
    "sports ball": "ball",
    "tv": "television",
    "couch": "sofa",
    "dining table": "table",
    "scissors": "pair of scissors",
}


def parse_class_list(text: str, available: Iterable[str]) -> tuple[frozenset[str], list[str]]:
    """Turn the ``OBJECTS_CLASSES`` setting into a set of COCO class names.

    Args:
        text: Comma-separated class names, or ``"all"``.
        available: Class names the loaded model really has.

    Returns:
        ``(selected, unknown)``: the usable names (``person`` is never included, it is not an
        object you hold) and the requested names the model does not know.
    """
    names = {name for name in available if name != PERSON_CLASS_NAME}
    if text.strip().lower() == "all":
        return frozenset(names), []
    requested = [part.strip().lower() for part in text.split(",") if part.strip()]
    selected = frozenset(name for name in requested if name in names)
    unknown = [name for name in requested if name not in names]
    return selected, unknown


def spoken_name(label: str) -> str:
    """The words used when speaking about ``label`` (``"cell phone"`` -> ``"mobile phone"``)."""
    if label == UNKNOWN_LABEL:
        return "unknown object"
    return SPOKEN_NAMES.get(label, label)


def display_name(label: str) -> str:
    """The name shown on screen (``"cell phone"`` -> ``"Mobile Phone"``, unknown -> ``"Unknown Object"``)."""
    return spoken_name(label).title()


def with_article(name: str) -> str:
    """``"mobile phone"`` -> ``"a mobile phone"``, ``"apple"`` -> ``"an apple"``."""
    return f"an {name}" if name[:1].lower() in "aeiou" else f"a {name}"

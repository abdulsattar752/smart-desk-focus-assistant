"""The everyday-object vocabulary used by the open-vocabulary recognition tier.

An open-vocabulary model does not know "everything": it compares an image with the *text names it is
given* and says which one fits best.  So the app's honest promise is "the names in this list, plus
whatever you add" - never "any object in the world".  Extend the list with ``OPENVOCAB_EXTRA_LABELS``
(comma-separated) in ``.env`` without touching the code.

Names are written the way they are spoken ("mobile phone", "water bottle"), singular, lower case.
Keep names distinct from each other: two near-synonyms ("cup" and "mug") split the model's confidence
between them and make both look uncertain.
"""

from __future__ import annotations

from collections.abc import Iterable

EVERYDAY_OBJECTS: tuple[str, ...] = (
    # Electronics
    "mobile phone", "tablet", "laptop", "smartwatch", "keyboard", "computer mouse", "remote control",
    "game controller", "charger", "charging cable", "power bank", "earphones", "headphones",
    "earbuds case", "usb flash drive", "memory card", "external hard drive", "camera", "webcam",
    "microphone", "speaker", "calculator", "battery", "light bulb", "flashlight", "power adapter",
    # Stationery and office
    "book", "notebook", "pen", "pencil", "marker", "highlighter", "eraser", "ruler", "scissors",
    "stapler", "tape dispenser", "sticky notes", "paper", "folder", "envelope", "paper clip",
    "pencil case", "glue stick", "sharpener",
    # Drinks and kitchen
    "water bottle", "glass", "coffee mug", "paper cup", "tea cup", "soda can", "thermos flask",
    "spoon", "fork", "knife", "plate", "bowl", "bottle opener",
    # Food
    "banana", "apple", "orange", "sandwich", "chocolate bar", "snack bag", "biscuit",
    # Personal items and accessories
    "wallet", "keys", "wristwatch", "eyeglasses", "sunglasses", "credit card", "id card", "coin",
    "banknote", "passport", "business card", "face mask", "hair comb", "hairbrush", "toothbrush",
    "lipstick", "perfume bottle", "hand sanitizer bottle", "tissue box", "handkerchief", "umbrella",
    "backpack", "handbag", "cap", "glove", "ring", "bracelet",
    # Tools and household
    "screwdriver", "hammer", "pliers", "wrench", "tape measure", "lighter", "candle", "matchbox",
    "alarm clock", "key chain", "padlock", "toy car", "teddy bear", "ball", "dice", "playing cards",
    "puzzle cube", "fidget spinner", "flower", "small plant", "vase", "mirror", "cable tie",
)


# The hand, face and arm are always *in the picture*, so the model is also asked about them: a box whose best
# match is one of these is the hand itself and is thrown away.  They are never reported as objects.
NEGATIVE_LABELS: tuple[str, ...] = ("hand", "fingers", "person", "face", "arm")

# Names a camera cannot reliably tell apart.  If the best name has a close rival in its own group the answer
# is still given, but as a guess ("this appears to be ..."), never as a sure name.
SIMILAR_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"glass", "coffee mug", "paper cup", "tea cup"}),
    frozenset({"charger", "charging cable", "power adapter", "power bank"}),
    frozenset({"earphones", "earbuds case", "headphones"}),
    frozenset({"pen", "pencil", "marker", "highlighter"}),
    frozenset({"book", "notebook", "paper", "folder"}),
    frozenset({"water bottle", "thermos flask"}),
    frozenset({"keys", "key chain"}),
    frozenset({"credit card", "id card", "business card"}),
    frozenset({"spoon", "fork", "knife"}),
    frozenset({"sunglasses", "eyeglasses"}),
    frozenset({"wristwatch", "smartwatch"}),
    frozenset({"mobile phone", "tablet"}),
)


def group_ids(labels: Iterable[str]) -> list[int]:
    """One integer per label; labels in the same :data:`SIMILAR_GROUPS` entry share an id."""
    lookup = {name: index for index, group in enumerate(SIMILAR_GROUPS) for name in group}
    base = len(SIMILAR_GROUPS)
    ids: list[int] = []
    for position, label in enumerate(labels):
        ids.append(lookup.get(label, base + position))
    return ids


def clean_names(names: Iterable[str]) -> tuple[str, ...]:
    """Lower-case, strip, drop empties and duplicates; keep the first occurrence's order."""
    seen: dict[str, None] = {}
    for name in names:
        text = " ".join(str(name).lower().split())
        if text:
            seen.setdefault(text, None)
    return tuple(seen)


def build_vocabulary(extra: str = "", *, base: Iterable[str] = EVERYDAY_OBJECTS) -> tuple[str, ...]:
    """The base list plus the user's comma-separated extra labels (duplicates removed)."""
    extras = [part for part in extra.split(",")] if extra else []
    return clean_names([*base, *extras])


def prompt_for(name: str) -> str:
    """The sentence a vision-language model compares with the image for this name."""
    return f"a photo of a {name}"

"""Is this object in the person's hand?  Pure geometry on hand landmarks and a YOLO box.

A camera image is flat, so "holding" can only ever be *estimated*.  The estimate here
is deliberately conservative and uses evidence that can be explained in one sentence:

* **Fingertips inside the object's box.**  Holding something puts the fingertips on it
  (or just behind it, but still inside its outline in the image).  The more fingertips
  fall inside the box, the stronger the evidence.
* **Hand-box / object-box overlap.**  How much of the smaller of the two boxes is covered
  by the other.
* **Gap.**  The distance between the two boxes, relative to the size of the hand.
* **Size sanity.**  An object much larger than the hand (keyboard, laptop) is not
  "held" just because a hand rests in front of it.

Result levels:

``HELD``  enough fingertips inside a hand-sized object  -> "You are holding a ..."
``NEAR``  touching or close to the hand, but not enough evidence of holding
          -> "I detected a ... near your hand"
``NONE``  no spatial relationship                       -> "I detected a ..."

This is not a grasp detector: a phone on a desk with a hand hovering above it can read as
``NEAR`` or occasionally ``HELD``.  The temporal confirmation in ``core/recognition.py``
removes most one-frame flukes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from src.detection.hand_tracking import HandLandmarks
from src.detection.yolo_backend import ObjectBox

# Objects whose longer side exceeds this multiple of the hand size cannot be "held".
MAX_HELD_SIZE_RATIO = 2.2
# Fingertip test: grow the object's box a little, because the box edge is not pixel-exact.
FINGERTIP_BOX_PAD = 0.08  # fraction of the box's shorter side


class Association(str, Enum):
    """How a hand and an object relate in the image."""

    NONE = "none"
    NEAR = "near"
    HELD = "held"


_RANK = {Association.NONE: 0, Association.NEAR: 1, Association.HELD: 2}


def rank(level: Association) -> int:
    """Sort key: ``NONE`` < ``NEAR`` < ``HELD``."""
    return _RANK[level]


@dataclass(frozen=True)
class AssociationResult:
    """The evidence and the verdict for one hand/object pair.

    Attributes:
        level: The verdict.
        fingertips_inside: How many of the five fingertips lie inside the (padded) object box.
        palm_inside: Whether the palm centre is inside the object box.
        overlap: Intersection area divided by the smaller of the two box areas (0..1).
        gap: Distance between the boxes in units of hand size (0 when they touch or overlap).
        size_ratio: Object size divided by hand size.
    """

    level: Association = Association.NONE
    fingertips_inside: int = 0
    palm_inside: bool = False
    overlap: float = 0.0
    gap: float = math.inf
    size_ratio: float = 0.0

    @property
    def evidence(self) -> str:
        """One short sentence describing why (shown in the dashboard)."""
        if self.level is Association.NONE:
            return "no hand near the object"
        parts = [f"{self.fingertips_inside} fingertip{'s' if self.fingertips_inside != 1 else ''} on the object"]
        parts.append(f"hand overlaps {self.overlap:.0%}" if self.overlap > 0 else f"{self.gap:.1f}x hand-size away")
        if self.size_ratio > MAX_HELD_SIZE_RATIO and self.fingertips_inside:
            parts.append("object is much larger than the hand")
        return ", ".join(parts)


def associate(
    hand: HandLandmarks,
    box: ObjectBox,
    *,
    held_min_fingertips: int = 2,
    near_margin: float = 0.35,
) -> AssociationResult:
    """Judge how one hand relates to one object box.

    Args:
        hand: Landmarks of the hand (pixel coordinates are derived from the frame size).
        box: The YOLO detection.
        held_min_fingertips: Fingertips that must be inside the object to count as holding.
        near_margin: Boxes closer than this many hand sizes count as "near".
    """
    if box.width <= 0 or box.height <= 0:
        return AssociationResult()

    hx1, hy1, hx2, hy2 = hand.bounding_box
    hand_size = hand.size
    size_ratio = max(box.width, box.height) / hand_size

    # Fingertips inside the (slightly grown) object box.
    pad = FINGERTIP_BOX_PAD * min(box.width, box.height)
    tips = hand.fingertips
    inside = (
        (tips[:, 0] >= box.x1 - pad) & (tips[:, 0] <= box.x2 + pad)
        & (tips[:, 1] >= box.y1 - pad) & (tips[:, 1] <= box.y2 + pad)
    )
    fingertips_inside = int(inside.sum())

    px, py = hand.palm_center
    palm_inside = box.x1 <= px <= box.x2 and box.y1 <= py <= box.y2

    # Box-to-box relationship.
    inter_w = min(hx2, box.x2) - max(hx1, box.x1)
    inter_h = min(hy2, box.y2) - max(hy1, box.y1)
    inter = max(0.0, inter_w) * max(0.0, inter_h)
    smaller = max(1.0, min((hx2 - hx1) * (hy2 - hy1), box.area))
    overlap = min(1.0, inter / smaller)
    dx = max(hx1 - box.x2, box.x1 - hx2, 0.0)
    dy = max(hy1 - box.y2, box.y1 - hy2, 0.0)
    gap = math.hypot(dx, dy) / hand_size

    if fingertips_inside >= held_min_fingertips and size_ratio <= MAX_HELD_SIZE_RATIO:
        level = Association.HELD
    elif overlap > 0.0 or gap <= near_margin:
        level = Association.NEAR
    else:
        level = Association.NONE

    return AssociationResult(
        level=level,
        fingertips_inside=fingertips_inside,
        palm_inside=palm_inside,
        overlap=overlap,
        gap=gap,
        size_ratio=size_ratio,
    )


def best_association(
    hands: Sequence[HandLandmarks],
    box: ObjectBox,
    *,
    held_min_fingertips: int = 2,
    near_margin: float = 0.35,
) -> AssociationResult:
    """The strongest association between ``box`` and any visible hand (``NONE`` if there are no hands)."""
    best = AssociationResult()
    for hand in hands:
        result = associate(hand, box, held_min_fingertips=held_min_fingertips, near_margin=near_margin)
        if (rank(result.level), result.fingertips_inside, result.overlap) > (rank(best.level), best.fingertips_inside, best.overlap):
            best = result
    return best

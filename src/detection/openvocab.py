"""Open-vocabulary recognition: pure logic (no torch, no transformers, no processes).

An open-vocabulary detector is given a list of *names* and a picture, and scores how well each name
fits each region.  Three things in this module keep that honest:

* :func:`select_hits` turns the raw scores into a few boxes.  A box whose best match is the hand itself
  ("hand", "fingers", ...) is thrown away.  A name must also **lead its runner-up** by a margin, because
  the scores are not probabilities (a mouse can score 0.64 as "mobile phone").  Names in the same
  similarity group ("book" / "notebook") do not count against each other, but a close rival inside the
  group marks the answer as ambiguous so it is spoken as a guess.
* :func:`hand_region` chooses the picture that is sent to the model: the area around the hand(s), so
  a small object is large in the model's input and background objects are mostly cropped away.
* :class:`Hit` carries everything the recogniser needs, in coordinates relative to that crop.

The model itself runs in a separate process (see ``openvocab_client.py`` / ``openvocab_server.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from src.detection.vocabulary import NEGATIVE_LABELS, build_vocabulary, group_ids

if TYPE_CHECKING:  # the model process must not import MediaPipe just to type-annotate a hand
    from src.detection.hand_tracking import HandLandmarks


@dataclass(frozen=True)
class Hit:
    """One region the model matched to a name.

    Attributes:
        label: The best-matching name from the vocabulary.
        score: Its score (0..1, *not* a calibrated probability).
        box: ``(x1, y1, x2, y2)`` as fractions (0..1) of the picture that was analysed.
        runner_up: The best name from a *different* similarity group (``""`` if there is none).
        runner_up_score: Its score.
        ambiguous: A name in the same similarity group scored almost as high ("book" vs "notebook").
    """

    label: str
    score: float
    box: tuple[float, float, float, float]
    runner_up: str = ""
    runner_up_score: float = 0.0
    ambiguous: bool = False

    @property
    def lead(self) -> float:
        """How far the best name is ahead of the best rival."""
        return self.score - self.runner_up_score

    def is_named(self, name_confidence: float, margin: float) -> bool:
        """True if the name is strong enough *and* clearly ahead of the runner-up."""
        return self.score >= name_confidence and self.lead >= margin


def model_labels(extra: str = "") -> tuple[tuple[str, ...], frozenset[str]]:
    """``(all names sent to the model, the negative ones)``.

    The vocabulary comes first, then the negative names (hand, face, ...).  The negatives are asked about
    on purpose: they absorb boxes that are just the hand, instead of letting a random object name win.
    """
    names = list(build_vocabulary(extra))
    negatives = [name for name in NEGATIVE_LABELS if name not in names]
    return tuple(names + negatives), frozenset(NEGATIVE_LABELS)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def select_hits(
    logits: np.ndarray,
    boxes_cxcywh: np.ndarray,
    labels: Sequence[str],
    negatives: frozenset[str] | set[str] = frozenset(NEGATIVE_LABELS),
    *,
    candidate: float = 0.20,
    margin: float = 0.08,
    max_hits: int = 4,
    nms_iou: float = 0.45,
    min_box: float = 0.03,
    max_box: float = 0.98,
) -> list[Hit]:
    """Pick the few boxes worth reporting from the detector's raw output.

    Args:
        logits: ``(boxes, names)`` raw scores; the sigmoid is applied here.
        boxes_cxcywh: ``(boxes, 4)`` centre-x, centre-y, width, height as fractions of the picture.
        labels: The names, in the column order of ``logits``.
        negatives: Names that are not objects (hand, face ...): a box won by one of them is dropped.
        candidate: Boxes whose best score is below this are ignored.
        margin: A close rival inside the same similarity group within this distance marks the hit ambiguous.
        max_hits: At most this many boxes are returned, best first.
        nms_iou: Overlapping boxes (IoU above this) keep only the best-scoring one.
        min_box / max_box: Ignore specks (smaller than ``min_box`` of the picture on a side) and boxes that
            cover the whole picture (larger than ``max_box`` on both sides): neither is a useful object box.

    Returns:
        Hits sorted by score, best first.  Naming them is the caller's decision (:meth:`Hit.is_named`).
    """
    logits = np.asarray(logits, dtype=np.float32)
    boxes = np.asarray(boxes_cxcywh, dtype=np.float32)
    if logits.ndim != 2 or logits.shape[1] != len(labels) or boxes.shape != (logits.shape[0], 4):
        raise ValueError("logits must be (boxes, names) and boxes must be (boxes, 4)")
    if logits.shape[0] == 0:
        return []

    scores = _sigmoid(logits)
    top_index = scores.argmax(axis=1)
    top_score = scores[np.arange(scores.shape[0]), top_index]
    is_negative = np.array([label in negatives for label in labels])
    groups = np.array(group_ids(labels))

    kept: list[Hit] = []
    for i in np.argsort(-top_score):
        if top_score[i] < candidate or len(kept) >= max_hits:
            break
        best = int(top_index[i])
        if is_negative[best]:
            continue  # the best explanation for this region is "a hand": not an object
        cx, cy, w, h = (float(v) for v in boxes[i])
        x1, y1, x2, y2 = max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(1.0, cx + w / 2), min(1.0, cy + h / 2)
        if x2 - x1 < min_box or y2 - y1 < min_box or (x2 - x1 > max_box and y2 - y1 > max_box):
            continue
        box = (x1, y1, x2, y2)
        if any(_iou(box, hit.box) > nms_iou for hit in kept):
            continue

        row = np.where(is_negative, -1.0, scores[i])
        same_group = groups == groups[best]
        rivals_other = np.where(same_group, -1.0, row)
        rival = int(rivals_other.argmax())
        rival_score = max(0.0, float(rivals_other[rival]))
        rivals_same = np.where(same_group, row, -1.0)
        rivals_same[best] = -1.0
        ambiguous = bool(rivals_same.max() >= top_score[i] - margin)
        kept.append(
            Hit(
                label=labels[best],
                score=float(top_score[i]),
                box=box,
                runner_up=labels[rival] if rival_score > 0 else "",
                runner_up_score=rival_score,
                ambiguous=ambiguous,
            )
        )
    return kept


def hand_region(
    hands: Sequence[HandLandmarks],
    frame_width: int,
    frame_height: int,
    padding: float = 0.6,
    min_side: int = 160,
) -> tuple[int, int, int, int] | None:
    """The part of the frame to analyse: every visible hand plus ``padding`` x the hand's size on each side.

    Returns ``(x1, y1, x2, y2)`` in pixels, or ``None`` when no hand is visible.  A tiny region is grown
    (up to the frame) so the model always gets a usable picture.
    """
    if not hands:
        return None
    x1 = min(h.bounding_box[0] for h in hands)
    y1 = min(h.bounding_box[1] for h in hands)
    x2 = max(h.bounding_box[2] for h in hands)
    y2 = max(h.bounding_box[3] for h in hands)
    pad = padding * max(h.size for h in hands)
    x1, y1, x2, y2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad

    for low, high in ((0, 2), (1, 3)):
        bounds = [x1, y1, x2, y2]
        if bounds[high] - bounds[low] < min_side:
            centre = (bounds[low] + bounds[high]) / 2
            bounds[low], bounds[high] = centre - min_side / 2, centre + min_side / 2
        x1, y1, x2, y2 = bounds
    left, top = int(max(0, np.floor(x1))), int(max(0, np.floor(y1)))
    right, bottom = int(min(frame_width, np.ceil(x2))), int(min(frame_height, np.ceil(y2)))
    if right - left < 2 or bottom - top < 2:
        return None
    return left, top, right, bottom


def hit_to_frame_box(hit: Hit, region: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Convert a hit's relative box into frame pixels using the crop ``region`` it was found in."""
    left, top, right, bottom = region
    width, height = right - left, bottom - top
    return (
        int(round(left + hit.box[0] * width)),
        int(round(top + hit.box[1] * height)),
        int(round(left + hit.box[2] * width)),
        int(round(top + hit.box[3] * height)),
    )

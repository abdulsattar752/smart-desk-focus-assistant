"""Open-vocabulary selection logic: raw model scores -> a few honest boxes (no model is loaded)."""

from __future__ import annotations

import numpy as np
import pytest

from src.detection.openvocab import Hit, hand_region, hit_to_frame_box, model_labels, select_hits
from src.detection.vocabulary import EVERYDAY_OBJECTS, NEGATIVE_LABELS, build_vocabulary, group_ids
from tests.helpers import make_hand

LABELS = ("bottle", "mobile phone", "computer mouse", "book", "notebook", "hand", "fingers")
NEGATIVES = frozenset({"hand", "fingers"})


def logit(probability: float) -> float:
    return float(np.log(probability / (1.0 - probability)))


def scene(rows: list[dict[str, float]], boxes: list[tuple[float, float, float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Logits for ``rows`` (label -> probability per box; unspecified labels get 0.02) and their cxcywh boxes."""
    logits = np.full((len(rows), len(LABELS)), logit(0.02), dtype=np.float32)
    for r, row in enumerate(rows):
        for name, probability in row.items():
            logits[r, LABELS.index(name)] = logit(probability)
    return logits, np.array(boxes, dtype=np.float32)


CENTER = (0.5, 0.5, 0.4, 0.5)


class TestSelectHits:
    def test_a_clear_winner_is_named(self) -> None:
        logits, boxes = scene([{"bottle": 0.80, "mobile phone": 0.20}], [CENTER])
        (hit,) = select_hits(logits, boxes, LABELS, NEGATIVES)
        assert hit.label == "bottle" and hit.score == pytest.approx(0.80, abs=1e-3)
        assert hit.runner_up == "mobile phone" and hit.lead == pytest.approx(0.60, abs=1e-3)
        assert hit.is_named(0.45, 0.08) and not hit.ambiguous
        assert hit.box == pytest.approx((0.3, 0.25, 0.7, 0.75))

    def test_a_close_rival_from_another_group_means_the_name_is_not_trusted(self) -> None:
        """The real failure seen in testing: a mouse scored 0.64 as 'mobile phone' and 0.59 as 'computer mouse'."""
        logits, boxes = scene([{"mobile phone": 0.64, "computer mouse": 0.59}], [CENTER])
        (hit,) = select_hits(logits, boxes, LABELS, NEGATIVES)
        assert hit.label == "mobile phone" and hit.runner_up == "computer mouse"
        assert not hit.is_named(0.45, 0.08), "a 0.05 lead is not enough to put a name on it"
        assert hit.is_named(0.45, 0.04), "with a smaller margin it would have been (the margin is the safeguard)"

    def test_a_weak_best_score_is_not_a_name_even_with_a_big_lead(self) -> None:
        logits, boxes = scene([{"bottle": 0.30}], [CENTER])
        (hit,) = select_hits(logits, boxes, LABELS, NEGATIVES, candidate=0.2)
        assert not hit.is_named(0.45, 0.08)

    def test_a_close_rival_in_the_same_group_is_a_guess_not_a_refusal(self) -> None:
        logits, boxes = scene([{"book": 0.70, "notebook": 0.66}], [CENTER])
        (hit,) = select_hits(logits, boxes, LABELS, NEGATIVES)
        assert hit.label == "book" and hit.ambiguous
        assert hit.is_named(0.45, 0.08), "book and notebook are the same group, so they do not veto each other"

    def test_a_clear_lead_inside_a_group_is_not_ambiguous(self) -> None:
        logits, boxes = scene([{"book": 0.80, "notebook": 0.30}], [CENTER])
        assert not select_hits(logits, boxes, LABELS, NEGATIVES)[0].ambiguous

    def test_a_region_that_is_just_the_hand_is_dropped(self) -> None:
        logits, boxes = scene([{"hand": 0.90, "bottle": 0.40}], [CENTER])
        assert select_hits(logits, boxes, LABELS, NEGATIVES) == []

    def test_the_hand_never_counts_as_a_rival_of_the_object(self) -> None:
        logits, boxes = scene([{"bottle": 0.60, "hand": 0.55}], [CENTER])
        (hit,) = select_hits(logits, boxes, LABELS, NEGATIVES)
        assert hit.label == "bottle" and hit.runner_up != "hand" and hit.is_named(0.45, 0.08)

    def test_scores_below_the_candidate_threshold_are_ignored(self) -> None:
        logits, boxes = scene([{"bottle": 0.15}], [CENTER])
        assert select_hits(logits, boxes, LABELS, NEGATIVES, candidate=0.2) == []

    def test_overlapping_boxes_keep_only_the_best_one(self) -> None:
        logits, boxes = scene(
            [{"bottle": 0.70}, {"bottle": 0.80}, {"book": 0.60}],
            [(0.5, 0.5, 0.4, 0.5), (0.52, 0.5, 0.4, 0.5), (0.15, 0.2, 0.2, 0.2)],
        )
        hits = select_hits(logits, boxes, LABELS, NEGATIVES)
        assert [h.label for h in hits] == ["bottle", "book"]
        assert hits[0].score == pytest.approx(0.80, abs=1e-3)

    def test_at_most_max_hits_are_returned_best_first(self) -> None:
        rows = [{"bottle": 0.5 + 0.05 * i} for i in range(5)]
        boxes = [(0.1 + 0.2 * i, 0.5, 0.15, 0.15) for i in range(5)]
        logits, boxes_array = scene(rows, boxes)
        hits = select_hits(logits, boxes_array, LABELS, NEGATIVES, max_hits=3)
        assert len(hits) == 3 and [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)

    @pytest.mark.parametrize(
        "box",
        [(0.5, 0.5, 0.01, 0.01), (0.5, 0.5, 1.0, 1.0)],
        ids=["a speck", "the whole picture"],
    )
    def test_useless_boxes_are_ignored(self, box: tuple) -> None:
        logits, boxes = scene([{"bottle": 0.9}], [box])
        assert select_hits(logits, boxes, LABELS, NEGATIVES) == []

    def test_boxes_are_clipped_to_the_picture(self) -> None:
        logits, boxes = scene([{"bottle": 0.9}], [(0.95, 0.5, 0.3, 0.4)])
        (hit,) = select_hits(logits, boxes, LABELS, NEGATIVES)
        assert hit.box[2] == 1.0 and 0.0 <= hit.box[0] < hit.box[2]

    def test_no_boxes_means_no_hits(self) -> None:
        assert select_hits(np.zeros((0, len(LABELS))), np.zeros((0, 4)), LABELS, NEGATIVES) == []

    def test_mismatched_shapes_are_rejected(self) -> None:
        with pytest.raises(ValueError):
            select_hits(np.zeros((2, 3)), np.zeros((2, 4)), LABELS, NEGATIVES)
        with pytest.raises(ValueError):
            select_hits(np.zeros((2, len(LABELS))), np.zeros((3, 4)), LABELS, NEGATIVES)

    def test_a_huge_logit_does_not_overflow(self) -> None:
        logits, boxes = scene([{"bottle": 0.9}], [CENTER])
        logits[0, 0] = 1e6
        assert select_hits(logits, boxes, LABELS, NEGATIVES)[0].score == pytest.approx(1.0)


class TestHandRegion:
    def test_no_hand_means_no_region(self) -> None:
        assert hand_region((), 640, 480) is None

    def test_the_region_is_the_hand_plus_padding_on_every_side(self) -> None:
        hand = make_hand(center=(320, 240), size=100)
        x1, y1, x2, y2 = hand.bounding_box
        left, top, right, bottom = hand_region((hand,), 640, 480, padding=0.5, min_side=10)
        assert left == int(np.floor(x1 - 50)) and right == int(np.ceil(x2 + 50))
        assert top == int(np.floor(y1 - 50)) and bottom == int(np.ceil(y2 + 50))

    def test_the_region_stays_inside_the_frame(self) -> None:
        hand = make_hand(center=(20, 20), size=120)
        left, top, right, bottom = hand_region((hand,), 640, 480, padding=1.0)
        assert left == 0 and top == 0 and right <= 640 and bottom <= 480

    def test_a_tiny_hand_still_gives_a_usable_picture(self) -> None:
        hand = make_hand(center=(320, 240), size=20)
        left, top, right, bottom = hand_region((hand,), 640, 480, padding=0.0, min_side=160)
        assert right - left >= 160 and bottom - top >= 160

    def test_two_hands_share_one_region(self) -> None:
        a, b = make_hand(center=(150, 240), size=100), make_hand(center=(500, 240), size=100)
        left, _, right, _ = hand_region((a, b), 640, 480, padding=0.2)
        assert left < 150 - 50 and right > 500 + 40

    def test_hits_convert_back_to_frame_pixels(self) -> None:
        hit = Hit("bottle", 0.8, (0.25, 0.5, 0.75, 1.0))
        assert hit_to_frame_box(hit, (100, 50, 300, 250)) == (150, 150, 250, 250)


class TestLabels:
    def test_the_hand_and_face_are_asked_about_but_never_reported(self) -> None:
        labels, negatives = model_labels()
        assert labels[: len(EVERYDAY_OBJECTS)] == build_vocabulary()
        assert negatives == frozenset(NEGATIVE_LABELS) and set(NEGATIVE_LABELS) <= set(labels)

    def test_extra_labels_extend_the_vocabulary_without_duplicates(self) -> None:
        labels, _ = model_labels("Stapler,  lanyard , BOOK")
        assert "lanyard" in labels and labels.count("book") == 1 and labels.count("stapler") == 1

    def test_similar_names_share_a_group_and_other_names_do_not(self) -> None:
        ids = dict(zip(("book", "notebook", "pen", "glass", "coffee mug"), group_ids(("book", "notebook", "pen", "glass", "coffee mug"))))
        assert ids["book"] == ids["notebook"] and ids["glass"] == ids["coffee mug"]
        assert len({ids["book"], ids["pen"], ids["glass"]}) == 3

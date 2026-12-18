"""Hand/object association: the geometry behind "You are holding a ...".

These are logic tests with hand landmarks whose positions are chosen exactly, so each rule can be
checked in isolation.  They say nothing about how well MediaPipe or YOLO perform on a real camera;
that is covered by the guided webcam test (tests/manual/guided_webcam_test.py).
"""

from __future__ import annotations

import pytest

from src.detection.hand_object import Association, associate, best_association
from src.detection.hand_tracking import FINGERTIP_INDICES
from src.detection.yolo_backend import ObjectBox
from tests.helpers import make_hand

HAND = make_hand(center=(320, 240), size=100)  # box x 270..350, y 190..290


def box(x1: int, y1: int, x2: int, y2: int, name: str = "cell phone", conf: float = 0.8) -> ObjectBox:
    return ObjectBox(x1, y1, x2, y2, conf, 67, name)


class TestHeld:
    def test_fingertips_inside_a_hand_sized_object_is_held(self) -> None:
        phone = box(260, 180, 360, 300)  # covers the whole hand, about hand-sized
        result = associate(HAND, phone)
        assert result.level is Association.HELD
        assert result.fingertips_inside == 5
        assert result.palm_inside

    def test_two_fingertips_are_enough_but_one_is_not(self) -> None:
        # Object only covers the thumb tip (4) and the index tip (8): two fingertips.
        thumb, index = HAND.pixel_xy[4], HAND.pixel_xy[8]
        two = box(int(thumb[0]) - 5, int(index[1]) - 5, int(index[0]) + 5, int(thumb[1]) + 5)
        assert associate(HAND, two).fingertips_inside == 2
        assert associate(HAND, two).level is Association.HELD

        # Only the index finger tip is inside.
        one = box(int(index[0]) - 5, int(index[1]) - 5, int(index[0]) + 5, int(index[1]) + 5)
        result = associate(HAND, one)
        assert result.fingertips_inside == 1
        assert result.level is not Association.HELD

    def test_held_min_fingertips_is_configurable(self) -> None:
        index = HAND.pixel_xy[8]
        one = box(int(index[0]) - 5, int(index[1]) - 5, int(index[0]) + 5, int(index[1]) + 5)
        assert associate(HAND, one, held_min_fingertips=1).level is Association.HELD

    def test_object_much_larger_than_the_hand_is_never_held(self) -> None:
        # A hand resting in front of a keyboard: every fingertip is inside the keyboard's box.
        keyboard = box(100, 150, 560, 330, "keyboard")
        result = associate(HAND, keyboard)
        assert result.fingertips_inside == 5
        assert result.size_ratio > 2.2
        assert result.level is Association.NEAR  # related to the hand, but not "held"
        assert "much larger" in result.evidence


class TestNearAndNone:
    def test_object_beside_the_hand_is_near(self) -> None:
        # To the right of the hand, clear of the 8 % fingertip padding, so no fingertip is inside.
        cup = box(365, 190, 450, 290, "cup")
        result = associate(HAND, cup)
        assert result.fingertips_inside == 0
        assert result.level is Association.NEAR

    def test_a_box_edge_just_inside_the_padding_counts_a_fingertip_but_still_is_not_held(self) -> None:
        cup = box(352, 190, 440, 290, "cup")  # the padded box reaches the little finger's tip only
        result = associate(HAND, cup)
        assert result.fingertips_inside == 1
        assert result.level is Association.NEAR

    def test_close_but_separate_is_near_within_the_margin(self) -> None:
        cup = box(370, 190, 450, 290, "cup")  # 20 px gap = 0.2 hand sizes
        assert associate(HAND, cup, near_margin=0.35).level is Association.NEAR
        assert associate(HAND, cup, near_margin=0.1).level is Association.NONE

    def test_far_away_object_has_no_association(self) -> None:
        book = box(500, 50, 620, 150, "book")
        result = associate(HAND, book)
        assert result.level is Association.NONE
        assert result.gap > 1.0
        assert result.evidence == "no hand near the object"

    def test_degenerate_box_is_ignored(self) -> None:
        assert associate(HAND, box(10, 10, 10, 50)).level is Association.NONE


class TestSeveralHands:
    def test_no_hands_means_none(self) -> None:
        assert best_association([], box(0, 0, 100, 100)).level is Association.NONE

    def test_the_stronger_hand_wins(self) -> None:
        far_hand = make_hand(center=(100, 100), size=60)
        holding_hand = make_hand(center=(420, 300), size=100)
        bottle = box(360, 240, 480, 360, "bottle")
        assert best_association([far_hand, holding_hand], bottle).level is Association.HELD
        assert best_association([holding_hand, far_hand], bottle).level is Association.HELD  # order does not matter

    def test_fingertip_indices_are_the_five_tips(self) -> None:
        assert FINGERTIP_INDICES == (4, 8, 12, 16, 20)


@pytest.mark.parametrize("size", [40, 100, 220])
def test_the_rules_scale_with_the_size_of_the_hand(size: int) -> None:
    """The same arrangement, scaled, gives the same verdict (a hand nearer to the camera is bigger)."""
    hand = make_hand(center=(320, 240), size=size)
    half = size * 0.7
    phone = box(int(320 - half), int(240 - half), int(320 + half), int(240 + half))
    assert associate(hand, phone).level is Association.HELD
    away = box(int(320 + 3 * size), 240, int(320 + 4 * size), int(240 + size))
    assert associate(hand, away).level is Association.NONE

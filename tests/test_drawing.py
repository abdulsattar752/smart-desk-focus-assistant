"""Overlay drawing for hands and recognised objects (real OpenCV rendering on synthetic frames)."""

from __future__ import annotations

import numpy as np
import pytest

from src.core.recognition import HandsStatus, RecognitionStatus, RecognizedObject
from src.detection.hand_object import Association
from src.detection.object_catalog import UNKNOWN_LABEL
from src.utils.drawing import AMBER, GRAY, GREEN, SKY, draw_hands, draw_objects
from tests.helpers import make_hand


def blank() -> np.ndarray:
    return np.zeros((480, 640, 3), dtype=np.uint8)


def obj(
    label: str = "cup",
    association: Association = Association.NONE,
    confirmed: bool = True,
    box: tuple[int, int, int, int] = (200, 150, 300, 250),
    confidence: float = 0.8,
) -> RecognizedObject:
    return RecognizedObject(label, confidence, box, association, "", confirmed=confirmed)


def status(*confirmed: RecognizedObject, candidates: tuple[RecognizedObject, ...] = ()) -> RecognitionStatus:
    return RecognitionStatus(objects_enabled=True, objects=tuple(confirmed), candidates=candidates)


def top_edge_color(frame: np.ndarray) -> tuple[int, int, int]:
    """Colour of the box edge for ``obj()`` (padded by 3 px, so the top edge is at y=147)."""
    return tuple(int(v) for v in frame[147, 250])


class TestObjectBoxes:
    @pytest.mark.parametrize(
        "association, color",
        [(Association.HELD, GREEN), (Association.NEAR, AMBER), (Association.NONE, SKY)],
    )
    def test_the_box_colour_tells_how_the_object_relates_to_the_hand(self, association: Association, color: tuple) -> None:
        frame = draw_objects(blank(), status(obj(association=association)))
        assert top_edge_color(frame) == color

    def test_unknown_and_unconfirmed_objects_are_gray(self) -> None:
        unknown = draw_objects(blank(), status(obj(UNKNOWN_LABEL, Association.HELD)))
        assert top_edge_color(unknown) == GRAY
        candidate = draw_objects(blank(), status(candidates=(obj(confirmed=False),)))
        assert top_edge_color(candidate) == GRAY

    def test_nothing_is_drawn_without_objects(self) -> None:
        assert not draw_objects(blank(), RecognitionStatus()).any()

    def test_the_label_is_drawn_below_the_box(self) -> None:
        frame = draw_objects(blank(), status(obj(association=Association.HELD)))
        below = frame[255:280, 195:420]  # where "Cup 80% - holding" goes
        above = frame[100:140, 195:420]
        assert below.any() and not above.any()

    def test_an_object_at_the_bottom_edge_still_gets_a_readable_label_inside_the_frame(self) -> None:
        frame = draw_objects(blank(), status(obj(box=(200, 400, 300, 478))))
        assert frame[440:478, 190:420].any()  # label moved inside the box instead of falling off the frame

    def test_an_object_partly_outside_the_frame_does_not_crash(self) -> None:
        draw_objects(blank(), status(obj(box=(-40, -30, 120, 90)), obj("book", box=(600, 440, 700, 520))))


class TestHands:
    def test_each_hand_draws_a_skeleton_and_bigger_fingertip_dots(self) -> None:
        hand = make_hand(center=(320, 240), size=160)
        frame = draw_hands(blank(), HandsStatus(enabled=True, hands=(hand,)))
        assert frame.any()
        tip_x, tip_y = (int(v) for v in hand.fingertips[1])
        assert tuple(int(v) for v in frame[tip_y, tip_x]) == (245, 245, 245)  # fingertip dot is white
        nothing_far_away = frame[:60, :60]
        assert not nothing_far_away.any()

    def test_two_hands_are_both_drawn(self) -> None:
        left, right = make_hand(center=(150, 240), size=120), make_hand(center=(500, 240), size=120)
        frame = draw_hands(blank(), HandsStatus(enabled=True, hands=(left, right)))
        assert frame[:, :320].any() and frame[:, 320:].any()

    def test_no_hands_draws_nothing(self) -> None:
        assert not draw_hands(blank(), HandsStatus(enabled=True)).any()
        assert not draw_hands(blank(), HandsStatus(enabled=False)).any()

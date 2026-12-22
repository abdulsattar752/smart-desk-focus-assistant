"""Overlay drawing for hands and recognised objects (real OpenCV rendering on synthetic frames)."""

from __future__ import annotations

import numpy as np
import pytest

from src.core.focus_engine import FocusState
from src.core.recognition import HandsStatus, RecognitionStatus, RecognizedObject
from src.detection.hand_object import Association
from src.detection.object_catalog import UNKNOWN_LABEL
from src.utils.config import PROJECT_ROOT
from src.utils.drawing import (
    AMBER,
    GRAY,
    GREEN,
    ORANGE,
    RED,
    SKY,
    STATE_COLORS,
    VIOLET,
    _object_label,
    draw_hands,
    draw_objects,
    draw_status_banner,
    draw_viewfinder,
    frame_scale,
)
from tests import dashboard_fakes as fakes
from tests.helpers import make_hand


def blank() -> np.ndarray:
    return np.zeros((480, 640, 3), dtype=np.uint8)


def obj(
    label: str = "cup",
    association: Association = Association.NONE,
    confirmed: bool = True,
    box: tuple[int, int, int, int] = (200, 150, 300, 250),
    confidence: float = 0.8,
    uncertain: bool = False,
) -> RecognizedObject:
    return RecognizedObject(label, confidence, box, association, "", confirmed=confirmed, uncertain=uncertain)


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

    def test_unknown_objects_have_their_own_colour_and_unconfirmed_ones_are_gray(self) -> None:
        unknown = draw_objects(blank(), status(obj(UNKNOWN_LABEL, Association.HELD)))
        assert top_edge_color(unknown) == VIOLET
        candidate = draw_objects(blank(), status(candidates=(obj(confirmed=False),)))
        assert top_edge_color(candidate) == GRAY
        assert VIOLET not in (GRAY, GREEN, AMBER, SKY)

    def test_nothing_is_drawn_without_objects(self) -> None:
        assert not draw_objects(blank(), RecognitionStatus()).any()

    def test_the_label_is_drawn_below_the_box(self) -> None:
        frame = draw_objects(blank(), status(obj(association=Association.HELD)))
        below = frame[255:280, 195:420]  # where "Cup 80% - holding" goes
        above = frame[100:140, 195:420]
        assert below.any() and not above.any()

    def test_the_name_sits_on_a_solid_chip_in_the_colour_of_the_box(self) -> None:
        frame = draw_objects(blank(), status(obj(association=Association.HELD)))
        chip = frame[255:277, 200:290].reshape(-1, 3)
        assert (chip == GREEN).all(axis=1).mean() > 0.4  # mostly solid fill, with the dark name drawn on it
        assert (chip == (0, 0, 0)).all(axis=1).any()

    def test_an_object_at_the_bottom_edge_gets_its_chip_above_the_box_not_off_the_frame(self) -> None:
        frame = draw_objects(blank(), status(obj(box=(200, 400, 300, 478))))
        assert frame[360:396, 195:300].any()  # no room below the box, so the chip moves above it
        assert not frame[396 + 6 :, 330:].any()

    def test_a_tall_object_that_fills_the_frame_keeps_its_chip_inside_the_frame(self) -> None:
        frame = draw_objects(blank(), status(obj(box=(0, 0, 639, 479))))
        assert frame.shape == (480, 640, 3) and frame[0:30, 0:200].any()

    def test_an_object_partly_outside_the_frame_does_not_crash(self) -> None:
        draw_objects(blank(), status(obj(box=(-40, -30, 120, 90)), obj("book", box=(600, 440, 700, 520))))


class TestLabels:
    def test_a_confirmed_name_shows_its_confidence_and_the_hand_link(self) -> None:
        assert _object_label(obj("bottle", Association.HELD, confidence=0.87)) == "Bottle 87% - holding"
        assert _object_label(obj("book", Association.NEAR, confidence=0.61)) == "Book 61% - near hand"
        assert _object_label(obj("cup", Association.NONE, confidence=0.5)) == "Cup 50%"

    def test_a_guess_is_marked_with_a_question_mark_so_it_is_never_read_as_confirmed(self) -> None:
        assert _object_label(obj("cup", Association.HELD, confidence=0.41, uncertain=True)) == "Cup? 41% - holding"

    def test_the_unknown_object_label_has_no_question_mark(self) -> None:
        label = _object_label(obj(UNKNOWN_LABEL, Association.HELD, confidence=0.3, uncertain=True))
        assert label.startswith("Unknown Object 30%") and "?" not in label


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


# --------------------------------------------------------------------------- #
# The hacker-terminal look of the video: theme colours and viewfinder corners
# --------------------------------------------------------------------------- #
def theme_bgr(name: str) -> tuple[int, int, int]:
    """A ``#rrggbb`` colour from ``.streamlit/config.toml`` as the BGR tuple OpenCV draws with."""
    tomllib = pytest.importorskip("tomllib", reason="needs Python 3.11+")
    config = tomllib.loads((PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    value = config["theme"][name].lstrip("#")
    red, green, blue = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return (blue, green, red)


class TestPaletteMatchesThePage:
    @pytest.mark.parametrize(
        "colour, theme_key",
        [
            (GREEN, "greenColor"),
            (RED, "redColor"),
            (AMBER, "yellowColor"),
            (ORANGE, "orangeColor"),
            (GRAY, "grayColor"),
            (SKY, "blueColor"),
            (VIOLET, "violetColor"),
        ],
    )
    def test_each_overlay_colour_is_the_dashboard_theme_colour(self, colour: tuple, theme_key: str) -> None:
        assert colour == theme_bgr(theme_key)

    def test_the_colours_that_carry_meaning_are_all_different(self) -> None:
        meaning = [GREEN, AMBER, ORANGE, RED, GRAY, SKY, VIOLET]
        assert len(set(meaning)) == len(meaning)
        for index, first in enumerate(meaning):
            for second in meaning[index + 1 :]:
                distance = sum((a - b) ** 2 for a, b in zip(first, second, strict=True)) ** 0.5
                assert distance > 40, (first, second)

    def test_each_focus_state_has_its_colour(self) -> None:
        assert STATE_COLORS[FocusState.FOCUSED] == GREEN
        assert STATE_COLORS[FocusState.PHONE_DETECTED] == RED
        assert STATE_COLORS[FocusState.DROWSY] == ORANGE
        assert set(STATE_COLORS) == set(FocusState)


class TestViewfinder:
    @pytest.mark.parametrize("state", list(FocusState))
    def test_the_four_corner_brackets_take_the_colour_of_the_focus_state(self, state: FocusState) -> None:
        frame = draw_status_banner(blank(), fakes.make_snapshot(state))
        colour = STATE_COLORS[state]
        height, width = frame.shape[:2]
        for x, y in ((6, 20), (width - 7, 20), (6, height - 21), (width - 7, height - 21)):  # on the vertical arms
            assert tuple(int(v) for v in frame[y, x]) == colour, (x, y)

    def test_only_the_edge_of_the_picture_is_drawn_on_never_the_middle(self) -> None:
        frame = draw_viewfinder(blank(), GREEN)
        outer = (frame[:, :3], frame[:, -3:], frame[:3, :], frame[-3:, :])
        assert not any(strip.any() for strip in outer)  # the line sits just inside the edge, never clipped by it
        assert not frame[60:-60, 60:-60].any()  # the middle of the picture is left alone
        assert (frame.reshape(-1, 3) == GREEN).all(axis=1).sum() > 100  # but the corners are there

    def test_a_thumbnail_is_left_unframed_instead_of_crashing(self) -> None:
        tiny = np.zeros((30, 40, 3), dtype=np.uint8)
        assert not draw_viewfinder(tiny, GREEN).any()
        draw_status_banner(tiny, fakes.make_snapshot(FocusState.FOCUSED))  # must not raise

    def test_the_status_chip_still_shows_the_state_name_in_the_state_colour(self) -> None:
        frame = draw_status_banner(blank(), fakes.make_snapshot(FocusState.PHONE_DETECTED))
        chip = frame[12:40, 12:60].reshape(-1, 3)
        assert (chip == RED).all(axis=1).mean() > 0.3


# --------------------------------------------------------------------------- #
# HD pictures: everything drawn on the picture grows with it
# --------------------------------------------------------------------------- #
def blank_hd() -> np.ndarray:
    return np.zeros((720, 1280, 3), dtype=np.uint8)


def filled_rows(frame: np.ndarray, color: tuple, column: int) -> int:
    """How many rows of one pixel column have exactly ``color`` (the height of a solid chip)."""
    return int((frame[:, column] == color).all(axis=1).sum())


class TestHdScaling:
    @pytest.mark.parametrize("width, expected", [(160, 1.0), (320, 1.0), (640, 1.0), (1280, 2.0), (1920, 3.0)])
    def test_the_scale_is_one_up_to_640_pixels_then_follows_the_width(self, width: int, expected: float) -> None:
        assert frame_scale(np.zeros((10, width, 3), dtype=np.uint8)) == expected

    def test_a_label_chip_is_twice_as_tall_on_an_hd_picture(self) -> None:
        small = draw_objects(blank(), status(obj(association=Association.HELD)))
        big = draw_objects(blank_hd(), status(obj(association=Association.HELD, box=(400, 300, 600, 500))))
        # count only below the box's bottom edge (253 px, or 506 px at HD) so the box line is not mixed in
        small_height = int((small[258:, 205] == GREEN).all(axis=1).sum())
        big_height = int((big[512:, 405] == GREEN).all(axis=1).sum())
        assert small_height >= 10
        assert 1.7 <= big_height / small_height <= 2.4

    def test_box_lines_and_hand_dots_are_thicker_on_an_hd_picture(self) -> None:
        small = draw_objects(blank(), status(obj(association=Association.HELD)))
        big = draw_objects(blank_hd(), status(obj(association=Association.HELD, box=(400, 300, 600, 500))))
        assert filled_rows(small, GREEN, 250) >= 2
        # the box's top edge is a horizontal run: its thickness is the count of GREEN rows in a column through it
        top_edge_small = int((small[100:180, 250] == GREEN).all(axis=1).sum())
        top_edge_big = int((big[250:350, 500] == GREEN).all(axis=1).sum())
        assert top_edge_big >= 2 * top_edge_small - 1

    def test_the_viewfinder_arms_and_the_status_chip_grow_with_the_picture(self) -> None:
        small = draw_viewfinder(blank(), GREEN)
        big = draw_viewfinder(blank_hd(), GREEN)
        arm_small = int((small[6, :200] == GREEN).all(axis=1).sum())
        arm_big = int((big[12, :400] == GREEN).all(axis=1).sum())
        assert arm_small >= 28 and arm_big >= 2 * arm_small - 6

        banner_small = draw_status_banner(blank(), fakes.make_snapshot(FocusState.FOCUSED))
        banner_big = draw_status_banner(blank_hd(), fakes.make_snapshot(FocusState.FOCUSED))
        assert filled_rows(banner_big, GREEN, 60) >= 1.7 * filled_rows(banner_small, GREEN, 30)

    def test_text_is_the_same_size_on_screen_so_it_covers_twice_the_pixels_each_way(self) -> None:
        small = draw_status_banner(blank(), fakes.make_snapshot(FocusState.FOCUSED), fps=14.0)
        big = draw_status_banner(blank_hd(), fakes.make_snapshot(FocusState.FOCUSED), fps=14.0)
        rows_small = np.flatnonzero(small[80:260, :300].any(axis=(1, 2)))
        rows_big = np.flatnonzero(big[160:520, :600].any(axis=(1, 2)))
        assert (rows_big.max() - rows_big.min()) >= 1.7 * (rows_small.max() - rows_small.min())

    def test_640_wide_pictures_are_drawn_exactly_as_before(self) -> None:
        # the scale factor is exactly 1.0 here, so the pixel sizes are the original numbers
        assert frame_scale(blank()) == 1.0
        frame = draw_objects(blank(), status(obj(association=Association.HELD)))
        assert tuple(int(v) for v in frame[147, 250]) == GREEN  # the box's top edge, padded by 3 px

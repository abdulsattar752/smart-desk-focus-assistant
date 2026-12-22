"""The automatic brightness / colour clean-up (``src/utils/picture.py``), on synthetic frames."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.utils.config import ConfigError, PictureConfig, load_settings
from src.utils.picture import PictureEnhancer

H, W = 120, 160


def flat(b: float, g: float, r: float, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """A frame of one colour (plus optional noise), as BGR uint8."""
    frame = np.empty((H, W, 3), dtype=np.float64)
    frame[...] = (b, g, r)
    if noise:
        frame += np.random.default_rng(seed).normal(0, noise, frame.shape)
    return np.clip(frame, 0, 255).astype(np.uint8)


def luma(frame: np.ndarray) -> float:
    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())


def middle_luma(frame: np.ndarray) -> float:
    return luma(frame[H // 4 : 3 * H // 4, W // 4 : 3 * W // 4])


def settled(enhancer: PictureEnhancer, frame: np.ndarray, frames: int = 60) -> np.ndarray:
    out = frame
    for _ in range(frames):
        out = enhancer.apply(frame)
    return out


class TestConfig:
    def test_defaults(self) -> None:
        config = PictureConfig()
        assert config.enabled and config.white_balance and config.brightness == 0.44 and config.color == 1.12

    @pytest.mark.parametrize("field, value", [("brightness", 0.1), ("brightness", 0.9), ("color", 0.2), ("color", 2.0)])
    def test_out_of_range_values_are_rejected(self, field: str, value: float) -> None:
        with pytest.raises(ConfigError, match=field.upper()):
            PictureConfig(**{field: value})

    def test_environment_variables_are_read(self) -> None:
        settings = load_settings(env_file=None, environ={"PICTURE_ENABLED": "false", "PICTURE_BRIGHTNESS": "0.5", "PICTURE_COLOR": "1.2"})
        assert settings.picture == PictureConfig(enabled=False, brightness=0.5, color=1.2)

    def test_the_section_is_part_of_the_settings(self) -> None:
        assert load_settings(env_file=None, environ={}).picture == PictureConfig()


class TestBrightness:
    def test_a_dark_picture_is_brought_to_the_target(self) -> None:
        enhancer = PictureEnhancer(PictureConfig(color=1.0, white_balance=False))
        out = settled(enhancer, flat(70, 70, 70, noise=3))
        assert 0.44 * 255 - 6 <= middle_luma(out) <= 0.44 * 255 + 6

    def test_the_target_follows_the_setting(self) -> None:
        dim = flat(60, 60, 60, noise=3)
        low = middle_luma(settled(PictureEnhancer(PictureConfig(brightness=0.35, color=1.0)), dim))
        high = middle_luma(settled(PictureEnhancer(PictureConfig(brightness=0.55, color=1.0)), dim))
        assert high > low + 20

    def test_a_bright_picture_is_left_alone_it_is_never_darkened(self) -> None:
        frame = flat(170, 170, 170, noise=3)
        enhancer = PictureEnhancer(PictureConfig(color=1.0, white_balance=False))
        out = enhancer.apply(frame)
        assert out is frame
        assert enhancer.adjustment.gamma == 1.0

    def test_the_lift_is_limited_so_a_black_picture_does_not_turn_into_noise(self) -> None:
        enhancer = PictureEnhancer(PictureConfig(color=1.0, white_balance=False))
        out = settled(enhancer, flat(4, 4, 4, noise=1))
        assert enhancer.adjustment.gamma >= 0.40 - 1e-9
        assert middle_luma(out) < 70

    def test_pure_white_stays_white_and_pure_black_stays_black(self) -> None:
        frame = np.full((H, W, 3), 30, np.uint8)  # a dark middle, so a lift happens ...
        frame[:, : W // 5] = 255  # ... and a pure white strip at the edge, outside the metered middle
        enhancer = PictureEnhancer(PictureConfig(color=1.0, white_balance=False))
        out = settled(enhancer, frame)
        assert enhancer.adjustment.gamma < 0.95
        assert out[:, : W // 5].min() == 255
        zero = enhancer.apply(np.zeros((H, W, 3), np.uint8))
        assert zero.max() == 0

    def test_a_backlit_scene_lifts_the_dark_middle_and_keeps_the_bright_edges(self) -> None:
        frame = flat(230, 230, 230)
        frame[H // 4 : 3 * H // 4, W // 4 : 3 * W // 4] = (45, 50, 60)  # a dark person in front of a bright window
        out = settled(PictureEnhancer(PictureConfig(color=1.0, white_balance=False)), frame)
        assert middle_luma(out) > middle_luma(frame) + 25
        assert out[:5, :5].min() >= 230  # the window does not get darker, and cannot get brighter than white


class TestWhiteBalance:
    def test_a_strong_yellow_cast_is_reduced(self) -> None:
        yellow = flat(60, 120, 170, noise=2)  # lots of red, little blue
        cast = lambda f: float(f[..., 2].mean() / f[..., 0].mean())  # noqa: E731
        out = settled(PictureEnhancer(PictureConfig(color=1.0, brightness=0.25)), yellow)
        assert cast(out) < cast(yellow) * 0.85

    def test_a_small_cast_is_left_to_the_camera(self) -> None:
        near_neutral = flat(112, 118, 124, noise=2)  # about 5 % either way: inside the band
        enhancer = PictureEnhancer(PictureConfig(color=1.0, brightness=0.25))
        out = enhancer.apply(near_neutral)
        assert out is near_neutral
        assert enhancer.adjustment.gains_bgr == pytest.approx((1.0, 1.0, 1.0), abs=1e-9)

    def test_skin_filling_the_frame_is_not_turned_grey(self) -> None:
        skin = flat(120, 150, 205, noise=2)  # a warm, red-heavy picture, as when a face is close to the lens
        enhancer = PictureEnhancer(PictureConfig(color=1.0, brightness=0.25))
        out = settled(enhancer, skin)
        # Some correction is allowed, but it is limited, so the picture stays clearly warm.
        assert out[..., 2].mean() > 1.15 * out[..., 0].mean()
        assert max(enhancer.adjustment.gains_bgr) <= 1.18 and min(enhancer.adjustment.gains_bgr) >= 0.85 / 1.2

    def test_it_can_be_switched_off(self) -> None:
        yellow = flat(60, 120, 170)
        enhancer = PictureEnhancer(PictureConfig(color=1.0, brightness=0.25, white_balance=False))
        assert enhancer.apply(yellow) is yellow

    def test_brightness_is_kept_when_the_colours_are_balanced(self) -> None:
        yellow = flat(60, 120, 170, noise=2)
        out = settled(PictureEnhancer(PictureConfig(color=1.0, brightness=0.25)), yellow)
        assert abs(luma(out) - luma(yellow)) < 12


class TestColor:
    def chroma(self, frame: np.ndarray) -> float:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        return float(hsv[..., 1].mean())

    def test_a_boost_makes_colours_more_vivid(self) -> None:
        frame = flat(90, 120, 160, noise=2)
        plain = PictureEnhancer(PictureConfig(color=1.0, brightness=0.25, white_balance=False)).apply(frame)
        vivid = PictureEnhancer(PictureConfig(color=1.3, brightness=0.25, white_balance=False)).apply(frame)
        assert self.chroma(vivid) > self.chroma(plain) * 1.15

    def test_less_than_one_mutes_the_colours(self) -> None:
        frame = flat(90, 120, 160, noise=2)
        muted = PictureEnhancer(PictureConfig(color=0.6, brightness=0.25, white_balance=False)).apply(frame)
        assert self.chroma(muted) < self.chroma(frame) * 0.8

    def test_hue_is_preserved_by_the_boost(self) -> None:
        frame = flat(90, 120, 160, noise=0)
        out = PictureEnhancer(PictureConfig(color=1.3, brightness=0.25, white_balance=False)).apply(frame)
        hue = lambda f: float(cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 0].mean())  # noqa: E731
        assert abs(hue(out) - hue(frame)) <= 1.5


class TestBehaviour:
    def test_disabled_returns_the_very_same_frame(self) -> None:
        frame = flat(40, 40, 40)
        enhancer = PictureEnhancer(PictureConfig(enabled=False))
        assert enhancer.apply(frame) is frame
        assert enhancer.adjustment.gamma == 1.0

    def test_the_input_frame_is_never_modified(self) -> None:
        frame = flat(60, 70, 90, noise=4)
        before = frame.copy()
        PictureEnhancer(PictureConfig()).apply(frame)
        assert np.array_equal(frame, before)

    def test_shape_dtype_and_contiguity_are_kept(self) -> None:
        for shape in [(H, W), (480, 640), (721, 1281)]:
            frame = np.random.default_rng(1).integers(20, 90, (*shape, 3), dtype=np.uint8)
            out = PictureEnhancer(PictureConfig()).apply(frame)
            assert out.shape == frame.shape and out.dtype == np.uint8 and out.flags["C_CONTIGUOUS"]

    def test_it_eases_in_instead_of_jumping(self) -> None:
        enhancer = PictureEnhancer(PictureConfig(color=1.0, white_balance=False))
        bright, dark = flat(170, 170, 170), flat(50, 50, 50)
        settled(enhancer, bright, 20)
        first = middle_luma(enhancer.apply(dark))
        later = middle_luma(settled(enhancer, dark, 60))
        assert first < later - 15  # a sudden dark scene is brightened gradually (no flicker)

    def test_the_first_frame_after_a_reset_is_metered_straight_away(self) -> None:
        enhancer = PictureEnhancer(PictureConfig(color=1.0, white_balance=False))
        settled(enhancer, flat(170, 170, 170), 20)
        enhancer.reset()
        assert middle_luma(enhancer.apply(flat(50, 50, 50))) > 90

    def test_settings_can_change_while_it_runs(self) -> None:
        enhancer = PictureEnhancer(PictureConfig())
        frame = flat(50, 50, 50)
        assert enhancer.apply(frame) is not frame
        enhancer.update_config(PictureConfig(enabled=False))
        assert enhancer.apply(frame) is frame

    def test_the_lift_percent_describes_the_correction(self) -> None:
        enhancer = PictureEnhancer(PictureConfig())
        settled(enhancer, flat(170, 170, 170), 3)
        assert enhancer.adjustment.lift_percent == 0
        enhancer.reset()
        settled(enhancer, flat(50, 50, 50), 60)
        assert enhancer.adjustment.lift_percent > 20

    def test_a_flat_black_or_odd_frame_never_raises(self) -> None:
        enhancer = PictureEnhancer(PictureConfig())
        for frame in (np.zeros((H, W, 3), np.uint8), np.full((H, W, 3), 255, np.uint8), np.zeros((2, 2, 3), np.uint8)):
            assert enhancer.apply(frame).shape == frame.shape

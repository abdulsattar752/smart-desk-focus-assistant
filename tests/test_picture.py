"""The automatic brightness / colour clean-up (``src/utils/picture.py``), on synthetic frames."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.utils import picture as picture_module
from src.utils.config import ConfigError, PictureConfig, load_settings
from src.utils.picture import PREVIEW_MAX_WIDTH, PictureEnhancer, _GrainAverager, prepare_preview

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
        assert config.denoise == 0.6 and config.sharpen == 0.5

    @pytest.mark.parametrize(
        "field, value",
        [("brightness", 0.1), ("brightness", 0.9), ("color", 0.2), ("color", 2.0), ("denoise", -0.1), ("denoise", 0.95), ("sharpen", -0.1), ("sharpen", 1.6)],
    )
    def test_out_of_range_values_are_rejected(self, field: str, value: float) -> None:
        with pytest.raises(ConfigError, match=field.upper()):
            PictureConfig(**{field: value})

    def test_environment_variables_are_read(self) -> None:
        settings = load_settings(env_file=None, environ={"PICTURE_ENABLED": "false", "PICTURE_BRIGHTNESS": "0.5", "PICTURE_COLOR": "1.2"})
        assert settings.picture == PictureConfig(enabled=False, brightness=0.5, color=1.2)

    def test_grain_and_sharpness_come_from_the_environment_too(self) -> None:
        settings = load_settings(env_file=None, environ={"PICTURE_DENOISE": "0.3", "PICTURE_SHARPEN": "1.0"})
        assert settings.picture.denoise == 0.3 and settings.picture.sharpen == 1.0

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
        assert enhancer.adjustment.gamma >= 0.36 - 1e-9  # the strongest lift the enhancer allows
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


# --------------------------------------------------------------------------------------------------- #
# Grain, black point and the preview (added with the "clearer picture" work)
# --------------------------------------------------------------------------------------------------- #
BIG_H, BIG_W = 360, 640  # large enough that one motion cell (the frame shrunk to 160x90) is several pixels


def noisy(level: float, sigma: float, seed: int, shape: tuple[int, int] = (BIG_H, BIG_W)) -> np.ndarray:
    """A grey frame with fresh random grain, as a camera would deliver it."""
    grain = np.random.default_rng(seed).normal(level, sigma, (*shape, 3))
    return np.clip(grain, 0, 255).astype(np.uint8)


def temporal_std(frames: list[np.ndarray]) -> float:
    """How much the pixels of the middle flicker from frame to frame (the grain)."""
    stack = np.stack([f[BIG_H // 4 : 3 * BIG_H // 4, BIG_W // 4 : 3 * BIG_W // 4].astype(np.float64) for f in frames])
    return float(stack.std(axis=0).mean())


class TestGrainAveraging:
    def test_a_steady_picture_gets_calmer(self) -> None:
        averager = _GrainAverager()
        frames = [noisy(90, 6, seed) for seed in range(16)]
        out = [averager.apply(f, 0.6) for f in frames]
        assert temporal_std(out[6:]) < 0.65 * temporal_std(frames[6:])

    def test_a_stronger_setting_calms_it_more(self) -> None:
        frames = [noisy(90, 6, seed) for seed in range(16)]
        light, strong = _GrainAverager(), _GrainAverager()
        light_out = [light.apply(f, 0.3) for f in frames]
        strong_out = [strong.apply(f, 0.8) for f in frames]
        assert temporal_std(strong_out[6:]) < temporal_std(light_out[6:])

    def test_a_moving_part_is_never_smeared_and_leaves_no_ghost(self) -> None:
        def scene(step: int) -> np.ndarray:
            frame = noisy(40, 2, step)
            frame[120:240, 100 + 40 * step : 220 + 40 * step] = 200  # a bright block moving right by 40 px a frame
            return frame

        averager = _GrainAverager()
        out = last = None
        for step in range(4):
            last = scene(step)
            out = averager.apply(last, 0.6)
        assert out is not None and last is not None
        vacated = (slice(140, 220), slice(100 + 40 * 2 + 12, 100 + 40 * 2 + 28))  # was bright a frame ago, background now
        assert abs(float(out[vacated].mean()) - float(last[vacated].mean())) < 3, "a ghost of the block would read about 136"
        arrived = (slice(140, 220), slice(100 + 40 * 3 + 90, 100 + 40 * 3 + 112))  # the block's new leading edge
        assert np.array_equal(out[arrived], last[arrived])

    def test_the_still_background_of_a_moving_scene_is_still_averaged(self) -> None:
        def scene(step: int) -> np.ndarray:
            frame = noisy(90, 6, step)
            frame[20:80, 20 + 6 * step : 80 + 6 * step] = 220  # something small moves in a corner
            return frame

        averager = _GrainAverager()
        frames = [scene(step) for step in range(14)]
        out = [averager.apply(f, 0.6) for f in frames]
        region = (slice(200, 340), slice(300, 600))  # far from the movement
        flicker = lambda fs: float(np.stack([f[region].astype(np.float64) for f in fs[5:]]).std(axis=0).mean())
        assert flicker(out) < 0.65 * flicker(frames)

    def test_a_scene_cut_starts_over(self) -> None:
        averager = _GrainAverager()
        for seed in range(4):
            averager.apply(noisy(40, 2, seed), 0.6)
        bright = noisy(180, 2, 99)
        assert averager.apply(bright, 0.6) is bright, "after a cut nothing of the old scene may be mixed in"

    def test_a_sudden_exposure_change_is_not_smeared_either(self) -> None:
        averager = _GrainAverager()
        averager.apply(noisy(90, 2, 1), 0.6)
        brighter = noisy(100, 2, 2)  # every cell changes by about 10: beyond "still", below a cut
        assert averager.apply(brighter, 0.6) is brighter

    def test_the_first_frame_and_a_new_size_are_returned_untouched(self) -> None:
        averager = _GrainAverager()
        first = noisy(90, 3, 1)
        assert averager.apply(first, 0.6) is first
        smaller = noisy(90, 3, 2, (180, 320))
        assert averager.apply(smaller, 0.6) is smaller

    def test_a_weight_of_zero_does_nothing_and_forgets_the_last_frame(self) -> None:
        averager = _GrainAverager()
        frame = noisy(90, 3, 1)
        averager.apply(frame, 0.6)
        assert averager.apply(frame, 0.0) is frame
        fresh = noisy(90, 3, 2)
        assert averager.apply(fresh, 0.6) is fresh

    def test_the_input_is_never_modified(self) -> None:
        averager = _GrainAverager()
        averager.apply(noisy(90, 6, 0), 0.6)
        frame = noisy(90, 6, 1)
        before = frame.copy()
        averager.apply(frame, 0.6)
        assert np.array_equal(frame, before)

    def test_it_runs_before_the_brightening_so_the_lift_does_not_magnify_the_grain(self) -> None:
        frames = [noisy(40, 4, seed) for seed in range(20)]
        calm = PictureEnhancer(PictureConfig(color=1.0, white_balance=False, denoise=0.6))
        plain = PictureEnhancer(PictureConfig(color=1.0, white_balance=False, denoise=0.0))
        calm_out = [calm.apply(f) for f in frames]
        plain_out = [plain.apply(f) for f in frames]
        assert temporal_std(calm_out[8:]) < 0.7 * temporal_std(plain_out[8:])

    def test_switching_the_enhancer_off_or_resetting_forgets_the_last_frame(self) -> None:
        enhancer = PictureEnhancer(PictureConfig(color=1.0, white_balance=False))
        bright = lambda seed: noisy(170, 2, seed)  # already bright: only the grain stage can change it
        enhancer.apply(bright(1))
        assert enhancer.apply(bright(2)) is not None
        enhancer.reset()
        fresh = bright(3)
        assert enhancer.apply(fresh) is fresh
        enhancer.apply(bright(4))
        enhancer.update_config(PictureConfig(enabled=False))
        assert enhancer.apply(bright(5)) is not None
        enhancer.update_config(PictureConfig(color=1.0, white_balance=False))
        again = bright(6)
        assert enhancer.apply(again) is again, "the picture from before it was switched off must not be mixed in"


class TestBlackPoint:
    @staticmethod
    def dim_with_dark_edge() -> np.ndarray:
        frame = np.full((H, W, 3), 35, dtype=np.uint8)
        frame[:, : W // 5] = 3  # a dark strip outside the metered middle: the scene's black
        return frame

    @staticmethod
    def dark_strip_level(out: np.ndarray) -> float:
        return float(out[:, 2 : W // 5 - 2].mean())

    def test_the_lift_no_longer_turns_black_into_haze(self, monkeypatch: pytest.MonkeyPatch) -> None:
        config = PictureConfig(color=1.0, white_balance=False, denoise=0.0)
        with_black = settled(PictureEnhancer(config), self.dim_with_dark_edge())
        monkeypatch.setattr(picture_module, "_BLACK_SHARE", 0.0)
        without = settled(PictureEnhancer(config), self.dim_with_dark_edge())
        # The brightness stays on target, so the lift is a little stronger and part of the effect is given back:
        # the haze above true black shrinks by about a fifth rather than vanishing.
        assert self.dark_strip_level(with_black) < self.dark_strip_level(without) - 5

    def test_the_target_brightness_is_still_met(self) -> None:
        config = PictureConfig(color=1.0, white_balance=False, denoise=0.0)
        out = settled(PictureEnhancer(config), self.dim_with_dark_edge())
        assert middle_luma(out) == pytest.approx(0.44 * 255, abs=8)

    def test_a_picture_that_needs_no_lift_gets_no_black_shift(self) -> None:
        enhancer = PictureEnhancer(PictureConfig(color=1.0, white_balance=False, denoise=0.0))
        frame = flat(170, 170, 170, noise=3)
        assert enhancer.apply(frame) is frame
        assert enhancer.adjustment.black_point == 0.0

    def test_the_adjustment_reports_the_black_point(self) -> None:
        enhancer = PictureEnhancer(PictureConfig(color=1.0, white_balance=False, denoise=0.0))
        settled(enhancer, self.dim_with_dark_edge())
        assert 0.02 < enhancer.adjustment.black_point <= 0.08

    def test_the_solver_meets_the_target_with_the_black_point_taken_off(self) -> None:
        gamma, black = PictureEnhancer._solve_lift(brightness=0.137, floor=0.0118, target=0.44)
        assert 0.36 <= gamma < 1.0 and 0.0 < black <= 0.08
        assert (0.137**gamma - black) / (1.0 - black) == pytest.approx(0.44, abs=0.01)

    def test_a_scene_with_a_true_black_floor_keeps_it(self) -> None:
        gamma, black = PictureEnhancer._solve_lift(brightness=0.137, floor=0.0, target=0.44)
        assert black == 0.0 and gamma == pytest.approx(np.log(0.44) / np.log(0.137))

    def test_pure_black_is_still_black_after_the_shift(self) -> None:
        frame = self.dim_with_dark_edge()
        frame[:, : W // 5] = 0
        out = settled(PictureEnhancer(PictureConfig(color=1.0, white_balance=False, denoise=0.0)), frame)
        assert self.dark_strip_level(out) == 0.0


class TestPreview:
    @staticmethod
    def soft_edge() -> np.ndarray:
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        frame[:, 320:] = 200
        return cv2.GaussianBlur(frame, (0, 0), 1.0)  # about as soft as a webcam edge at the preview size

    @staticmethod
    def edge_energy(frame: np.ndarray) -> float:
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return float(np.mean(cv2.Sobel(grey, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(grey, cv2.CV_32F, 0, 1) ** 2))

    def test_a_large_frame_is_shrunk_keeping_its_shape(self) -> None:
        out = prepare_preview(np.zeros((720, 1280, 3), np.uint8))
        assert out.shape == (540, PREVIEW_MAX_WIDTH, 3) and PREVIEW_MAX_WIDTH == 960

    def test_the_largest_width_can_be_chosen(self) -> None:
        assert prepare_preview(np.zeros((720, 1280, 3), np.uint8), max_width=640).shape == (360, 640, 3)

    def test_a_frame_that_is_small_enough_and_unsharpened_comes_back_as_it_is(self) -> None:
        frame = noisy(90, 3, 1)
        assert prepare_preview(frame) is frame

    def test_the_shrinking_keeps_detail_by_averaging(self) -> None:
        frame = noisy(120, 20, 5, (720, 1280))
        assert np.array_equal(prepare_preview(frame), cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA))

    def test_sharpening_makes_a_soft_edge_crisper(self) -> None:
        soft = self.soft_edge()
        assert self.edge_energy(prepare_preview(soft, sharpen=0.5)) > 1.1 * self.edge_energy(soft)

    def test_more_sharpening_is_crisper_still(self) -> None:
        soft = self.soft_edge()
        assert self.edge_energy(prepare_preview(soft, sharpen=1.0)) > self.edge_energy(prepare_preview(soft, sharpen=0.5))

    def test_a_flat_picture_stays_flat_and_valid(self) -> None:
        out = prepare_preview(flat(90, 120, 150), sharpen=1.5)
        assert out.dtype == np.uint8 and np.array_equal(out, flat(90, 120, 150))

    def test_the_input_is_never_modified(self) -> None:
        frame = self.soft_edge()
        before = frame.copy()
        prepare_preview(frame, sharpen=1.0)
        assert np.array_equal(frame, before)

    def test_overshoot_is_clipped_not_wrapped(self) -> None:
        frame = np.zeros((100, 100, 3), np.uint8)
        frame[:, 50:] = 255
        out = prepare_preview(frame, sharpen=1.5)
        assert out.min() == 0 and out.max() == 255  # a wrap-around would put 255 next to 0 inside the flat parts
        assert int(out[:, :40].max()) == 0 and int(out[:, 60:].min()) == 255

"""Automatic brightness, colour and grain clean-up for webcam frames.

Webcams often leave an indoor picture dark, grainy and a little dull.  :class:`PictureEnhancer` first
averages the grain away in the parts of the picture that are not moving, then meters the frame and
applies, with a single look-up table:

* **grain** (before the look-up table) - each still part of the picture is blended with the same part
  of the previous frame, which halves the random noise a dark room produces.  A part that moved is never
  blended, so there is no ghosting, and a scene cut or a sudden exposure jump starts the average over.
  Brightening a dark picture would otherwise make this grain much more visible.
* **brightness** - a gamma curve that lifts the shadows and midtones toward a target average
  brightness of the *middle* of the picture, leaving pure white where it is (bright windows do not
  blow out further).  It only ever brightens; a picture that is already bright is left alone.  The
  lift also raises the black level, which looks hazy, so a share of that raise is taken back off
  (the target brightness is still met) and the blacks stay deep.
* **white balance** - a *gentle* grey-world correction of a strong colour cast (a yellow lamp, a blue
  screen glow).  Casts under about 8 % are left to the camera's own white balance, because a frame
  full of skin or a coloured wall looks like a cast to a grey-world rule and "correcting" it would
  make faces grey.
* **colour** - a small saturation boost, which also makes up for the colour the brightening washes out.

Nothing here changes skin tone on purpose: the middle of the whole picture is metered, not the face,
so a darker complexion is not pushed toward a fixed paler target.

The correction follows the scene smoothly (about half a second), so it never flickers.  Measured on the
project's test machine (i5-7200U): about 3 ms per 640x480 frame and about 7 ms per 1280x720 frame for the
brightness and colour, plus about 5 ms per 1280x720 frame for the grain.

:func:`prepare_preview` is separate and only for the picture *shown* in the dashboard: it shrinks a large
frame to a sensible size and sharpens it.  Detection and the saved pictures never see that copy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from src.utils.config import PictureConfig

_METER_SIZE = (80, 60)  # the frame is shrunk to this for metering (area-averaged, so it is a true average)
_SMOOTHING = 0.12  # share of the new measurement mixed in per frame (about 0.5 s at 15 fps)
_MIN_GAMMA = 0.36  # strongest lift: a very dark picture is brightened about 4x in the shadows, no more
_CAST_BAND = 0.08  # colour casts smaller than this are left to the camera
_CAST_STRENGTH = 0.6  # how much of a larger cast is removed
_GAIN_LIMITS = (0.85, 1.18)
_NO_CHANGE = 0.012  # corrections smaller than this are skipped entirely (the frame is returned as is)
_BLACK_SHARE = 0.5  # share of the black level that brightening adds which is taken off again
_MAX_BLACK = 0.08  # never darken the shadows by more than this (of full scale), so a face stays bright
_BLACK_PERCENTILE = 1.0  # the "black" of a scene: this percentile of its brightness

_MOTION_SIZE = (160, 90)  # stillness is judged on this shrunken copy: one cell is 8x8 pixels of a 1280x720 frame
_STILL_LEVELS = 4.0  # a cell whose colour changed by less than this (out of 255, averaged over B, G and R) is still
_CUT_LEVELS = 12.0  # an average change above this is a scene cut or an exposure jump: the grain average starts over

PREVIEW_MAX_WIDTH = 960  # the dashboard preview is shown about 550-900 px wide; more pixels only cost encoding time
_SHARPEN_SIGMA = 1.0  # blur radius the sharpening subtracts (pixels of the preview)


@dataclass(frozen=True)
class PictureAdjustment:
    """What the enhancer is doing right now (for tests, diagnostics and the dashboard)."""

    measured_brightness: float  # 0..1, the middle of the incoming picture
    gamma: float  # 1.0 = no lift, 0.6 = a clear lift
    gains_bgr: tuple[float, float, float]  # colour-cast correction per channel (1.0 = none)
    black_point: float = 0.0  # 0..1, how much of the haze the lift added is taken back off the shadows

    @property
    def lift_percent(self) -> int:
        """How much brighter the midtones got, in percent (0 = unchanged)."""
        return round((0.5 ** self.gamma / 0.5 - 1.0) * 100) if self.gamma < 1.0 else 0


_IDLE = PictureAdjustment(measured_brightness=0.0, gamma=1.0, gains_bgr=(1.0, 1.0, 1.0))


class _GrainAverager:
    """Averages each *still* part of the picture with the previous frame (a recursive filter).

    Motion is judged on a 160x90 shrunken copy, where one cell averages 64 pixels of a 1280x720 frame:
    that hides most of the grain (on the test webcam, over 95 % of cells of a steady picture change by
    less than 4 levels between frames, while a moving hand changes its cells by far more).  Cells next to
    a moving cell are left alone too.  The previous frame is the *output* of the last call, which is what
    makes the average run on for several frames and halve the noise at a weight of 0.6.
    """

    def __init__(self) -> None:
        self._previous: np.ndarray | None = None
        self._previous_small: np.ndarray | None = None

    def reset(self) -> None:
        """Forget the last frame (the next one is returned untouched)."""
        self._previous = None
        self._previous_small = None

    def apply(self, frame_bgr: np.ndarray, weight: float) -> np.ndarray:
        """Return the frame with its still parts averaged with the previous one.

        Args:
            frame_bgr: The incoming frame (never modified).
            weight: How much of the previous frame to mix into a still cell (0 = nothing).

        The frame itself comes back when there is nothing to average with (first frame, a size change,
        a scene cut, ``weight`` 0) or when no cell was still.
        """
        if weight <= 0.0:
            self.reset()
            return frame_bgr
        small = cv2.resize(frame_bgr, _MOTION_SIZE, interpolation=cv2.INTER_AREA)
        previous, previous_small = self._previous, self._previous_small
        out = frame_bgr
        if previous is not None and previous_small is not None and previous.shape == frame_bgr.shape:
            # Averaged over the three colours: the largest of three noisy values would sit well above the noise.
            change = cv2.absdiff(small, previous_small).mean(axis=2, dtype=np.float32)
            if float(change.mean()) <= _CUT_LEVELS:
                still = (change < _STILL_LEVELS).astype(np.uint8) * 255
                still = cv2.erode(still, np.ones((3, 3), np.uint8))  # a cell beside movement is not still either
                if still.any():
                    height, width = frame_bgr.shape[:2]
                    blended = cv2.addWeighted(previous, weight, frame_bgr, 1.0 - weight, 0.0)
                    mask = cv2.resize(still, (width, height), interpolation=cv2.INTER_NEAREST)
                    out = cv2.copyTo(blended, mask, frame_bgr.copy())
        self._previous, self._previous_small = out, small
        return out


class PictureEnhancer:
    """Stateful, so the correction eases with the scene instead of jumping.

    Args:
        config: The picture settings (can be replaced at any time with :meth:`update_config`).
    """

    def __init__(self, config: PictureConfig) -> None:
        self._config = config
        self._gamma = 1.0
        self._black = 0.0
        self._gains = np.ones(3, dtype=np.float64)
        self._seen_frame = False
        self._grain = _GrainAverager()
        self.adjustment: PictureAdjustment = _IDLE

    def update_config(self, config: PictureConfig) -> None:
        """Use new settings from the next frame on."""
        self._config = config

    def reset(self) -> None:
        """Forget the scene (call when the camera restarts); the next frame is metered from scratch."""
        self._gamma = 1.0
        self._black = 0.0
        self._gains = np.ones(3, dtype=np.float64)
        self._seen_frame = False
        self._grain.reset()
        self.adjustment = _IDLE

    # ------------------------------------------------------------------ #
    def apply(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return the corrected frame (the input is never modified).

        The same array is returned when nothing needs changing (switched off, or already well exposed
        with no colour cast and no colour boost, and nothing to average the grain with yet, as on the
        first frame after a start).
        """
        config = self._config
        if not config.enabled:
            self._grain.reset()
            self.adjustment = _IDLE
            return frame_bgr

        small = cv2.resize(frame_bgr, _METER_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
        gamma_now, gains_now, brightness, black_now = self._measure(small, config)
        if self._seen_frame:
            self._gamma += _SMOOTHING * (gamma_now - self._gamma)
            self._black += _SMOOTHING * (black_now - self._black)
            self._gains += _SMOOTHING * (gains_now - self._gains)
        else:  # the first frame after (re)starting: take the measurement as it is
            self._gamma, self._black, self._gains, self._seen_frame = gamma_now, black_now, gains_now, True
        self.adjustment = PictureAdjustment(
            brightness, self._gamma, tuple(float(g) for g in self._gains), self._black  # type: ignore[arg-type]
        )

        out = self._grain.apply(frame_bgr, config.denoise)  # before the lift: brightening would magnify the grain
        if abs(self._gamma - 1.0) >= _NO_CHANGE or np.abs(self._gains - 1.0).max() >= _NO_CHANGE:
            out = cv2.LUT(out, self._lookup_table())
        if abs(config.color - 1.0) >= _NO_CHANGE:
            grey = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            out = cv2.addWeighted(out, config.color, grey, 1.0 - config.color, 0.0)
        return out

    # ------------------------------------------------------------------ #
    @staticmethod
    def _measure(small_bgr: np.ndarray, config: PictureConfig) -> tuple[float, np.ndarray, float, float]:
        """The gamma, per-channel gains, measured brightness and black point this frame calls for."""
        h, w = small_bgr.shape[:2]
        middle = small_bgr[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]  # the central half: where a person sits
        b, g, r = (float(v) for v in middle.reshape(-1, 3).mean(axis=0))
        brightness = min(max((0.114 * b + 0.587 * g + 0.299 * r) / 255.0, 0.02), 0.98)

        gamma, black = 1.0, 0.0
        if brightness < config.brightness:
            floor = float(np.percentile(small_bgr @ np.array([0.114, 0.587, 0.299], dtype=np.float32), _BLACK_PERCENTILE)) / 255.0
            gamma, black = PictureEnhancer._solve_lift(brightness, floor, config.brightness)

        gains = np.ones(3, dtype=np.float64)
        if config.white_balance:
            means = small_bgr.reshape(-1, 3).mean(axis=0).astype(np.float64)  # the whole picture, not just the middle
            if means.min() > 1.0:
                ratio = means.mean() / means
                # Only the part of a cast beyond the band is corrected, and only partly.
                excess = ratio / np.clip(ratio, 1.0 - _CAST_BAND, 1.0 + _CAST_BAND)
                gains = np.clip(excess**_CAST_STRENGTH, *_GAIN_LIMITS)
                gains /= float(np.prod(gains) ** (1.0 / 3.0))  # keep the overall brightness
        return gamma, gains, brightness, black

    @staticmethod
    def _solve_lift(brightness: float, floor: float, target: float) -> tuple[float, float]:
        """The gamma that brings ``brightness`` to ``target`` and the black point that goes with it.

        Lifting the picture also lifts its darkest tone (``floor``, 0..1) from near black to a grey haze.
        A share of that raise is subtracted again, which darkens the middle a little, so the gamma is
        solved with the black point included: ``(brightness ** gamma - black) / (1 - black) == target``.
        """
        aim, gamma, black = target, 1.0, 0.0
        for _ in range(4):  # the black point is small, so this settles within a couple of rounds
            gamma = min(max(math.log(aim) / math.log(brightness), _MIN_GAMMA), 1.0)
            black = min(_BLACK_SHARE * max(floor**gamma - floor, 0.0), _MAX_BLACK)
            aim = min(target * (1.0 - black) + black, 0.98)
        return gamma, black

    def _lookup_table(self) -> np.ndarray:
        x = np.arange(256, dtype=np.float64) / 255.0
        table = np.empty((1, 256, 3), dtype=np.uint8)
        for channel in range(3):
            y = np.clip(x * self._gains[channel], 0.0, 1.0) ** self._gamma
            y = np.clip((y - self._black) / (1.0 - self._black), 0.0, 1.0)  # take the haze back off the shadows
            table[0, :, channel] = np.round(y * 255.0).astype(np.uint8)
        return table


def prepare_preview(frame_bgr: np.ndarray, sharpen: float = 0.0, max_width: int = PREVIEW_MAX_WIDTH) -> np.ndarray:
    """The picture as shown in the dashboard: shrunk to ``max_width`` and sharpened.

    This is for display only.  The detectors, the saved gallery pictures and the snapshot download use
    the original frame.  A frame is shrunk (area-averaged, which keeps fine detail) only when it is wider
    than ``max_width``; then an unsharp mask adds ``sharpen`` times the difference between the picture and
    a slightly blurred copy of itself, which makes edges crisper without moving anything.

    Args:
        frame_bgr: The frame with its overlay (never modified).
        sharpen: 0 = no sharpening; 0.5 is a clear but natural amount; above 1 starts to look harsh.
        max_width: Widest picture to return, in pixels.

    Returns:
        The same array when there was nothing to do, otherwise a new one.
    """
    out = frame_bgr
    height, width = out.shape[:2]
    if width > max_width > 0:
        out = cv2.resize(out, (max_width, max(1, round(height * max_width / width))), interpolation=cv2.INTER_AREA)
    if sharpen > 0.0:
        blurred = cv2.GaussianBlur(out, (0, 0), _SHARPEN_SIGMA)
        out = cv2.addWeighted(out, 1.0 + sharpen, blurred, -sharpen, 0.0)
    return out

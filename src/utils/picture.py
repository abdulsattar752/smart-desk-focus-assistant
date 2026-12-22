"""Automatic brightness and colour clean-up for webcam frames.

Webcams often leave an indoor picture dark and a little dull.  :class:`PictureEnhancer` meters each
frame and applies, with a single look-up table:

* **brightness** - a gamma curve that lifts the shadows and midtones toward a target average
  brightness of the *middle* of the picture, leaving pure white where it is (bright windows do not
  blow out further).  It only ever brightens; a picture that is already bright is left alone.
* **white balance** - a *gentle* grey-world correction of a strong colour cast (a yellow lamp, a blue
  screen glow).  Casts under about 8 % are left to the camera's own white balance, because a frame
  full of skin or a coloured wall looks like a cast to a grey-world rule and "correcting" it would
  make faces grey.
* **colour** - a small saturation boost, which also makes up for the colour the brightening washes out.

Nothing here changes skin tone on purpose: the middle of the whole picture is metered, not the face,
so a darker complexion is not pushed toward a fixed paler target.

The correction follows the scene smoothly (about half a second), so it never flickers.  Measured on the
project's test machine (i5-7200U): about 3 ms per 640x480 frame and about 7 ms per 1280x720 frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from src.utils.config import PictureConfig

_METER_SIZE = (80, 60)  # the frame is shrunk to this for metering (area-averaged, so it is a true average)
_SMOOTHING = 0.12  # share of the new measurement mixed in per frame (about 0.5 s at 15 fps)
_MIN_GAMMA = 0.40  # strongest lift: a very dark picture is brightened about 3x in the shadows, no more
_CAST_BAND = 0.08  # colour casts smaller than this are left to the camera
_CAST_STRENGTH = 0.6  # how much of a larger cast is removed
_GAIN_LIMITS = (0.85, 1.18)
_NO_CHANGE = 0.012  # corrections smaller than this are skipped entirely (the frame is returned as is)


@dataclass(frozen=True)
class PictureAdjustment:
    """What the enhancer is doing right now (for tests, diagnostics and the dashboard)."""

    measured_brightness: float  # 0..1, the middle of the incoming picture
    gamma: float  # 1.0 = no lift, 0.6 = a clear lift
    gains_bgr: tuple[float, float, float]  # colour-cast correction per channel (1.0 = none)

    @property
    def lift_percent(self) -> int:
        """How much brighter the midtones got, in percent (0 = unchanged)."""
        return round((0.5 ** self.gamma / 0.5 - 1.0) * 100) if self.gamma < 1.0 else 0


_IDLE = PictureAdjustment(measured_brightness=0.0, gamma=1.0, gains_bgr=(1.0, 1.0, 1.0))


class PictureEnhancer:
    """Stateful, so the correction eases with the scene instead of jumping.

    Args:
        config: The picture settings (can be replaced at any time with :meth:`update_config`).
    """

    def __init__(self, config: PictureConfig) -> None:
        self._config = config
        self._gamma = 1.0
        self._gains = np.ones(3, dtype=np.float64)
        self._seen_frame = False
        self.adjustment: PictureAdjustment = _IDLE

    def update_config(self, config: PictureConfig) -> None:
        """Use new settings from the next frame on."""
        self._config = config

    def reset(self) -> None:
        """Forget the scene (call when the camera restarts); the next frame is metered from scratch."""
        self._gamma = 1.0
        self._gains = np.ones(3, dtype=np.float64)
        self._seen_frame = False
        self.adjustment = _IDLE

    # ------------------------------------------------------------------ #
    def apply(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return the corrected frame (the input is never modified).

        The same array is returned when nothing needs changing (switched off, or already well exposed
        with no colour cast and no colour boost).
        """
        config = self._config
        if not config.enabled:
            self.adjustment = _IDLE
            return frame_bgr

        small = cv2.resize(frame_bgr, _METER_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
        gamma_now, gains_now, brightness = self._measure(small, config)
        if self._seen_frame:
            self._gamma += _SMOOTHING * (gamma_now - self._gamma)
            self._gains += _SMOOTHING * (gains_now - self._gains)
        else:  # the first frame after (re)starting: take the measurement as it is
            self._gamma, self._gains, self._seen_frame = gamma_now, gains_now, True
        self.adjustment = PictureAdjustment(brightness, self._gamma, tuple(float(g) for g in self._gains))  # type: ignore[arg-type]

        out = frame_bgr
        if abs(self._gamma - 1.0) >= _NO_CHANGE or np.abs(self._gains - 1.0).max() >= _NO_CHANGE:
            out = cv2.LUT(out, self._lookup_table())
        if abs(config.color - 1.0) >= _NO_CHANGE:
            grey = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            out = cv2.addWeighted(out, config.color, grey, 1.0 - config.color, 0.0)
        return out

    # ------------------------------------------------------------------ #
    @staticmethod
    def _measure(small_bgr: np.ndarray, config: PictureConfig) -> tuple[float, np.ndarray, float]:
        """The gamma and per-channel gains this frame calls for, and its measured brightness."""
        h, w = small_bgr.shape[:2]
        middle = small_bgr[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]  # the central half: where a person sits
        b, g, r = (float(v) for v in middle.reshape(-1, 3).mean(axis=0))
        brightness = min(max((0.114 * b + 0.587 * g + 0.299 * r) / 255.0, 0.02), 0.98)

        gamma = 1.0
        if brightness < config.brightness:
            gamma = min(max(math.log(config.brightness) / math.log(brightness), _MIN_GAMMA), 1.0)

        gains = np.ones(3, dtype=np.float64)
        if config.white_balance:
            means = small_bgr.reshape(-1, 3).mean(axis=0).astype(np.float64)  # the whole picture, not just the middle
            if means.min() > 1.0:
                ratio = means.mean() / means
                # Only the part of a cast beyond the band is corrected, and only partly.
                excess = ratio / np.clip(ratio, 1.0 - _CAST_BAND, 1.0 + _CAST_BAND)
                gains = np.clip(excess**_CAST_STRENGTH, *_GAIN_LIMITS)
                gains /= float(np.prod(gains) ** (1.0 / 3.0))  # keep the overall brightness
        return gamma, gains, brightness

    def _lookup_table(self) -> np.ndarray:
        x = np.arange(256, dtype=np.float64) / 255.0
        table = np.empty((1, 256, 3), dtype=np.uint8)
        for channel in range(3):
            y = np.clip(x * self._gains[channel], 0.0, 1.0) ** self._gamma
            table[0, :, channel] = np.round(y * 255.0).astype(np.uint8)
        return table

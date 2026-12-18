"""Eye Aspect Ratio (EAR) and eye-closure detection.

The EAR (Soukupova & Cech, 2016) turns six landmarks around an eye into one
number that is large when the eye is open and drops towards zero when it closes::

          p2   p3
     p1              p4          EAR = ( |p2-p6| + |p3-p5| ) / ( 2 * |p1-p4| )
          p6   p5

Two layers live in this module:

* :func:`eye_aspect_ratio` / :func:`compute_ear` -- pure geometry.
* :class:`EyeClosureDetector` -- a small, time-based state machine that decides
  whether the eyes are closed, whether it was only a blink, or whether the
  closure is *prolonged* (drowsiness).  It takes the current time as an argument
  so it can be unit-tested without a camera or real waiting.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.detection.face_tracking import FaceLandmarks
from src.utils.config import EyeConfig

logger = logging.getLogger(__name__)

# MediaPipe Face Mesh indices ordered p1..p6 as in the diagram above
# (p1/p4 are the eye corners, p2/p3 the upper lid, p6/p5 the lower lid).
RIGHT_EYE_EAR_INDICES: tuple[int, ...] = (33, 160, 158, 133, 153, 144)
LEFT_EYE_EAR_INDICES: tuple[int, ...] = (362, 385, 387, 263, 373, 380)


def eye_aspect_ratio(eye_points: np.ndarray) -> float:
    """Compute the EAR of one eye.

    Args:
        eye_points: Array of shape ``(6, 2)`` holding p1..p6 in *pixel* units.

    Returns:
        The eye aspect ratio.  Open eyes are typically around 0.25-0.35; closed
        eyes fall below roughly 0.15.

    Raises:
        ValueError: if the array has the wrong shape or the eye has zero width.
    """
    points = np.asarray(eye_points, dtype=np.float64)
    if points.shape != (6, 2):
        raise ValueError(f"eye_points must have shape (6, 2), got {points.shape}")
    p1, p2, p3, p4, p5, p6 = points
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal < 1e-9:
        raise ValueError("Degenerate eye: the two corner landmarks coincide.")
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    return float(vertical / (2.0 * horizontal))


# When the head is turned, the far eye looks narrower (foreshortened) while its vertical
# opening barely changes, so its EAR is *inflated* (live test at ~45 deg yaw: far eye 0.4-1.2,
# near eye 0.29-0.40).  If the narrower eye is less than this fraction of the wider one we
# ignore it and trust only the wider (more frontal) eye.  The ratio is ~0.7 at about 30-35 deg.
FORESHORTENING_RATIO = 0.7


@dataclass(frozen=True)
class EarReading:
    """EAR of both eyes for one frame.

    Attributes:
        left: EAR of the left eye (MediaPipe's "left", the 362/263 landmark group).
        right: EAR of the right eye.
        left_width: Pixel distance between the left eye's corners (p1-p4).
        right_width: Pixel distance between the right eye's corners.
    """

    left: float
    right: float
    left_width: float = 1.0
    right_width: float = 1.0

    @property
    def average(self) -> float:
        """The EAR used for decisions.

        Normally the mean of both eyes, so one occluded eye does not trigger alerts.
        When the head is turned and one eye is strongly foreshortened (see
        :data:`FORESHORTENING_RATIO`) only the wider eye is used, because the
        narrow eye's EAR is unreliable (inflated).
        """
        narrow, wide = sorted((self.left_width, self.right_width))
        if wide > 0 and narrow / wide < FORESHORTENING_RATIO:
            return self.left if self.left_width >= self.right_width else self.right
        return (self.left + self.right) / 2.0


def _eye_width(eye_points: np.ndarray) -> float:
    """Pixel distance between an eye's two corner landmarks (p1 and p4)."""
    return float(np.linalg.norm(eye_points[0] - eye_points[3]))


def compute_ear(landmarks: FaceLandmarks) -> EarReading:
    """Compute left/right EAR (and eye widths) from face landmarks in pixel coordinates."""
    xy = landmarks.pixel_xy
    left_points = xy[list(LEFT_EYE_EAR_INDICES)]
    right_points = xy[list(RIGHT_EYE_EAR_INDICES)]
    return EarReading(
        left=eye_aspect_ratio(left_points),
        right=eye_aspect_ratio(right_points),
        left_width=_eye_width(left_points),
        right_width=_eye_width(right_points),
    )


@dataclass(frozen=True)
class EyeStatus:
    """Result of one :meth:`EyeClosureDetector.update` call.

    Attributes:
        ear_left: Raw EAR of the left eye (``None`` when no face).
        ear_right: Raw EAR of the right eye (``None`` when no face).
        ear: Smoothed EAR used for the decision (``None`` when no face); see
            :attr:`EarReading.average` for how the two eyes are combined.
        eyes_closed: True while the eyes are currently closed.
        closed_duration_s: How long the eyes have been continuously closed.
        prolonged_closure: True once the closure lasts at least
            ``EyeConfig.prolonged_closure_seconds`` (drowsiness indicator).
        blink_count: Number of completed blinks since the last reset.
    """

    ear_left: float | None = None
    ear_right: float | None = None
    ear: float | None = None
    eyes_closed: bool = False
    closed_duration_s: float = 0.0
    prolonged_closure: bool = False
    blink_count: int = 0


class EyeClosureDetector:
    """Turns a stream of EAR readings into closed / blink / prolonged-closure decisions.

    Design choices that keep normal blinking from raising false alerts:

    * **Smoothing** -- the EAR is averaged over a few frames to suppress
      single-frame landmark jitter.
    * **Hysteresis** -- the eye *closes* when EAR < ``ear_threshold`` but only
      *re-opens* when EAR > ``ear_threshold + reopen_hysteresis``, so values
      hovering around the threshold do not flip the state every frame.
    * **Duration** -- only closures lasting ``prolonged_closure_seconds`` count
      as drowsiness; a normal blink (~0.1-0.4 s) never does.

    Args:
        config: Thresholds and timings.
    """

    def __init__(self, config: EyeConfig) -> None:
        self._config = config
        self._window: deque[float] = deque(maxlen=config.smoothing_frames)
        self._closed_since: float | None = None
        self._blinks = 0

    def update_config(self, config: EyeConfig) -> None:
        """Apply new thresholds without losing the current closure state."""
        if config.smoothing_frames != self._config.smoothing_frames:
            self._window = deque(self._window, maxlen=config.smoothing_frames)
        self._config = config

    def reset(self) -> None:
        """Forget all state (call when a new session starts)."""
        self._window.clear()
        self._closed_since = None
        self._blinks = 0

    def update(self, reading: EarReading | None, now: float) -> EyeStatus:
        """Feed one frame's EAR and return the current eye status.

        Args:
            reading: EAR of both eyes, or ``None`` if no face was found.
            now: Current time in seconds (any monotonic clock).
        """
        cfg = self._config

        if reading is None:
            # Without a face we cannot know whether the eyes are closed: drop the
            # timer instead of guessing, so a lost face never causes a drowsy alert.
            self._window.clear()
            self._closed_since = None
            return EyeStatus(blink_count=self._blinks)

        self._window.append(reading.average)
        smoothed = float(np.mean(self._window))

        if self._closed_since is None:
            if smoothed < cfg.ear_threshold:
                self._closed_since = now
        elif smoothed > cfg.ear_threshold + cfg.reopen_hysteresis:
            if now - self._closed_since <= cfg.blink_max_seconds:
                self._blinks += 1
            self._closed_since = None

        closed = self._closed_since is not None
        closed_for = (now - self._closed_since) if closed else 0.0
        return EyeStatus(
            ear_left=reading.left,
            ear_right=reading.right,
            ear=smoothed,
            eyes_closed=closed,
            closed_duration_s=closed_for,
            prolonged_closure=closed and closed_for >= cfg.prolonged_closure_seconds,
            blink_count=self._blinks,
        )

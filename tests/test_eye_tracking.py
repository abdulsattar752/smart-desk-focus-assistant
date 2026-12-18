"""Unit tests for EAR calculation and eye-closure detection (no camera needed)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.detection.eye_tracking import (
    EarReading,
    EyeClosureDetector,
    compute_ear,
    eye_aspect_ratio,
)
from src.utils.config import ConfigError, EyeConfig
from tests.helpers import make_eye, make_landmarks

# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
# A wide-open eye: width 3, both vertical gaps 2  ->  EAR = (2 + 2) / (2 * 3) = 0.667
OPEN_EYE = np.array([[0, 0], [1, 1], [2, 1], [3, 0], [2, -1], [1, -1]], dtype=float)
# Same eye with the lids touching: vertical gaps 0 -> EAR = 0
CLOSED_EYE = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [2, 0], [1, 0]], dtype=float)


# --------------------------------------------------------------------------- #
# EAR formula
# --------------------------------------------------------------------------- #
class TestEyeAspectRatio:
    def test_open_eye_value(self) -> None:
        assert eye_aspect_ratio(OPEN_EYE) == pytest.approx(2 / 3)

    def test_closed_eye_is_zero(self) -> None:
        assert eye_aspect_ratio(CLOSED_EYE) == pytest.approx(0.0)

    def test_half_open_is_between(self) -> None:
        assert 0.0 < eye_aspect_ratio(make_eye(0.15)) < eye_aspect_ratio(make_eye(0.30))

    @pytest.mark.parametrize("target", [0.05, 0.21, 0.30])
    def test_make_eye_helper_is_exact(self, target: float) -> None:
        assert eye_aspect_ratio(make_eye(target)) == pytest.approx(target)

    def test_invariant_to_scale_translation_and_rotation(self) -> None:
        base = eye_aspect_ratio(OPEN_EYE)
        angle = math.radians(25)
        rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        transformed = (OPEN_EYE * 7.5) @ rotation.T + [120.0, -40.0]
        assert eye_aspect_ratio(transformed) == pytest.approx(base)

    def test_wrong_shape_raises(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            eye_aspect_ratio(np.zeros((5, 2)))

    def test_zero_width_eye_raises(self) -> None:
        degenerate = OPEN_EYE.copy()
        degenerate[3] = degenerate[0]
        with pytest.raises(ValueError, match="Degenerate"):
            eye_aspect_ratio(degenerate)


class TestComputeEar:
    def test_reads_left_and_right_independently(self) -> None:
        reading = compute_ear(make_landmarks(left_ear=0.30, right_ear=0.10))
        assert reading.left == pytest.approx(0.30, abs=1e-4)
        assert reading.right == pytest.approx(0.10, abs=1e-4)
        assert reading.average == pytest.approx(0.20, abs=1e-4)

    def test_uses_pixel_not_normalised_coordinates(self) -> None:
        # On a 640x480 frame, normalised x and y are scaled differently.  If the code
        # measured distances in normalised units the EAR would be off by ~33 %.
        reading = compute_ear(make_landmarks(0.25, 0.25, width=640, height=480))
        assert reading.average == pytest.approx(0.25, abs=1e-4)


class TestHeadTurnRobustness:
    """Regression tests from a live webcam run at ~45 degrees of head yaw.

    The far eye looked ~12 px wide (near eye ~33 px) and its EAR read 0.4-1.2 while the
    near eye read a sensible 0.29-0.40: foreshortening inflates EAR.  Averaging both would
    hide a real eye closure, so the narrow eye is ignored.
    """

    def test_narrow_far_eye_is_ignored(self) -> None:
        reading = EarReading(left=0.70, right=0.30, left_width=12.0, right_width=33.0)
        assert reading.average == pytest.approx(0.30)

    def test_works_when_the_other_eye_is_the_far_one(self) -> None:
        reading = EarReading(left=0.30, right=0.90, left_width=33.0, right_width=11.0)
        assert reading.average == pytest.approx(0.30)

    def test_closed_near_eye_is_still_detected_with_an_inflated_far_eye(self) -> None:
        reading = EarReading(left=0.90, right=0.05, left_width=10.0, right_width=30.0)
        assert reading.average == pytest.approx(0.05)  # a plain mean would be 0.475 = "open"
        assert EyeClosureDetector(cfg()).update(reading, 0.0).eyes_closed

    def test_similar_widths_use_the_plain_mean(self) -> None:
        reading = EarReading(left=0.30, right=0.10, left_width=30.0, right_width=27.0)
        assert reading.average == pytest.approx(0.20)

    def test_compute_ear_measures_eye_widths_in_pixels(self) -> None:
        reading = compute_ear(make_landmarks(0.30, 0.30, left_width=12.0, right_width=33.0))
        assert reading.left_width == pytest.approx(12.0, abs=1e-3)
        assert reading.right_width == pytest.approx(33.0, abs=1e-3)
        assert reading.average == pytest.approx(0.30, abs=1e-4)


# --------------------------------------------------------------------------- #
# Closure state machine
# --------------------------------------------------------------------------- #
FPS = 10
DT = 1.0 / FPS


def cfg(**overrides: float) -> EyeConfig:
    """Deterministic test config: no smoothing unless a test asks for it."""
    base = dict(
        ear_threshold=0.21,
        reopen_hysteresis=0.02,
        blink_max_seconds=0.4,
        prolonged_closure_seconds=1.5,
        smoothing_frames=1,
    )
    base.update(overrides)
    return EyeConfig(**base)  # type: ignore[arg-type]


def reading(ear: float) -> EarReading:
    return EarReading(left=ear, right=ear)


def run(detector: EyeClosureDetector, ear: float, seconds: float, start: float):
    """Feed constant ``ear`` for ``seconds`` at 10 fps; return (statuses, next_time)."""
    statuses = []
    steps = round(seconds * FPS)
    for i in range(steps):
        statuses.append(detector.update(reading(ear), start + i * DT))
    return statuses, start + steps * DT


class TestEyeClosureDetector:
    def test_open_eyes_are_not_closed(self) -> None:
        detector = EyeClosureDetector(cfg())
        statuses, _ = run(detector, 0.30, 3.0, 0.0)
        assert not any(s.eyes_closed for s in statuses)
        assert not any(s.prolonged_closure for s in statuses)

    def test_normal_blink_is_counted_but_never_prolonged(self) -> None:
        detector = EyeClosureDetector(cfg())
        _, t = run(detector, 0.30, 1.0, 0.0)
        closed, t = run(detector, 0.05, 0.2, t)  # 0.2 s blink
        reopened, _ = run(detector, 0.30, 0.5, t)

        assert any(s.eyes_closed for s in closed)
        assert not any(s.prolonged_closure for s in closed + reopened)
        assert reopened[-1].blink_count == 1
        assert not reopened[-1].eyes_closed

    def test_prolonged_closure_triggers_only_after_threshold(self) -> None:
        detector = EyeClosureDetector(cfg(prolonged_closure_seconds=1.5))
        _, t = run(detector, 0.30, 0.5, 0.0)
        statuses, _ = run(detector, 0.05, 2.0, t)

        first_prolonged = next(s for s in statuses if s.prolonged_closure)
        assert first_prolonged.closed_duration_s >= 1.5
        # Everything before that moment was closed but not yet "prolonged".
        before = [s for s in statuses if s.closed_duration_s < 1.5]
        assert before and all(s.eyes_closed and not s.prolonged_closure for s in before)

    def test_long_closure_is_not_counted_as_a_blink(self) -> None:
        detector = EyeClosureDetector(cfg())
        _, t = run(detector, 0.30, 0.5, 0.0)
        _, t = run(detector, 0.05, 2.0, t)
        reopened, _ = run(detector, 0.30, 0.3, t)
        assert reopened[-1].blink_count == 0
        assert not reopened[-1].prolonged_closure

    def test_hysteresis_keeps_eye_closed_until_clearly_open(self) -> None:
        detector = EyeClosureDetector(cfg(ear_threshold=0.21, reopen_hysteresis=0.02))
        _, t = run(detector, 0.10, 0.5, 0.0)  # close
        # 0.22 is above the threshold but below threshold + hysteresis (0.23) -> still closed
        borderline, t = run(detector, 0.22, 0.5, t)
        assert all(s.eyes_closed for s in borderline)
        opened, _ = run(detector, 0.25, 0.2, t)
        assert not opened[-1].eyes_closed

    def test_borderline_ear_does_not_close_an_open_eye(self) -> None:
        detector = EyeClosureDetector(cfg(ear_threshold=0.21, reopen_hysteresis=0.02))
        statuses, _ = run(detector, 0.22, 1.0, 0.0)  # open-ish: above the close threshold
        assert not any(s.eyes_closed for s in statuses)

    def test_smoothing_suppresses_a_single_noisy_frame(self) -> None:
        detector = EyeClosureDetector(cfg(smoothing_frames=3))
        _, t = run(detector, 0.30, 0.5, 0.0)
        glitch = detector.update(reading(0.10), t)  # one bad frame: mean = (0.3+0.3+0.1)/3 = 0.233
        assert not glitch.eyes_closed

    def test_missing_face_resets_the_timer(self) -> None:
        detector = EyeClosureDetector(cfg())
        _, t = run(detector, 0.05, 1.0, 0.0)  # eyes closed for 1 s
        lost = detector.update(None, t)
        assert lost.ear is None and not lost.eyes_closed and not lost.prolonged_closure
        # When the face returns with closed eyes the 1.5 s count starts again from zero.
        statuses, _ = run(detector, 0.05, 1.0, t + DT)
        assert not any(s.prolonged_closure for s in statuses)

    def test_status_reports_both_eyes(self) -> None:
        detector = EyeClosureDetector(cfg())
        status = detector.update(EarReading(left=0.31, right=0.27), 0.0)
        assert status.ear_left == pytest.approx(0.31)
        assert status.ear_right == pytest.approx(0.27)
        assert status.ear == pytest.approx(0.29)

    def test_update_config_changes_thresholds_live(self) -> None:
        detector = EyeClosureDetector(cfg(ear_threshold=0.21))
        assert not detector.update(reading(0.25), 0.0).eyes_closed
        detector.update_config(cfg(ear_threshold=0.30))
        assert detector.update(reading(0.25), 0.1).eyes_closed

    def test_reset_clears_blinks_and_state(self) -> None:
        detector = EyeClosureDetector(cfg())
        _, t = run(detector, 0.05, 0.2, 0.0)
        run(detector, 0.30, 0.5, t)
        detector.reset()
        assert detector.update(reading(0.30), 5.0).blink_count == 0


def test_invalid_config_is_rejected() -> None:
    with pytest.raises(ConfigError):
        EyeConfig(blink_max_seconds=1.0, prolonged_closure_seconds=0.5)
    with pytest.raises(ConfigError):
        EyeConfig(ear_threshold=0.9)

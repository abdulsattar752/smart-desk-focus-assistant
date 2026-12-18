"""Unit tests for head-pose estimation and attention state transitions (no camera needed)."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from src.detection.attention import (
    MODEL_POINTS_3D,
    POSE_LANDMARK_INDICES,
    AttentionState,
    AttentionTracker,
    HeadPose,
    HeadPoseEstimator,
    rotation_matrix_to_euler,
)
from src.detection.face_tracking import FaceLandmarks
from src.utils.config import AttentionConfig

WIDTH, HEIGHT = 640, 480
CAMERA = np.array([[WIDTH, 0, WIDTH / 2], [0, WIDTH, HEIGHT / 2], [0, 0, 1]], dtype=float)


# --------------------------------------------------------------------------- #
# Head-pose geometry
# --------------------------------------------------------------------------- #
def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def project_face(yaw: float, pitch: float, roll: float = 0.0, distance_mm: float = 600.0):
    """Project the generic 3D face at a known rotation into a fake camera image.

    ``yaw``/``pitch``/``roll`` are rotations of the model about the camera's y/x/z axes
    in degrees (raw OpenCV convention).  Returns the 6 image points and a FaceLandmarks
    object (only the pose landmarks are filled in).
    """
    rotation = _rz(math.radians(roll)) @ _ry(math.radians(yaw)) @ _rx(math.radians(pitch))
    rvec, _ = cv2.Rodrigues(rotation)
    points, _ = cv2.projectPoints(MODEL_POINTS_3D, rvec, np.array([0.0, 0.0, distance_mm]), CAMERA, np.zeros(4))
    points = points.reshape(-1, 2)
    normalized = np.zeros((478, 3), dtype=np.float32)
    for row, index in enumerate(POSE_LANDMARK_INDICES):
        normalized[index, 0] = points[row, 0] / WIDTH
        normalized[index, 1] = points[row, 1] / HEIGHT
    return points, FaceLandmarks(normalized, WIDTH, HEIGHT)


class TestHeadPoseEstimator:
    @pytest.mark.parametrize(
        "yaw, pitch, roll",
        [(0, 0, 0), (15, 0, 0), (-25, 0, 0), (0, 15, 0), (0, -20, 0), (30, -10, 5), (-40, 20, -8)],
    )
    def test_recovers_known_rotation(self, yaw: float, pitch: float, roll: float) -> None:
        _, landmarks = project_face(yaw, pitch, roll)
        pose = HeadPoseEstimator().estimate(landmarks)
        assert pose is not None
        # The estimator flips yaw/pitch signs into user-friendly conventions (see below).
        assert pose.yaw == pytest.approx(-yaw, abs=0.5)
        assert pose.pitch == pytest.approx(-pitch, abs=0.5)
        assert pose.roll == pytest.approx(roll, abs=0.5)

    def test_positive_yaw_means_nose_moves_to_image_right(self) -> None:
        # Raw camera yaw -20 moves the nose to the image right (verified via projection).
        points, landmarks = project_face(yaw=-20, pitch=0)
        nose_x, eye_mid_x = points[0, 0], (points[2, 0] + points[3, 0]) / 2
        assert nose_x > eye_mid_x
        pose = HeadPoseEstimator().estimate(landmarks)
        assert pose is not None and pose.yaw > 15

    def test_negative_pitch_means_looking_down(self) -> None:
        # Raw camera pitch +20 = nose pointing down: the nose sits lower relative to the eyes.
        points_down, landmarks = project_face(yaw=0, pitch=20)
        points_level, _ = project_face(yaw=0, pitch=0)
        eye_y = lambda p: (p[2, 1] + p[3, 1]) / 2  # noqa: E731
        assert points_down[0, 1] - eye_y(points_down) > points_level[0, 1] - eye_y(points_level)
        pose = HeadPoseEstimator().estimate(landmarks)
        assert pose is not None and pose.pitch < -15

    def test_stable_under_landmark_jitter(self) -> None:
        rng = np.random.default_rng(42)
        estimator = HeadPoseEstimator()
        yaws = []
        for _ in range(100):
            points, _ = project_face(0, 0)
            noisy = points + rng.normal(0, 0.75, points.shape)  # < 1 px of landmark noise
            normalized = np.zeros((478, 3), dtype=np.float32)
            for row, index in enumerate(POSE_LANDMARK_INDICES):
                normalized[index, :2] = noisy[row] / [WIDTH, HEIGHT]
            pose = estimator.estimate(FaceLandmarks(normalized, WIDTH, HEIGHT))
            assert pose is not None
            yaws.append(pose.yaw)
        assert abs(np.mean(yaws)) < 1.0
        assert np.std(yaws) < 1.5

    def test_degenerate_landmarks_do_not_crash(self) -> None:
        zeros = FaceLandmarks(np.zeros((478, 3), dtype=np.float32), WIDTH, HEIGHT)
        result = HeadPoseEstimator().estimate(zeros)  # all points identical: unsolvable
        assert result is None or isinstance(result, HeadPose)

    def test_euler_decomposition_of_identity(self) -> None:
        assert rotation_matrix_to_euler(np.eye(3)) == pytest.approx((0.0, 0.0, 0.0))


# --------------------------------------------------------------------------- #
# Attention state machine
# --------------------------------------------------------------------------- #
FPS = 10
DT = 1.0 / FPS
FACING = HeadPose(yaw=0.0, pitch=0.0)
TURNED = HeadPose(yaw=50.0, pitch=0.0)  # well beyond the 30 degree yaw limit


def config(**overrides: float) -> AttentionConfig:
    """Deterministic test config: no pose smoothing and no calibration unless requested."""
    base = dict(
        yaw_threshold_deg=30.0,
        pitch_threshold_deg=25.0,
        look_away_seconds=2.0,
        recover_seconds=0.5,
        no_face_seconds=1.5,
        pose_smoothing=1.0,
        calibration_seconds=0.0,
    )
    base.update(overrides)
    return AttentionConfig(**base)  # type: ignore[arg-type]


def feed(tracker: AttentionTracker, pose: HeadPose | None, seconds: float, start: float):
    """Feed ``pose`` at 10 fps for ``seconds``; return (statuses, next_time)."""
    statuses = []
    steps = round(seconds * FPS)
    for i in range(steps):
        statuses.append(tracker.update(pose, start + i * DT))
    return statuses, start + steps * DT


def focused_tracker(**overrides: float) -> tuple[AttentionTracker, float]:
    tracker = AttentionTracker(config(**overrides))
    _, t = feed(tracker, FACING, 1.0, 0.0)
    assert tracker.update(FACING, t).state is AttentionState.FOCUSED
    return tracker, t + DT


class TestAttentionTransitions:
    def test_starts_without_claiming_focus(self) -> None:
        tracker = AttentionTracker(config())
        assert tracker.update(None, 0.0).state is AttentionState.NO_FACE

    def test_becomes_focused_after_recover_time(self) -> None:
        tracker = AttentionTracker(config(recover_seconds=0.5))
        statuses, _ = feed(tracker, FACING, 1.0, 0.0)
        assert statuses[0].state is AttentionState.NO_FACE  # not yet: hysteresis
        assert statuses[-1].state is AttentionState.FOCUSED

    def test_brief_look_away_is_ignored(self) -> None:
        tracker, t = focused_tracker(look_away_seconds=2.0)
        statuses, t = feed(tracker, TURNED, 1.0, t)  # 1 s < 2 s
        after, _ = feed(tracker, FACING, 0.5, t)
        assert all(s.state is AttentionState.FOCUSED for s in statuses + after)
        assert statuses[-1].facing_screen is False  # the raw check flips immediately...

    def test_sustained_look_away_becomes_looking_away(self) -> None:
        tracker, t = focused_tracker(look_away_seconds=2.0)
        statuses, _ = feed(tracker, TURNED, 3.0, t)
        first = next(s for s in statuses if s.state is AttentionState.LOOKING_AWAY)
        assert first.away_duration_s >= 2.0
        assert statuses[-1].state is AttentionState.LOOKING_AWAY

    def test_small_head_movement_is_not_distraction(self) -> None:
        tracker, t = focused_tracker()
        glance = HeadPose(yaw=20.0, pitch=-15.0)  # inside the 30 / 25 degree limits
        statuses, _ = feed(tracker, glance, 10.0, t)
        assert all(s.state is AttentionState.FOCUSED for s in statuses)

    def test_looking_down_beyond_pitch_limit_counts(self) -> None:
        tracker, t = focused_tracker(look_away_seconds=1.0)
        statuses, _ = feed(tracker, HeadPose(yaw=0.0, pitch=-40.0), 2.0, t)
        assert statuses[-1].state is AttentionState.LOOKING_AWAY

    def test_recovery_needs_continuous_facing(self) -> None:
        tracker, t = focused_tracker(look_away_seconds=1.0, recover_seconds=0.5)
        _, t = feed(tracker, TURNED, 1.5, t)
        assert tracker.update(TURNED, t).state is AttentionState.LOOKING_AWAY
        t += DT
        early, t = feed(tracker, FACING, 0.3, t)  # shorter than recover_seconds
        assert early[-1].state is AttentionState.LOOKING_AWAY
        late, _ = feed(tracker, FACING, 0.5, t)
        assert late[-1].state is AttentionState.FOCUSED

    def test_interrupted_look_away_restarts_the_timer(self) -> None:
        tracker, t = focused_tracker(look_away_seconds=2.0)
        _, t = feed(tracker, TURNED, 1.5, t)
        _, t = feed(tracker, FACING, 0.2, t)  # glance back
        statuses, _ = feed(tracker, TURNED, 1.5, t)  # 1.5 s again: still < 2 s
        assert all(s.state is AttentionState.FOCUSED for s in statuses)

    def test_short_face_dropout_keeps_state(self) -> None:
        tracker, t = focused_tracker(no_face_seconds=1.5)
        statuses, _ = feed(tracker, None, 1.0, t)
        assert all(s.state is AttentionState.FOCUSED for s in statuses)

    def test_long_absence_becomes_no_face_then_recovers(self) -> None:
        tracker, t = focused_tracker(no_face_seconds=1.5, recover_seconds=0.5)
        statuses, t = feed(tracker, None, 2.0, t)
        assert statuses[-1].state is AttentionState.NO_FACE
        assert statuses[-1].face_missing_s >= 1.5
        back, _ = feed(tracker, FACING, 1.0, t)
        assert back[-1].state is AttentionState.FOCUSED

    def test_thresholds_can_change_while_running(self) -> None:
        tracker, t = focused_tracker(yaw_threshold_deg=30.0, look_away_seconds=1.0)
        moderate = HeadPose(yaw=35.0, pitch=0.0)
        assert feed(tracker, moderate, 2.0, t)[0][-1].state is AttentionState.LOOKING_AWAY
        tracker.update_config(config(yaw_threshold_deg=45.0, look_away_seconds=1.0))
        assert feed(tracker, moderate, 1.0, t + 5)[0][-1].facing_screen is True

    def test_pose_smoothing_damps_a_single_spike(self) -> None:
        tracker = AttentionTracker(config(pose_smoothing=0.2))
        feed(tracker, FACING, 1.0, 0.0)
        spike = tracker.update(HeadPose(yaw=60.0, pitch=0.0), 1.0)
        assert spike.yaw == pytest.approx(12.0)  # 0.2 * 60 + 0.8 * 0
        assert spike.facing_screen is True


class TestCalibration:
    def test_calibration_removes_constant_bias(self) -> None:
        # A user who naturally reads at pitch -15 (webcam above the screen).
        natural = HeadPose(yaw=0.0, pitch=-15.0)
        tracker = AttentionTracker(config(calibration_seconds=2.0, pitch_threshold_deg=10.0))
        tracker.start_calibration()
        statuses, t = feed(tracker, natural, 3.0, 0.0)
        assert tracker.calibrating is False
        assert statuses[-1].pitch == pytest.approx(0.0, abs=1e-6)
        # Without calibration -15 would exceed the 10 degree limit; now it is "facing".
        assert statuses[-1].facing_screen is True
        # Looking down 20 degrees further is measured relative to the reference.
        down = tracker.update(HeadPose(yaw=0.0, pitch=-35.0), t)
        assert down.pitch == pytest.approx(-20.0, abs=1e-6)
        assert down.facing_screen is False

    def test_head_direction_is_not_judged_while_calibrating(self) -> None:
        tracker = AttentionTracker(config(calibration_seconds=5.0, look_away_seconds=0.5))
        tracker.start_calibration()
        statuses, _ = feed(tracker, TURNED, 2.0, 0.0)
        assert all(s.calibrating and s.state is not AttentionState.LOOKING_AWAY for s in statuses)

    def test_calibration_window_starts_at_first_face(self) -> None:
        tracker = AttentionTracker(config(calibration_seconds=1.0))
        tracker.start_calibration()
        _, t = feed(tracker, None, 5.0, 0.0)  # no face yet: the window must not run out
        assert tracker.calibrating is True
        feed(tracker, FACING, 1.5, t)
        assert tracker.calibrating is False

    def test_calibration_uses_median_so_outliers_do_not_matter(self) -> None:
        tracker = AttentionTracker(config(calibration_seconds=1.0))
        tracker.start_calibration()
        poses = [HeadPose(0.0, -10.0)] * 8 + [HeadPose(0.0, -80.0)]  # one wild sample
        t = 0.0
        for pose in poses:
            tracker.update(pose, t)
            t += 0.15
        assert tracker.calibrating is False
        assert tracker.update(HeadPose(0.0, -10.0), t).pitch == pytest.approx(0.0, abs=1e-6)

    def test_implausible_poses_are_ignored(self) -> None:
        # Regression: a live test calibrated "yaw offset 43.9 deg" because someone crossing
        # the frame at an angle was sampled.  Strongly turned heads must not become the baseline.
        tracker = AttentionTracker(config(calibration_seconds=1.0))
        tracker.start_calibration()
        t = 0.0
        for pose in [HeadPose(60.0, 0.0)] * 10 + [HeadPose(2.0, -12.0)] * 10:
            tracker.update(pose, t)
            t += 0.15
        assert tracker.calibrating is False
        status = tracker.update(HeadPose(2.0, -12.0), t)
        assert status.yaw == pytest.approx(0.0, abs=1e-6)
        assert status.pitch == pytest.approx(0.0, abs=1e-6)

    def test_gives_up_instead_of_staying_blind_forever(self) -> None:
        tracker = AttentionTracker(config(calibration_seconds=1.0))
        tracker.start_calibration()
        statuses, _ = feed(tracker, TURNED, 4.0, 0.0)  # never a usable pose
        assert tracker.calibrating is False  # abandoned after 3 windows
        assert statuses[-1].yaw == pytest.approx(50.0)  # offset stayed at zero
        assert statuses[-1].facing_screen is False  # and head direction is judged again
        assert statuses[-1].calibration_failed is True  # surfaced to the UI, never silent

    def test_manual_recalibration_accepts_an_off_axis_desk(self) -> None:
        # Screen far to the side of the webcam: the user's "looking at the screen" yaw is 50 degrees.
        # The automatic (strict) mode rejects that, but an explicit Recalibrate must accept it.
        tracker = AttentionTracker(config(calibration_seconds=1.0))
        tracker.start_calibration(strict=False)
        feed(tracker, TURNED, 2.0, 0.0)
        assert tracker.calibrating is False
        status = tracker.update(TURNED, 3.0)
        assert status.yaw == pytest.approx(0.0, abs=1e-6)
        assert status.facing_screen is True
        assert status.calibration_failed is False

    def test_failure_flag_clears_on_the_next_calibration(self) -> None:
        tracker = AttentionTracker(config(calibration_seconds=1.0))
        tracker.start_calibration()
        feed(tracker, TURNED, 4.0, 0.0)
        tracker.start_calibration(strict=False)
        assert tracker.update(TURNED, 10.0).calibration_failed is False

    def test_disabled_when_zero_seconds(self) -> None:
        tracker = AttentionTracker(config(calibration_seconds=0.0))
        tracker.start_calibration()
        assert tracker.calibrating is False

    def test_reset_clears_calibration(self) -> None:
        tracker = AttentionTracker(config(calibration_seconds=1.0))
        tracker.start_calibration()
        feed(tracker, HeadPose(0.0, -15.0), 2.0, 0.0)
        tracker.reset()
        assert tracker.update(HeadPose(0.0, -15.0), 10.0).pitch == pytest.approx(-15.0)

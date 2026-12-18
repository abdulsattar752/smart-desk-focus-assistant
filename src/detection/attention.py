"""Head-pose estimation and attention-state tracking.

IMPORTANT -- what this module does and does not know
----------------------------------------------------
It estimates where the *head* is pointing (yaw = left/right, pitch = up/down)
from six facial landmarks.  That is only a proxy for attention: a user can look
at the screen while turning their head a little, or look away while keeping
their head still.  The result is therefore called an *estimate*; it is **not**
eye-gaze tracking and the app never claims to know what the user is looking at.

Two layers live here:

* :class:`HeadPoseEstimator` -- geometry: landmarks -> (yaw, pitch, roll) via
  OpenCV ``solvePnP`` against a generic 3D face model.
* :class:`AttentionTracker` -- a time-based state machine that converts a
  stream of poses into FOCUSED / LOOKING_AWAY / NO_FACE.  It takes the clock as
  an argument so it can be unit-tested deterministically.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

from src.detection.face_tracking import FaceLandmarks
from src.utils.config import AttentionConfig

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Generic 3D face model
# --------------------------------------------------------------------------- #
# Landmark indices (MediaPipe Face Mesh) paired with approximate 3D positions in
# millimetres.  Axes follow OpenCV's *camera* convention: x to the right, y
# DOWN, z AWAY from the camera, origin at the nose tip.  A face looking straight
# at the camera therefore has the identity rotation (yaw = pitch = roll = 0),
# which avoids the +/-180 degree wrap-around that y-up models suffer from.
#
# In MediaPipe indexing 33 / 61 sit on the image-left and 263 / 291 on the
# image-right, independent of whether the frame was mirrored.
_POSE_LANDMARKS: tuple[tuple[str, int, tuple[float, float, float]], ...] = (
    ("nose_tip", 1, (0.0, 0.0, 0.0)),
    ("chin", 152, (0.0, 330.0, 65.0)),
    ("eye_outer_image_left", 33, (-225.0, -170.0, 135.0)),
    ("eye_outer_image_right", 263, (225.0, -170.0, 135.0)),
    ("mouth_image_left", 61, (-150.0, 150.0, 125.0)),
    ("mouth_image_right", 291, (150.0, 150.0, 125.0)),
)
POSE_LANDMARK_INDICES: tuple[int, ...] = tuple(index for _, index, _ in _POSE_LANDMARKS)
MODEL_POINTS_3D = np.array([point for _, _, point in _POSE_LANDMARKS], dtype=np.float64)


@dataclass(frozen=True)
class HeadPose:
    """Head orientation in degrees.

    Attributes:
        yaw: Left/right turn.  Positive = nose moves towards the *right side of the
            (mirrored) preview image*, i.e. the user turns to their own right.
        pitch: Up/down tilt.  Positive = chin raised (looking up), negative = looking down.
        roll: Sideways tilt of the head (ear towards shoulder).  Not used for attention.
    """

    yaw: float
    pitch: float
    roll: float = 0.0


def rotation_matrix_to_euler(rotation: np.ndarray) -> tuple[float, float, float]:
    """Decompose a rotation matrix ``R = Rz(roll) @ Ry(yaw) @ Rx(pitch)`` into degrees.

    Returns:
        ``(yaw, pitch, roll)`` in degrees about the camera's y, x and z axes
        (before the sign flips applied in :meth:`HeadPoseEstimator.estimate`).
    """
    yaw = math.atan2(-rotation[2, 0], math.hypot(rotation[0, 0], rotation[1, 0]))
    pitch = math.atan2(rotation[2, 1], rotation[2, 2])
    roll = math.atan2(rotation[1, 0], rotation[0, 0])
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


class HeadPoseEstimator:
    """Estimates head yaw/pitch/roll from face landmarks using ``cv2.solvePnP``.

    The camera is approximated with a pinhole model whose focal length equals the
    frame width and whose optical centre is the image centre -- a standard
    assumption when the real intrinsics are unknown.  Absolute accuracy is
    therefore limited (a few degrees); that is why :class:`AttentionTracker`
    offers :meth:`~AttentionTracker.calibrate`.
    """

    def __init__(self) -> None:
        self._rvec: np.ndarray | None = None
        self._tvec: np.ndarray | None = None

    def reset(self) -> None:
        """Forget the previous solution (call when the face was lost)."""
        self._rvec = None
        self._tvec = None

    def estimate(self, landmarks: FaceLandmarks) -> HeadPose | None:
        """Estimate the head pose, or ``None`` if the solver fails."""
        image_points = landmarks.pixel_xy[list(POSE_LANDMARK_INDICES)].astype(np.float64)
        width, height = landmarks.frame_width, landmarks.frame_height
        focal = float(width)
        camera_matrix = np.array(
            [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        no_distortion = np.zeros((4, 1), dtype=np.float64)

        use_guess = self._rvec is not None and self._tvec is not None
        try:
            ok, rvec, tvec = cv2.solvePnP(
                MODEL_POINTS_3D,
                image_points,
                camera_matrix,
                no_distortion,
                self._rvec.copy() if use_guess else None,
                self._tvec.copy() if use_guess else None,
                use_guess,
                cv2.SOLVEPNP_ITERATIVE,
            )
        except cv2.error as exc:
            logger.debug("solvePnP failed: %s", exc)
            self.reset()
            return None
        if not ok or tvec[2, 0] <= 0:  # a face "behind" the camera is a failed solution
            self.reset()
            return None

        self._rvec, self._tvec = rvec, tvec
        rotation, _ = cv2.Rodrigues(rvec)
        yaw, pitch, roll = rotation_matrix_to_euler(rotation)
        # Both flips below were verified numerically against cv2.projectPoints
        # (see tests/test_attention.py): in raw camera axes a positive yaw moves the
        # nose towards the image LEFT and a positive pitch means "nose down".  We flip
        # them so positive yaw = nose towards the image right and positive pitch =
        # chin up, which is what people expect.
        return HeadPose(yaw=-yaw, pitch=-pitch, roll=roll)


# --------------------------------------------------------------------------- #
# Attention state machine
# --------------------------------------------------------------------------- #
class AttentionState(str, Enum):
    """Attention estimate derived from head direction and face presence."""

    FOCUSED = "FOCUSED"
    LOOKING_AWAY = "LOOKING_AWAY"
    NO_FACE = "NO_FACE"


@dataclass(frozen=True)
class AttentionStatus:
    """Result of one :meth:`AttentionTracker.update` call.

    Attributes:
        state: Current (debounced) attention state.
        yaw: Smoothed, calibrated yaw in degrees (``None`` when no pose is available).
        pitch: Smoothed, calibrated pitch in degrees (``None`` when no pose is available).
        facing_screen: Instantaneous check: is the head within the yaw/pitch
            limits?  ``None`` when there is no face.  This flips immediately;
            ``state`` only changes after the configured durations.
        away_duration_s: How long the head has continuously been outside the limits.
        face_missing_s: How long the face has continuously been missing.
        calibrating: True while the "looking at the screen" reference pose is
            being learned (head direction is not judged during that time).
        calibration_failed: True if the automatic calibration was abandoned
            because the head never faced roughly forward; press Recalibrate.
    """

    state: AttentionState
    yaw: float | None = None
    pitch: float | None = None
    facing_screen: bool | None = None
    away_duration_s: float = 0.0
    face_missing_s: float = 0.0
    calibrating: bool = False
    calibration_failed: bool = False


class AttentionTracker:
    """Debounced FOCUSED / LOOKING_AWAY / NO_FACE decisions.

    Rules (all durations are configurable):

    * The head is "facing the screen" while ``|yaw| <= yaw_threshold`` and
      ``|pitch| <= pitch_threshold`` (after calibration and smoothing).
    * Looking away only becomes **LOOKING_AWAY** after the head stays outside
      those limits for ``look_away_seconds`` -- small, brief movements are ignored.
    * Returning to **FOCUSED** needs ``recover_seconds`` of continuous facing
      (hysteresis, so the state does not flicker).
    * If the face disappears, the previous state is held for ``no_face_seconds``
      (detectors drop frames now and then); after that the state is **NO_FACE**.

    The tracker starts in NO_FACE: it does not claim focus until it has seen a face.

    Calibration: a generic 3D face model and a webcam that sits above the screen
    both bias the measured angles (a user reading the screen can read as
    "pitched down 15 degrees").  :meth:`start_calibration` therefore collects the
    head pose over a short window while the user looks at the screen and stores
    the *median* as the zero reference.

    Args:
        config: Angle limits and durations.
    """

    _MIN_CALIBRATION_SAMPLES = 5
    # A calibration pose far from straight-ahead is almost certainly NOT "looking at the
    # screen" (someone walking past, a head turned to talk to a colleague).  Such samples are
    # ignored.  The limits are generous because the generic face model adds its own bias.
    _MAX_CALIBRATION_YAW_DEG = 25.0
    _MAX_CALIBRATION_PITCH_DEG = 35.0
    _CALIBRATION_TIMEOUT_FACTOR = 3.0  # give up after this many calibration windows

    def __init__(self, config: AttentionConfig) -> None:
        self._config = config
        self._state = AttentionState.NO_FACE
        self._smoothed: tuple[float, float] | None = None  # raw (yaw, pitch), pre-calibration
        self._offset: tuple[float, float] = (0.0, 0.0)
        self._away_since: float | None = None
        self._facing_since: float | None = None
        self._missing_since: float | None = None
        self._calibrating = False
        self._calibration_strict = True
        self._calibration_failed = False
        self._calibration_started: float | None = None
        self._calibration_samples: list[tuple[float, float]] = []

    def update_config(self, config: AttentionConfig) -> None:
        """Apply new thresholds without resetting the current state."""
        self._config = config

    def reset(self) -> None:
        """Forget all state (including calibration) -- call when a new session starts."""
        self._state = AttentionState.NO_FACE
        self._smoothed = None
        self._offset = (0.0, 0.0)
        self._away_since = self._facing_since = self._missing_since = None
        self._calibrating = False
        self._calibration_failed = False
        self._calibration_started = None
        self._calibration_samples = []

    def start_calibration(self, strict: bool = True) -> None:
        """Begin learning the "looking at the screen" reference pose.

        The window (``calibration_seconds``) starts at the first frame that
        contains a face and the head direction is not judged until it ends.
        Args:
            strict: ``True`` (automatic, at session start) ignores implausible
                poses such as someone walking past; if too few usable samples
                arrive within three windows calibration is abandoned and the offset
                stays at zero, so a bad start can never disable the monitoring.
                ``False`` (the user pressed Recalibrate) accepts any pose, which
                supports desks where the screen is far off the camera axis.

        Does nothing if ``calibration_seconds`` is 0.
        """
        if self._config.calibration_seconds <= 0:
            return
        self._calibrating = True
        self._calibration_strict = strict
        self._calibration_failed = False
        self._calibration_started = None
        self._calibration_samples = []

    @property
    def calibrating(self) -> bool:
        """True while a calibration window is in progress."""
        return self._calibrating

    def update(self, pose: HeadPose | None, now: float) -> AttentionStatus:
        """Feed one frame and return the current attention status.

        Args:
            pose: Head pose for this frame, or ``None`` if no face was found.
            now: Current time in seconds (any monotonic clock).
        """
        cfg = self._config

        if pose is None:
            return self._on_face_missing(now)

        self._missing_since = None
        self._smoothed = self._smooth(pose)
        if self._calibrating:
            self._collect_calibration_sample(now)
        yaw = self._smoothed[0] - self._offset[0]
        pitch = self._smoothed[1] - self._offset[1]
        # While calibrating, assume the user is looking at the screen: the reference
        # pose is not known yet, so judging the angle would only produce false alarms.
        facing = self._calibrating or (
            abs(yaw) <= cfg.yaw_threshold_deg and abs(pitch) <= cfg.pitch_threshold_deg
        )

        if facing:
            self._away_since = None
            if self._facing_since is None:
                self._facing_since = now
            if self._state is not AttentionState.FOCUSED and now - self._facing_since >= cfg.recover_seconds:
                self._state = AttentionState.FOCUSED
        else:
            self._facing_since = None
            if self._away_since is None:
                self._away_since = now
            if now - self._away_since >= cfg.look_away_seconds:
                self._state = AttentionState.LOOKING_AWAY

        return AttentionStatus(
            state=self._state,
            yaw=yaw,
            pitch=pitch,
            facing_screen=facing,
            away_duration_s=(now - self._away_since) if self._away_since is not None else 0.0,
            calibrating=self._calibrating,
            calibration_failed=self._calibration_failed,
        )

    # ------------------------------------------------------------------ #
    def _collect_calibration_sample(self, now: float) -> None:
        """Record the current pose if plausible; finish or abandon the window when due."""
        assert self._smoothed is not None
        if self._calibration_started is None:
            self._calibration_started = now
        yaw, pitch = self._smoothed
        plausible = abs(yaw) <= self._MAX_CALIBRATION_YAW_DEG and abs(pitch) <= self._MAX_CALIBRATION_PITCH_DEG
        if plausible or not self._calibration_strict:
            self._calibration_samples.append(self._smoothed)

        elapsed = now - self._calibration_started
        window = self._config.calibration_seconds
        enough = len(self._calibration_samples) >= self._MIN_CALIBRATION_SAMPLES
        if elapsed >= window and enough:
            samples = np.array(self._calibration_samples)
            self._offset = (float(np.median(samples[:, 0])), float(np.median(samples[:, 1])))
            logger.info("Attention calibrated: yaw offset %.1f deg, pitch offset %.1f deg", *self._offset)
            self._finish_calibration()
        elif elapsed >= window * self._CALIBRATION_TIMEOUT_FACTOR:
            logger.warning(
                "Calibration abandoned: only %d usable samples (head too far from straight-ahead). "
                "Using no offset; press Recalibrate while looking at the screen.",
                len(self._calibration_samples),
            )
            self._offset = (0.0, 0.0)
            self._calibration_failed = True
            self._finish_calibration()

    def _finish_calibration(self) -> None:
        self._calibrating = False
        self._calibration_started = None
        self._calibration_samples = []

    def _on_face_missing(self, now: float) -> AttentionStatus:
        if self._missing_since is None:
            self._missing_since = now
        missing_for = now - self._missing_since
        self._facing_since = None
        self._away_since = None
        if missing_for >= self._config.no_face_seconds:
            self._state = AttentionState.NO_FACE
            self._smoothed = None  # the next face starts a fresh smoothing history
        return AttentionStatus(
            state=self._state,
            face_missing_s=missing_for,
            calibrating=self._calibrating,
            calibration_failed=self._calibration_failed,
        )

    def _smooth(self, pose: HeadPose) -> tuple[float, float]:
        """Exponential moving average of yaw/pitch to suppress landmark jitter."""
        if self._smoothed is None:
            return (pose.yaw, pose.pitch)
        alpha = self._config.pose_smoothing
        return (
            alpha * pose.yaw + (1.0 - alpha) * self._smoothed[0],
            alpha * pose.pitch + (1.0 - alpha) * self._smoothed[1],
        )

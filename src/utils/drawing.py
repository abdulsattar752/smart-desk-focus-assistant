"""Overlay drawing: face landmarks, hands, objects, phone boxes and the status HUD.

All functions draw **in place** on the BGR frame they receive and return it.
Nothing here makes decisions; it only visualises a
:class:`~src.core.focus_engine.FocusSnapshot`.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from src.core.focus_engine import FocusSnapshot, FocusState
from src.core.recognition import HandsStatus, RecognitionStatus, RecognizedObject
from src.detection.eye_tracking import LEFT_EYE_EAR_INDICES, RIGHT_EYE_EAR_INDICES
from src.detection.face_tracking import FaceLandmarks, face_connections
from src.detection.hand_object import Association
from src.detection.hand_tracking import FINGERTIP_INDICES, hand_connections
from src.detection.phone_detection import PhoneStatus

# BGR colours (OpenCV order).  They are the dashboard theme's colours (.streamlit/config.toml, "hacker terminal"
# palette), so the video and the page match; tests/test_drawing.py keeps the two in step.
GREEN = (65, 255, 0)  # #00ff41 neon green: face, held objects, "focused"
DIM_GREEN = (46, 143, 15)  # #0f8f2e the quiet face-mesh lines
RED = (92, 59, 255)  # #ff3b5c phone
AMBER = (46, 176, 255)  # #ffb02e distracted, near a hand
ORANGE = (61, 122, 255)  # #ff7a3d drowsy
GRAY = (150, 163, 138)  # #8aa396 no face, still confirming
WHITE = (245, 245, 245)
BLACK = (0, 0, 0)
SKY = (255, 230, 46)  # #2ee6ff cyan: hands (clearly different from the green face mesh)
VIOLET = (255, 107, 217)  # #d96bff unknown objects: unlike every other colour on screen (gray means "still confirming")

ASSOCIATION_COLORS: dict[Association, tuple[int, int, int]] = {
    Association.HELD: GREEN,
    Association.NEAR: AMBER,
    Association.NONE: SKY,
}
ASSOCIATION_WORDS: dict[Association, str] = {
    Association.HELD: "holding",
    Association.NEAR: "near hand",
    Association.NONE: "",
}

STATE_COLORS: dict[FocusState, tuple[int, int, int]] = {
    FocusState.FOCUSED: GREEN,
    FocusState.DISTRACTED: AMBER,
    FocusState.DROWSY: ORANGE,
    FocusState.PHONE_DETECTED: RED,
    FocusState.NO_FACE: GRAY,
}

_FONT = cv2.FONT_HERSHEY_SIMPLEX


@lru_cache(maxsize=1)
def _connections() -> dict[str, list[tuple[int, int]]]:
    """Landmark connection lists, loaded once (it imports MediaPipe)."""
    return face_connections()


def frame_scale(frame: np.ndarray) -> float:
    """How much to enlarge everything drawn on ``frame``: 1.0 up to 640 px wide, then in step with the width.

    The overlay's line widths, text sizes and distances are designed for a 640 px wide picture; on a 1280 px
    wide (HD) picture they are doubled so the text and boxes look the same size on screen.
    """
    return max(1.0, frame.shape[1] / 640.0)


def _px(value: float, k: float) -> int:
    """``value`` pixels at 640 px wide, scaled by ``k`` (at least 1 px)."""
    return max(1, round(value * k))


def put_text(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float = 0.55,
    color: tuple[int, int, int] = WHITE,
    thickness: int = 1,
) -> None:
    """Draw text with a dark outline so it stays readable on any background (sizes are for a 640 px wide picture)."""
    k = frame_scale(frame)
    scale, thickness = scale * k, _px(thickness, k)
    cv2.putText(frame, text, origin, _FONT, scale, BLACK, thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, origin, _FONT, scale, color, thickness, cv2.LINE_AA)


def draw_face_landmarks(frame: np.ndarray, landmarks: FaceLandmarks, eyes_closed: bool = False) -> np.ndarray:
    """Draw the face oval, brows, eyes, irises, lips and the six EAR points of each eye."""
    k = frame_scale(frame)
    points = landmarks.pixel_xy.astype(np.int32)
    eye_color = RED if eyes_closed else GREEN

    styles = {
        "oval": (DIM_GREEN, 1),
        "left_brow": (DIM_GREEN, 1),
        "right_brow": (DIM_GREEN, 1),
        "lips": (DIM_GREEN, 1),
        "nose": (DIM_GREEN, 1),
        "left_eye": (eye_color, 2),
        "right_eye": (eye_color, 2),
        "left_iris": (WHITE, 1),
        "right_iris": (WHITE, 1),
    }
    for name, connections in _connections().items():
        color, thickness = styles[name]
        segments = [points[[start, end]] for start, end in connections]
        cv2.polylines(frame, segments, isClosed=False, color=color, thickness=_px(thickness, k), lineType=cv2.LINE_AA)

    for index in (*LEFT_EYE_EAR_INDICES, *RIGHT_EYE_EAR_INDICES):
        cv2.circle(frame, tuple(points[index]), _px(2, k), eye_color, -1, cv2.LINE_AA)
    return frame


def draw_phone_boxes(frame: np.ndarray, phone: PhoneStatus) -> np.ndarray:
    """Draw phone boxes with confidence: red once confirmed, amber while still a candidate."""
    k = frame_scale(frame)
    color, label = (RED, "PHONE") if phone.confirmed else (AMBER, "phone?")
    for box in phone.boxes:
        cv2.rectangle(frame, (box.x1, box.y1), (box.x2, box.y2), color, _px(3 if phone.confirmed else 2, k))
        put_text(frame, f"{label} {box.confidence:.2f}", (box.x1, max(_px(16, k), box.y1 - _px(8, k))), 0.6, color, 2)
    return frame


def draw_hands(frame: np.ndarray, hands: HandsStatus) -> np.ndarray:
    """Draw each hand's skeleton (21 landmarks and their connections); fingertips get a larger dot."""
    k = frame_scale(frame)
    for hand in hands.hands:
        points = hand.pixel_xy.astype(np.int32)
        segments = [points[[start, end]] for start, end in hand_connections()]
        cv2.polylines(frame, segments, isClosed=False, color=SKY, thickness=_px(2, k), lineType=cv2.LINE_AA)
        for index, point in enumerate(points):
            tip = index in FINGERTIP_INDICES
            radius = _px(4 if tip else 2, k)
            cv2.circle(frame, (int(point[0]), int(point[1])), radius, WHITE if tip else SKY, -1, cv2.LINE_AA)
    return frame


def _object_label(obj: RecognizedObject) -> str:
    """``"Cup 80% - holding"``; a trailing ``?`` marks a *guess* (low confidence), never a confirmed name."""
    word = ASSOCIATION_WORDS[obj.association]
    mark = "?" if obj.uncertain and not obj.is_unknown else ""
    text = f"{obj.display_name}{mark} {obj.confidence:.0%}"
    return f"{text} - {word}" if word and obj.confirmed else text


def _label_chip(
    frame: np.ndarray, text: str, x: int, box_top: int, box_bottom: int, color: tuple[int, int, int]
) -> None:
    """A filled, dark-text label next to a box: below it, else above it, else inside its top edge.

    A solid chip stays readable on any background (a plain coloured string disappears on a bright
    wall) and the name is always attached to the object it describes.
    """
    height, width = frame.shape[:2]
    k = frame_scale(frame)
    font_scale, thickness = 0.55 * k, _px(1, k)
    (text_w, text_h), baseline = cv2.getTextSize(text, _FONT, font_scale, thickness)
    pad = _px(4, k)
    chip_w, chip_h = text_w + 2 * pad, text_h + baseline + 2 * pad
    left = max(0, min(x, width - chip_w))
    top = box_bottom + 1
    if top + chip_h > height:
        top = box_top - chip_h - 1
    if top < 0:
        top = max(0, min(box_top + 2, height - chip_h))
    cv2.rectangle(frame, (left, top), (left + chip_w, top + chip_h), color, -1)
    cv2.putText(frame, text, (left + pad, top + pad + text_h), _FONT, font_scale, BLACK, thickness, cv2.LINE_AA)


def draw_objects(frame: np.ndarray, recognition: RecognitionStatus) -> np.ndarray:
    """Draw recognised objects: name, confidence and how they relate to the hand.

    Green = held, amber = near the hand, cyan = seen on its own, violet = unknown object,
    gray = still being confirmed.  The name sits on a solid chip *below* the box so it never collides
    with the red phone label that is drawn above.
    """
    k = frame_scale(frame)
    margin = _px(3, k)
    for obj in (*recognition.candidates, *recognition.objects):
        x1, y1, x2, y2 = obj.box
        x1, y1, x2, y2 = x1 - margin, y1 - margin, x2 + margin, y2 + margin  # keep clear of the phone box on the same object
        if not obj.confirmed:
            color, thickness = GRAY, 1
        elif obj.is_unknown:
            color, thickness = VIOLET, 2
        else:
            color, thickness = ASSOCIATION_COLORS[obj.association], 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, _px(thickness, k))
        label = _object_label(obj) if obj.confirmed else f"{obj.display_name}? {obj.confidence:.0%}"
        _label_chip(frame, label, x1, y1, y2, color)
    return frame


def draw_viewfinder(frame: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    """Four corner brackets in ``color``, like a camera viewfinder (they only touch the edge of the picture)."""
    height, width = frame.shape[:2]
    k = frame_scale(frame)
    arm = min(_px(32, k), width // 6, height // 6)
    if arm < 8:  # a thumbnail: no room for a frame
        return frame
    inset, thickness = _px(6, k), _px(2, k)
    for step_x, x in ((1, inset), (-1, width - 1 - inset)):
        for step_y, y in ((1, inset), (-1, height - 1 - inset)):
            cv2.line(frame, (x, y), (x + step_x * arm, y), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + step_y * arm), color, thickness, cv2.LINE_AA)
    return frame


def draw_status_banner(frame: np.ndarray, snapshot: FocusSnapshot, fps: float | None = None) -> np.ndarray:
    """Draw the state chip (top-left) plus a few live numbers beneath it, and the viewfinder corners."""
    k = frame_scale(frame)
    color = STATE_COLORS[snapshot.state]
    draw_viewfinder(frame, color)
    label = snapshot.state.value
    chip_scale, chip_thickness = 0.8 * k, _px(2, k)
    (text_w, text_h), baseline = cv2.getTextSize(label, _FONT, chip_scale, chip_thickness)
    margin, pad = _px(10, k), _px(12, k)
    cv2.rectangle(frame, (margin, margin), (margin + text_w + 2 * pad, margin + text_h + baseline + _px(14, k)), color, -1)
    cv2.putText(frame, label, (margin + pad, margin + text_h + _px(7, k)), _FONT, chip_scale, BLACK, chip_thickness, cv2.LINE_AA)

    lines: list[str] = []
    if snapshot.eyes.ear is not None:
        lines.append(f"EAR {snapshot.eyes.ear:.2f}   blinks {snapshot.eyes.blink_count}")
    if snapshot.attention.yaw is not None and snapshot.attention.pitch is not None:
        lines.append(f"head yaw {snapshot.attention.yaw:+.0f}  pitch {snapshot.attention.pitch:+.0f}")
    recognition = snapshot.recognition
    if recognition.hands.enabled:
        lines.append(f"hands {recognition.hands.count}")
    if recognition.objects:
        lines.append(f"objects {len(recognition.objects)}")
    if recognition.primary is not None:
        lines.append(f"object: {recognition.primary.display_name} ({ASSOCIATION_WORDS[recognition.primary.association] or 'seen'})")
    if fps is not None:
        lines.append(f"{fps:.0f} FPS")
    y = margin + text_h + baseline + _px(38, k)
    for line in lines:
        put_text(frame, line, (_px(12, k), y), 0.5)
        y += _px(20, k)

    message, message_color = None, GREEN
    if snapshot.attention.calibrating:
        message = "Calibrating - look at your screen"
    elif snapshot.attention.calibration_failed:
        message, message_color = "Calibration skipped - press C while looking at your screen", AMBER
    if message:
        height, width = frame.shape[:2]
        (msg_w, _), _ = cv2.getTextSize(message, _FONT, 0.6 * k, _px(2, k))
        put_text(frame, message, (max(_px(8, k), (width - msg_w) // 2), height - _px(24, k)), 0.6, message_color, 2)
    return frame


def draw_overlay(
    frame: np.ndarray,
    snapshot: FocusSnapshot,
    fps: float | None = None,
    draw_landmarks: bool = True,
    show_hands: bool = True,
) -> np.ndarray:
    """Draw everything for one frame and return it.

    Args:
        frame: BGR frame to draw on (modified in place).
        snapshot: Engine result for this frame.
        fps: Optional measured frames per second to show.
        draw_landmarks: Draw the face mesh (set False for a cleaner picture).
        show_hands: Draw the hand skeletons (the object boxes are always drawn).
    """
    if draw_landmarks and snapshot.landmarks is not None:
        draw_face_landmarks(frame, snapshot.landmarks, eyes_closed=snapshot.eyes.eyes_closed)
    if show_hands:
        draw_hands(frame, snapshot.recognition.hands)
    draw_objects(frame, snapshot.recognition)
    draw_phone_boxes(frame, snapshot.phone)
    draw_status_banner(frame, snapshot, fps)
    return frame

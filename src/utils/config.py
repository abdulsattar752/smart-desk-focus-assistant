"""Central, validated configuration for the Smart Desk Focus Assistant.

Every tunable threshold in the project lives here, grouped into small frozen
dataclasses (one per subsystem).  Values are resolved in this order, highest
priority first:

1. Real environment variables (e.g. ``EYES_EAR_THRESHOLD=0.19``)
2. A ``.env`` file in the project root (copy ``.env.example`` to ``.env``)
3. The defaults declared below

The dataclasses are *frozen*: to change a value at runtime (the dashboard
sliders do this) build a modified copy with :meth:`Settings.updated`.  Each
copy is re-validated, and because the object is immutable it can be handed to
another thread safely.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, get_type_hints

logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
MODELS_DIR: Path = PROJECT_ROOT / "models"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
DEFAULT_ENV_FILE: Path = PROJECT_ROOT / ".env"


class ConfigError(ValueError):
    """Raised when a configuration value is missing, malformed or out of range."""


def resolve_path(path: str | Path) -> Path:
    """Return ``path`` as an absolute path, resolving relative paths from the project root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


# --------------------------------------------------------------------------- #
# Configuration sections
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CameraConfig:
    """Webcam capture settings."""

    index: int = 0
    width: int = 1280  # HD: about 45% more fine detail than 640x480 at the same on-screen size (measured on the dev webcam)
    height: int = 720
    target_fps: float = 15.0  # processing rate cap; keeps CPU usage reasonable
    mirror: bool = True  # selfie-style preview (also flips all overlays consistently)
    warmup_frames: int = 5  # frames discarded while auto-exposure settles
    auto_start: bool = True  # dashboard: open the camera as soon as the page loads (false = wait for Start)

    def __post_init__(self) -> None:
        _require(self.index >= 0, "CAMERA_INDEX must be >= 0")
        _require(160 <= self.width <= 3840, "CAMERA_WIDTH must be within 160..3840")
        _require(120 <= self.height <= 2160, "CAMERA_HEIGHT must be within 120..2160")
        _require(1.0 <= self.target_fps <= 60.0, "CAMERA_TARGET_FPS must be within 1..60")
        _require(self.warmup_frames >= 0, "CAMERA_WARMUP_FRAMES must be >= 0")


@dataclass(frozen=True)
class PictureConfig:
    """Automatic picture clean-up applied to every camera frame (brightness, colour, grain and sharpness).

    Many webcams leave the picture dark, dull and grainy indoors.  When this is on, each frame is
    metered and gently brightened toward ``brightness`` (keeping the blacks black), a strong colour cast
    is reduced, the colours are given a little more life and the grain a dark room produces is averaged
    away in the parts of the picture that are not moving.  ``sharpen`` only affects the picture
    *shown* in the dashboard.  It never moves anything (face landmarks, boxes and hands are all found
    on the corrected frame, so they line up).
    """

    enabled: bool = True
    brightness: float = 0.44  # target average brightness of the middle of the picture, 0..1 (0.44 = a normal indoor photo)
    color: float = 1.12  # colour strength: 1.0 = unchanged, above 1 = more vivid
    white_balance: bool = True  # reduce a strong colour cast (a yellow lamp, a blue screen glow)
    denoise: float = 0.6  # grain reduction in still areas: 0 = off, 0.9 = strongest (moving parts are never smoothed)
    sharpen: float = 0.5  # crispness of the dashboard preview: 0 = as captured, 1.5 = strongest (detectors are unaffected)

    def __post_init__(self) -> None:
        _require(0.25 <= self.brightness <= 0.70, "PICTURE_BRIGHTNESS must be within 0.25..0.70")
        _require(0.5 <= self.color <= 1.6, "PICTURE_COLOR must be within 0.5..1.6")
        _require(0.0 <= self.denoise <= 0.9, "PICTURE_DENOISE must be within 0..0.9")
        _require(0.0 <= self.sharpen <= 1.5, "PICTURE_SHARPEN must be within 0..1.5")


@dataclass(frozen=True)
class FaceConfig:
    """MediaPipe FaceLandmarker settings."""

    model_path: str = "models/face_landmarker.task"
    model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    )
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    draw_landmarks: bool = True

    def __post_init__(self) -> None:
        for name in ("min_detection_confidence", "min_presence_confidence", "min_tracking_confidence"):
            _require(0.0 < getattr(self, name) <= 1.0, f"FACE_{name.upper()} must be within (0, 1]")


@dataclass(frozen=True)
class EyeConfig:
    """Eye Aspect Ratio (EAR) thresholds and timing."""

    ear_threshold: float = 0.21  # EAR below this => eye considered closed
    reopen_hysteresis: float = 0.02  # EAR must exceed threshold + this to count as open again
    blink_max_seconds: float = 0.40  # closures shorter than this are ordinary blinks
    prolonged_closure_seconds: float = 1.5  # closed at least this long => drowsy
    smoothing_frames: int = 3  # moving-average window applied to EAR

    def __post_init__(self) -> None:
        _require(0.05 <= self.ear_threshold <= 0.45, "EYES_EAR_THRESHOLD must be within 0.05..0.45")
        _require(0.0 <= self.reopen_hysteresis <= 0.1, "EYES_REOPEN_HYSTERESIS must be within 0..0.1")
        _require(self.blink_max_seconds > 0, "EYES_BLINK_MAX_SECONDS must be > 0")
        _require(
            self.prolonged_closure_seconds > self.blink_max_seconds,
            "EYES_PROLONGED_CLOSURE_SECONDS must be greater than EYES_BLINK_MAX_SECONDS",
        )
        _require(1 <= self.smoothing_frames <= 15, "EYES_SMOOTHING_FRAMES must be within 1..15")


@dataclass(frozen=True)
class AttentionConfig:
    """Head-direction thresholds used to estimate whether the user faces the screen."""

    yaw_threshold_deg: float = 30.0  # left/right head turn tolerated before "looking away"
    pitch_threshold_deg: float = 25.0  # up/down head tilt tolerated before "looking away"
    look_away_seconds: float = 2.0  # must stay turned away this long to count as distracted
    recover_seconds: float = 0.5  # must face the screen this long to count as focused again
    no_face_seconds: float = 1.5  # face must be missing this long to declare NO FACE
    pose_smoothing: float = 0.4  # EMA weight of the newest pose sample (1.0 = no smoothing)
    calibration_seconds: float = 3.0  # at session start, learn the "looking at the screen" pose (0 = off)

    def __post_init__(self) -> None:
        _require(0.0 <= self.calibration_seconds <= 30.0, "ATTENTION_CALIBRATION_SECONDS must be within 0..30")
        _require(5.0 <= self.yaw_threshold_deg <= 89.0, "ATTENTION_YAW_THRESHOLD_DEG must be within 5..89")
        _require(5.0 <= self.pitch_threshold_deg <= 89.0, "ATTENTION_PITCH_THRESHOLD_DEG must be within 5..89")
        _require(self.look_away_seconds >= 0.0, "ATTENTION_LOOK_AWAY_SECONDS must be >= 0")
        _require(self.recover_seconds >= 0.0, "ATTENTION_RECOVER_SECONDS must be >= 0")
        _require(self.no_face_seconds >= 0.0, "ATTENTION_NO_FACE_SECONDS must be >= 0")
        _require(0.0 < self.pose_smoothing <= 1.0, "ATTENTION_POSE_SMOOTHING must be within (0, 1]")


@dataclass(frozen=True)
class PhoneConfig:
    """YOLOv8 mobile-phone detection settings."""

    enabled: bool = True
    model_name: str = "yolov8n.pt"  # nano model: smallest and fastest on CPU
    model_dir: str = "models"
    confidence: float = 0.35
    image_size: int = 480
    device: str = "cpu"
    inference_interval_seconds: float = 0.3  # run YOLO at most this often
    confirm_detections: int = 3  # consecutive positive runs needed to confirm a phone
    clear_detections: int = 3  # consecutive negative runs needed to clear it

    def __post_init__(self) -> None:
        _require(0.05 <= self.confidence <= 0.99, "PHONE_CONFIDENCE must be within 0.05..0.99")
        _require(64 <= self.image_size <= 1280, "PHONE_IMAGE_SIZE must be within 64..1280")
        _require(self.inference_interval_seconds >= 0.0, "PHONE_INFERENCE_INTERVAL_SECONDS must be >= 0")
        _require(self.confirm_detections >= 1, "PHONE_CONFIRM_DETECTIONS must be >= 1")
        _require(self.clear_detections >= 1, "PHONE_CLEAR_DETECTIONS must be >= 1")


# Everyday COCO classes that are small enough to be held or placed on a desk.  Large furniture
# (chair, tv, couch, ...) is left out on purpose: it would be "announced" all day without a hand
# anywhere near it.  Use OBJECTS_CLASSES=all to accept every COCO class except "person".
DEFAULT_OBJECT_CLASSES = (
    "cell phone,bottle,book,cup,laptop,keyboard,mouse,remote,scissors,clock,vase,wine glass,bowl,"
    "toothbrush,fork,knife,spoon,banana,apple,orange,sandwich,donut,cake,umbrella,handbag,backpack,"
    "teddy bear,hair drier,sports ball,frisbee"
)


@dataclass(frozen=True)
class HandsConfig:
    """MediaPipe HandLandmarker settings (hand tracking)."""

    enabled: bool = True
    model_path: str = "models/hand_landmarker.task"
    model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    )
    max_hands: int = 2  # track one or two hands
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    frame_interval: int = 1  # run the hand model on every Nth frame (1 = every frame; 2 halves its CPU cost)
    draw_landmarks: bool = True

    def __post_init__(self) -> None:
        _require(1 <= self.max_hands <= 2, "HANDS_MAX_HANDS must be 1 or 2")
        _require(self.frame_interval >= 1, "HANDS_FRAME_INTERVAL must be >= 1")
        for name in ("min_detection_confidence", "min_presence_confidence", "min_tracking_confidence"):
            _require(0.0 < getattr(self, name) <= 1.0, f"HANDS_{name.upper()} must be within (0, 1]")


@dataclass(frozen=True)
class ObjectsConfig:
    """Object recognition (YOLOv8 + hand association).  The YOLO model itself is configured in PHONE_*."""

    enabled: bool = True
    classes: str = DEFAULT_OBJECT_CLASSES  # comma-separated COCO class names, or "all"
    known_confidence: float = 0.45  # at or above this the object's name is shown
    candidate_confidence: float = 0.25  # between this and known_confidence: "Unknown Object" (only near a hand)
    sure_confidence: float = 0.60  # named objects below this are "uncertain": "this appears to be ..."
    inference_interval_seconds: float = 0.3  # run YOLO at most this often (shared with phone detection)
    confirm_detections: int = 2  # consecutive YOLO runs that must agree before an object is reported
    clear_detections: int = 3  # consecutive runs without it before it is forgotten
    hand_margin: float = 0.35  # "near the hand" zone: hand size times this, around the hand's box
    held_min_fingertips: int = 2  # fingertips that must lie inside the object's box to count as holding

    def __post_init__(self) -> None:
        _require(0.05 <= self.known_confidence <= 0.99, "OBJECTS_KNOWN_CONFIDENCE must be within 0.05..0.99")
        _require(
            0.05 <= self.candidate_confidence <= self.known_confidence,
            "OBJECTS_CANDIDATE_CONFIDENCE must be within 0.05..OBJECTS_KNOWN_CONFIDENCE",
        )
        _require(self.inference_interval_seconds >= 0.0, "OBJECTS_INFERENCE_INTERVAL_SECONDS must be >= 0")
        _require(self.confirm_detections >= 1, "OBJECTS_CONFIRM_DETECTIONS must be >= 1")
        _require(self.clear_detections >= 1, "OBJECTS_CLEAR_DETECTIONS must be >= 1")
        _require(
            self.known_confidence <= self.sure_confidence <= 0.99,
            "OBJECTS_SURE_CONFIDENCE must be within OBJECTS_KNOWN_CONFIDENCE..0.99",
        )
        _require(0.0 <= self.hand_margin <= 2.0, "OBJECTS_HAND_MARGIN must be within 0..2")
        _require(1 <= self.held_min_fingertips <= 5, "OBJECTS_HELD_MIN_FINGERTIPS must be within 1..5")
        _require(bool(self.classes.strip()), "OBJECTS_CLASSES must not be empty (use 'all' for every class)")


@dataclass(frozen=True)
class OpenVocabConfig:
    """Open-vocabulary recognition: a second, slower model that can name objects YOLOv8 was not trained on.

    YOLOv8 knows 80 classes and answers in milliseconds.  This tier asks a text-prompted detector
    (OWL-ViT by default) "which of these ~115 everyday things is in the picture?" about the area
    around your hand.  It runs in a separate low-priority process roughly every few seconds, so the
    camera loop is never blocked.  Scores are *not* calibrated probabilities: a name is only used when
    it is clearly ahead of the runner-up and is seen in several consecutive results.
    """

    enabled: bool = True
    model: str = "google/owlvit-base-patch32"  # Hugging Face repository id, or a local folder
    auto_download: bool = True  # fetch the model (about 600 MB, once) when it is not on this computer yet
    interval_seconds: float = 1.0  # minimum pause between two requests (an inference itself takes seconds)
    name_confidence: float = 0.45  # a name needs at least this score ...
    margin: float = 0.08  # ... and must beat the runner-up label by this much, otherwise it stays "unknown"
    candidate_confidence: float = 0.20  # a weaker hit in or near the hand is an "Unknown Object"
    sure_confidence: float = 0.60  # names below this are announced as a guess ("this appears to be ...")
    confirm_results: int = 2  # consecutive results that must agree before a name is used
    clear_results: int = 2  # consecutive results without it before it is forgotten
    max_age_seconds: float = 12.0  # an object is dropped this long after it was last seen
    crop_padding: float = 0.6  # the picture sent to the model: the hand plus this fraction of its size on every side
    skip_when_sure: bool = True  # do not spend CPU when YOLO already names a held object with high confidence
    threads: int = 2  # CPU threads for the model process (the camera loop keeps the rest)
    extra_labels: str = ""  # comma-separated names to add to the built-in vocabulary

    def __post_init__(self) -> None:
        _require(bool(self.model.strip()), "OPENVOCAB_MODEL must not be empty")
        _require(self.interval_seconds >= 0.0, "OPENVOCAB_INTERVAL_SECONDS must be >= 0")
        _require(0.05 <= self.name_confidence <= 0.99, "OPENVOCAB_NAME_CONFIDENCE must be within 0.05..0.99")
        _require(0.0 <= self.margin <= 0.9, "OPENVOCAB_MARGIN must be within 0..0.9")
        _require(
            0.05 <= self.candidate_confidence <= self.name_confidence,
            "OPENVOCAB_CANDIDATE_CONFIDENCE must be within 0.05..OPENVOCAB_NAME_CONFIDENCE",
        )
        _require(
            self.name_confidence <= self.sure_confidence <= 0.99,
            "OPENVOCAB_SURE_CONFIDENCE must be within OPENVOCAB_NAME_CONFIDENCE..0.99",
        )
        _require(self.confirm_results >= 1, "OPENVOCAB_CONFIRM_RESULTS must be >= 1")
        _require(self.clear_results >= 1, "OPENVOCAB_CLEAR_RESULTS must be >= 1")
        _require(self.max_age_seconds > 0.0, "OPENVOCAB_MAX_AGE_SECONDS must be > 0")
        _require(0.0 <= self.crop_padding <= 3.0, "OPENVOCAB_CROP_PADDING must be within 0..3")
        _require(1 <= self.threads <= 16, "OPENVOCAB_THREADS must be within 1..16")


@dataclass(frozen=True)
class AssistantConfig:
    """Spoken announcements about the recognised object ("You are holding a book.")."""

    voice_enabled: bool = True
    cooldown_seconds: float = 5.0  # the same announcement is not repeated within this time
    min_gap_seconds: float = 1.5  # minimum pause between two announcements of any kind
    repeat_after_seconds: float = 0.0  # 0 = say it once per appearance; > 0 = repeat while it stays in view
    announce_unknown: bool = True  # say "I can see an object in your hand, but I cannot identify it" for unclear objects
    user_name: str = "Abdul Sattar"  # the assistant addresses you by this name; empty = no name
    greet_first: bool = True  # the first announcement of a session starts with "Hello <name>," (unless it was welcomed already)
    welcome_enabled: bool = True  # say a spoken welcome with your name each time monitoring starts

    def __post_init__(self) -> None:
        _require(len(self.user_name) <= 60, "ASSISTANT_USER_NAME must be at most 60 characters")
        _require(
            all(ch.isprintable() for ch in self.user_name),
            "ASSISTANT_USER_NAME must not contain control characters",
        )
        _require(self.cooldown_seconds >= 0.0, "ASSISTANT_COOLDOWN_SECONDS must be >= 0")
        _require(self.min_gap_seconds >= 0.0, "ASSISTANT_MIN_GAP_SECONDS must be >= 0")
        _require(self.repeat_after_seconds >= 0.0, "ASSISTANT_REPEAT_AFTER_SECONDS must be >= 0")


LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


@dataclass(frozen=True)
class ChatConfig:
    """Talk to the assistant: ask by voice (or by typing) and it answers aloud.  Everything stays on this computer.

    * **Listening** uses the microphone only while you press *Ask by voice*, keeps the sound in memory and never
      saves it.  The speech is turned into text on this computer by a Whisper model (downloaded once).
    * **Answering**: questions about your focus, your session and what you are holding are answered from the live
      numbers.  Other questions go to a local AI model (Ollama) *if it is running*; the address must be this computer.
    """

    enabled: bool = True  # show the "Talk to the assistant" section (nothing listens until you press the button)
    speak_replies: bool = True  # say the answer aloud as well as showing it
    llm_enabled: bool = True  # open questions go to the local AI model when it is running (otherwise only the built-in answers)
    llm_url: str = "http://127.0.0.1:11434"  # Ollama's address; must be this computer
    llm_model: str = "llama3.2"
    llm_timeout_seconds: float = 90.0  # a slow computer needs a while for the first answer
    llm_max_words: int = 40  # spoken answers are kept short
    whisper_model: str = "openai/whisper-base.en"  # speech to text; "openai/whisper-tiny.en" is about 2x faster and a little less accurate
    whisper_auto_download: bool = True  # fetch the speech model once (about 280 MB) the first time you press Ask by voice
    whisper_dir: str = "models/huggingface"
    mic_index: int = -1  # -1 = the system default microphone
    wait_for_speech_seconds: float = 6.0  # give up if nothing is said within this time
    max_speech_seconds: float = 12.0  # stop listening after this long
    end_of_speech_seconds: float = 1.0  # a pause this long means you finished

    def __post_init__(self) -> None:
        from urllib.parse import urlparse

        parsed = urlparse(self.llm_url)
        _require(parsed.scheme in ("http", "https") and parsed.hostname is not None, "CHAT_LLM_URL must be a web address such as http://127.0.0.1:11434")
        _require(
            parsed.hostname in LOOPBACK_HOSTS,
            "CHAT_LLM_URL must point to this computer (127.0.0.1 or localhost): your questions are never sent to another computer",
        )
        _require(bool(self.llm_model.strip()), "CHAT_LLM_MODEL must not be empty")
        _require(bool(self.whisper_model.strip()), "CHAT_WHISPER_MODEL must not be empty")
        _require(1.0 <= self.llm_timeout_seconds <= 600.0, "CHAT_LLM_TIMEOUT_SECONDS must be within 1..600")
        _require(10 <= self.llm_max_words <= 120, "CHAT_LLM_MAX_WORDS must be within 10..120")
        _require(self.mic_index >= -1, "CHAT_MIC_INDEX must be -1 (default microphone) or a device number")
        _require(1.0 <= self.wait_for_speech_seconds <= 30.0, "CHAT_WAIT_FOR_SPEECH_SECONDS must be within 1..30")
        _require(2.0 <= self.max_speech_seconds <= 28.0, "CHAT_MAX_SPEECH_SECONDS must be within 2..28 (the speech model reads at most 30 s)")
        _require(0.3 <= self.end_of_speech_seconds <= 3.0, "CHAT_END_OF_SPEECH_SECONDS must be within 0.3..3")


@dataclass(frozen=True)
class ActivityConfig:
    """The detection gallery: a snapshot is saved when a new object appears in your hand.

    Snapshots stay in a local folder (git-ignored); nothing is uploaded.  By default only a crop
    around the hand and the object is saved - not the whole camera frame.
    """

    enabled: bool = True  # automatic snapshots on a new detection (switch off in the dashboard or here)
    folder: str = "activity"  # relative paths are resolved from the project folder
    only_in_hand: bool = True  # save objects held or near a hand; False also saves objects seen on their own
    full_frame: bool = False  # True saves the whole camera frame (includes your face) instead of a crop
    capture_cooldown_seconds: float = 10.0  # the same object is not saved again within this time
    min_gap_seconds: float = 1.0  # minimum pause between two snapshots of any kind
    jpeg_quality: int = 88
    max_images: int = 200  # the oldest snapshots are deleted beyond this, so the folder cannot grow forever

    def __post_init__(self) -> None:
        _require(bool(self.folder.strip()), "ACTIVITY_FOLDER must not be empty")
        _require(self.capture_cooldown_seconds >= 0.0, "ACTIVITY_CAPTURE_COOLDOWN_SECONDS must be >= 0")
        _require(self.min_gap_seconds >= 0.0, "ACTIVITY_MIN_GAP_SECONDS must be >= 0")
        _require(30 <= self.jpeg_quality <= 100, "ACTIVITY_JPEG_QUALITY must be within 30..100")
        _require(1 <= self.max_images <= 5000, "ACTIVITY_MAX_IMAGES must be within 1..5000")


@dataclass(frozen=True)
class AlertConfig:
    """Voice alert behaviour."""

    enabled: bool = True
    cooldown_seconds: float = 20.0  # minimum gap between two alerts of the same kind
    min_gap_seconds: float = 5.0  # minimum gap between alerts of any kind
    escalate_after_seconds: float = 20.0  # looking away this long => "Please focus" reminder
    speech_rate: int = 170  # words per minute
    volume: float = 1.0

    def __post_init__(self) -> None:
        _require(self.cooldown_seconds >= 0.0, "ALERTS_COOLDOWN_SECONDS must be >= 0")
        _require(self.min_gap_seconds >= 0.0, "ALERTS_MIN_GAP_SECONDS must be >= 0")
        _require(self.escalate_after_seconds >= 0.0, "ALERTS_ESCALATE_AFTER_SECONDS must be >= 0")
        _require(50 <= self.speech_rate <= 400, "ALERTS_SPEECH_RATE must be within 50..400")
        _require(0.0 <= self.volume <= 1.0, "ALERTS_VOLUME must be within 0..1")


@dataclass(frozen=True)
class SessionConfig:
    """Session bookkeeping.  Only numbers are stored; never images or video."""

    log_dir: str = "logs"
    save_summaries: bool = True  # append a JSON line per finished session to logs/sessions.jsonl
    max_recent_events: int = 50

    def __post_init__(self) -> None:
        _require(self.max_recent_events >= 1, "SESSION_MAX_RECENT_EVENTS must be >= 1")


@dataclass(frozen=True)
class Settings:
    """All configuration sections bundled together."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    picture: PictureConfig = field(default_factory=PictureConfig)
    face: FaceConfig = field(default_factory=FaceConfig)
    eyes: EyeConfig = field(default_factory=EyeConfig)
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    phone: PhoneConfig = field(default_factory=PhoneConfig)
    hands: HandsConfig = field(default_factory=HandsConfig)
    objects: ObjectsConfig = field(default_factory=ObjectsConfig)
    openvocab: OpenVocabConfig = field(default_factory=OpenVocabConfig)
    assistant: AssistantConfig = field(default_factory=AssistantConfig)
    chat: ChatConfig = field(default_factory=ChatConfig)
    activity: ActivityConfig = field(default_factory=ActivityConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    session: SessionConfig = field(default_factory=SessionConfig)

    def updated(self, section: str, **changes: Any) -> "Settings":
        """Return a copy with ``changes`` applied to one section (re-validated)."""
        try:
            current = getattr(self, section)
        except AttributeError as exc:
            raise ConfigError(f"Unknown settings section: {section!r}") from exc
        try:
            new_section = dataclasses.replace(current, **changes)
        except TypeError as exc:
            raise ConfigError(f"Invalid field for section {section!r}: {exc}") from exc
        return dataclasses.replace(self, **{section: new_section})


# --------------------------------------------------------------------------- #
# Loading from .env / environment
# --------------------------------------------------------------------------- #
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse a minimal ``KEY=VALUE`` file (comments, blank lines and quotes supported)."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ConfigError(f"{path.name}:{line_number}: expected KEY=VALUE, got {raw!r}")
        key, _, value = line.partition("=")
        value = value.strip()
        if value[:1] in {'"', "'"} and value[-1:] == value[:1] and len(value) >= 2:
            value = value[1:-1]
        elif " #" in value:  # strip trailing inline comment on unquoted values
            value = value.split(" #", 1)[0].strip()
        values[key.strip()] = value
    return values


def _coerce(raw: str, target_type: type, env_key: str) -> Any:
    """Convert a string from the environment into ``target_type``."""
    try:
        if target_type is bool:
            lowered = raw.strip().lower()
            if lowered in _TRUE:
                return True
            if lowered in _FALSE:
                return False
            raise ValueError("expected true/false")
        return target_type(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{env_key}={raw!r} is not a valid {target_type.__name__} ({exc})") from exc


def _build_section(section_cls: type, prefix: str, source: Mapping[str, str]) -> Any:
    hints = get_type_hints(section_cls)
    overrides: dict[str, Any] = {}
    for f in fields(section_cls):
        env_key = f"{prefix}_{f.name}".upper()
        if env_key in source and source[env_key] != "":
            overrides[f.name] = _coerce(source[env_key], hints[f.name], env_key)
    return section_cls(**overrides)


def load_settings(
    env_file: Path | None = DEFAULT_ENV_FILE,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Build :class:`Settings` from defaults, an optional ``.env`` file and the environment.

    Args:
        env_file: Path of the ``.env`` file, or ``None`` to skip it.
        environ: Mapping used instead of ``os.environ`` (handy in tests).

    Raises:
        ConfigError: if any value cannot be parsed or fails validation.
    """
    source: dict[str, str] = {}
    if env_file is not None:
        source.update(parse_env_file(env_file))
    source.update(os.environ if environ is None else environ)

    # Taken from Settings itself, so a section that is added there can never be forgotten here.
    sections = {f.name: f.default_factory for f in fields(Settings)}
    settings = Settings(**{name: _build_section(cls, name, source) for name, cls in sections.items()})
    logger.debug("Loaded settings: %s", settings)
    return settings

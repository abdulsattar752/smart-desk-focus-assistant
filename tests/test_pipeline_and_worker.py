"""Lifecycle tests for MonitoringPipeline and VisionWorker (fakes only: no webcam, no models)."""

from __future__ import annotations

import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from src.alerts.voice_alert import AlertType
from src.core.focus_engine import FocusEngine, FocusState
from src.core.pipeline import FrameResult, MonitoringPipeline
from src.core.recognition import RecognitionStatus
from src.core.session_manager import SessionManager, SessionStats
from src.core.worker import STATUS_ERROR, STATUS_IDLE, STATUS_RUNNING, VisionWorker
from src.detection.attention import HeadPose
from src.detection.phone_detection import PhoneStatus
from src.utils.camera import CameraError
from src.utils.config import Settings
from src.utils.drawing import GREEN
from tests.helpers import FakeClock, FakeRecognition, StubYolo, held_status, make_landmarks


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class FakeCamera:
    def __init__(self, log: list[str], fail_open: bool = False, fail_after: int | None = None) -> None:
        self.log, self.fail_open, self.fail_after = log, fail_open, fail_after
        self.reads, self.released = 0, 0
        self.backend_name = "fake"

    def open(self) -> None:
        self.log.append("camera.open")
        if self.fail_open:
            raise CameraError("no webcam found")

    def read(self) -> np.ndarray:
        self.reads += 1
        if self.fail_after is not None and self.reads > self.fail_after:
            raise CameraError("unplugged")
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def release(self) -> None:
        self.released += 1
        self.log.append("camera.release")


class FakeVoice:
    def __init__(self, log: list[str], available: bool = True) -> None:
        self.log, self._available = log, available
        self.notified: list[AlertType | None] = []
        self.enabled_calls: list[bool] = []
        self.configs: list[object] = []
        self.stopped = 0
        self.last_error = None if available else "no voices installed"
        self.last_alert = None
        self.said: list[str] = []  # sentences the voice assistant asked to speak
        self.say_ok = True  # False = "the speech engine is busy"

    @property
    def available(self) -> bool:
        return self._available

    def say(self, text: str) -> bool:
        if not self.say_ok:
            return False
        self.said.append(text)
        return True

    def start(self) -> bool:
        self.log.append("voice.start")
        return self._available

    def stop(self) -> None:
        self.stopped += 1
        self.log.append("voice.stop")

    def reset(self) -> None:
        pass

    def notify(self, alert: AlertType | None) -> bool:
        self.notified.append(alert)
        return alert is not None

    def set_enabled(self, enabled: bool) -> None:
        self.enabled_calls.append(enabled)

    def update_config(self, config: object) -> None:
        self.configs.append(config)


class FakeFace:
    def __init__(self, log: list[str]) -> None:
        self.log, self.closed = log, 0

    def detect(self, frame: np.ndarray, now: float):
        return make_landmarks(0.3, 0.3)

    def close(self) -> None:
        self.closed += 1
        self.log.append("engine.close")


class FakePose:
    pose = HeadPose(0.0, 0.0)

    def estimate(self, landmarks):
        return self.pose

    def reset(self) -> None:
        pass


class NoPhone:
    def load(self) -> None:
        pass

    def process(self, frame, now) -> PhoneStatus:
        return PhoneStatus()

    def update_config(self, config) -> None:
        pass

    def reset(self) -> None:
        pass


class LoggingEngine(FocusEngine):
    def load(self) -> list[str]:
        self._log.append("engine.load")
        return super().load()


def build(tmp_path: Path, **camera_kwargs: object):
    log: list[str] = []
    settings = (
        Settings()
        .updated("camera", target_fps=30.0)
        .updated("session", log_dir=str(tmp_path))
        .updated("face", draw_landmarks=False)  # avoids importing MediaPipe just to draw
        .updated("hands", enabled=False)  # hand / object recognition has its own tests (test_recognition.py)
        .updated("objects", enabled=False)
        .updated("attention", calibration_seconds=0.0, pose_smoothing=1.0, look_away_seconds=1.0, recover_seconds=0.2)
    )
    camera, voice, face, pose = FakeCamera(log, **camera_kwargs), FakeVoice(log), FakeFace(log), FakePose()
    clock = FakeClock()
    engine = LoggingEngine(settings, face_tracker=face, phone_monitor=NoPhone(), pose_estimator=pose)
    engine._log = log
    pipeline = MonitoringPipeline(
        settings, camera=camera, engine=engine, session=SessionManager(settings.session, clock=clock), voice=voice, clock=clock
    )
    return pipeline, camera, voice, face, pose, clock, log


@pytest.fixture(autouse=True)
def virtual_sleep(monkeypatch: pytest.MonkeyPatch):
    """Make the pipeline's frame-rate limiter advance the fake clock instead of really sleeping."""
    state = {}

    def install(clock: FakeClock) -> None:
        monkeypatch.setattr("src.core.pipeline.time.sleep", lambda seconds: clock.advance(seconds))
        state["clock"] = clock

    return install


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
class TestPipeline:
    def test_models_load_before_the_camera_opens(self, tmp_path: Path) -> None:
        pipeline, *_, log = build(tmp_path)
        pipeline.start()
        assert log.index("engine.load") < log.index("camera.open")
        assert pipeline.running

    def test_failed_camera_open_cleans_up_and_raises(self, tmp_path: Path) -> None:
        pipeline, camera, voice, face, *_ = build(tmp_path, fail_open=True)
        with pytest.raises(CameraError, match="no webcam"):
            pipeline.start()
        assert camera.released == 1 and voice.stopped == 1 and face.closed == 1
        assert not pipeline.running

    def test_missing_voice_is_a_warning_not_an_error(self, tmp_path: Path) -> None:
        pipeline, _, voice, *_ = build(tmp_path)
        voice._available = False
        voice.last_error = "Voice alerts unavailable: no voices installed"
        warnings = pipeline.start()
        assert any("no voices installed" in w for w in warnings)  # the reason reaches the UI
        assert pipeline.running  # and monitoring carries on silently

    def test_step_returns_an_annotated_frame_and_stats(self, tmp_path: Path, virtual_sleep) -> None:
        pipeline, _, _, _, _, clock, _ = build(tmp_path)
        virtual_sleep(clock)
        pipeline.start()
        results = [pipeline.step() for _ in range(15)]
        last = results[-1]
        assert isinstance(last, FrameResult)
        assert last.frame.shape == (480, 640, 3) and last.frame.any()  # the HUD was drawn onto the black frame
        assert last.snapshot.state is FocusState.FOCUSED
        assert last.stats.duration_s > 0 and last.stats.active
        assert last.voice_available

    def test_voice_is_asked_for_the_right_alert(self, tmp_path: Path, virtual_sleep) -> None:
        pipeline, _, voice, _, pose, clock, _ = build(tmp_path)
        virtual_sleep(clock)
        pipeline.start()
        for _ in range(10):
            pipeline.step()
        pose.pose = HeadPose(yaw=70.0, pitch=0.0)
        for _ in range(60):  # ~2 s at 30 fps: past the 1 s look-away limit
            pipeline.step()
        assert AlertType.LOOKING_AWAY in voice.notified
        assert voice.notified[0] is None  # focused frames: nothing to say

    def test_frame_rate_is_limited_to_the_target(self, tmp_path: Path, virtual_sleep) -> None:
        pipeline, _, _, _, _, clock, _ = build(tmp_path)
        virtual_sleep(clock)
        pipeline.start()
        t0 = clock()
        for _ in range(31):
            pipeline.step()
        assert (clock() - t0) == pytest.approx(30 / 30.0, abs=0.05)  # 30 intervals at 30 fps

    def test_stop_releases_everything_and_is_idempotent(self, tmp_path: Path, virtual_sleep) -> None:
        pipeline, camera, voice, face, _, clock, _ = build(tmp_path)
        virtual_sleep(clock)
        pipeline.start()
        pipeline.step()
        stats = pipeline.stop()
        pipeline.stop()
        assert isinstance(stats, SessionStats) and not stats.active
        assert camera.released >= 1 and voice.stopped >= 1 and face.closed >= 1
        assert not pipeline.running
        assert (tmp_path / "sessions.jsonl").exists()

    def test_camera_failure_during_a_session_propagates_but_stop_still_releases(self, tmp_path: Path, virtual_sleep) -> None:
        pipeline, camera, *_, clock, _ = build(tmp_path, fail_after=3)
        virtual_sleep(clock)
        pipeline.start()
        with pytest.raises(CameraError, match="unplugged"):
            for _ in range(10):
                pipeline.step()
        pipeline.stop()
        assert camera.released >= 1

    def test_apply_settings_reaches_voice_and_engine(self, tmp_path: Path) -> None:
        pipeline, _, voice, *_ = build(tmp_path)
        pipeline.start()
        new = pipeline.settings.updated("alerts", enabled=False, cooldown_seconds=5.0)
        pipeline.apply_settings(new)
        assert voice.enabled_calls[-1] is False
        assert voice.configs[-1] is new.alerts
        assert pipeline.settings is new


class TestPictureCleanUp:
    """Brightness / colour correction happens before any detector sees the frame."""

    DARK = 60

    @pytest.fixture
    def setup(self, tmp_path: Path, virtual_sleep):
        pipeline, camera, _, face, _, clock, _ = build(tmp_path)
        virtual_sleep(clock)
        camera.read = lambda: np.full((480, 640, 3), self.DARK, dtype=np.uint8)
        seen: list[float] = []
        original = face.detect
        face.detect = lambda frame, now: (seen.append(float(frame.mean())), original(frame, now))[1]
        return pipeline, seen

    def test_a_dark_camera_picture_is_brightened_before_detection(self, setup) -> None:
        pipeline, seen = setup
        pipeline.start()
        for _ in range(40):
            pipeline.step()
        assert seen[-1] > self.DARK + 30

    def test_switched_off_the_detectors_see_the_cameras_own_picture(self, setup) -> None:
        pipeline, seen = setup
        pipeline.apply_settings(pipeline.settings.updated("picture", enabled=False))
        pipeline.start()
        for _ in range(10):
            pipeline.step()
        assert all(mean == self.DARK for mean in seen)

    def test_the_frame_result_says_what_was_done(self, setup) -> None:
        pipeline, _ = setup
        pipeline.start()
        for _ in range(40):
            result = pipeline.step()
        assert result.picture is not None and result.picture.lift_percent > 20

    def test_the_switch_works_while_running(self, setup) -> None:
        pipeline, seen = setup
        pipeline.start()
        for _ in range(10):
            pipeline.step()
        assert seen[-1] > self.DARK
        pipeline.apply_settings(pipeline.settings.updated("picture", enabled=False))
        pipeline.step()
        assert seen[-1] == self.DARK
        pipeline.apply_settings(pipeline.settings.updated("picture", enabled=True))
        pipeline.step()
        assert seen[-1] > self.DARK

    def test_a_new_session_meters_the_scene_from_scratch(self, setup) -> None:
        pipeline, _ = setup
        pipeline._camera.read = lambda: np.full((480, 640, 3), self.DARK, dtype=np.uint8)
        pipeline.start()
        for _ in range(30):
            settled = pipeline.step()
        assert settled.picture.gamma < 0.8  # a clear lift for the dark room
        pipeline.stop()
        pipeline._camera.read = lambda: np.full((480, 640, 3), 190, dtype=np.uint8)  # next session: a bright room
        pipeline.start()
        first = pipeline.step()
        assert first.picture.gamma == 1.0  # metered afresh: not eased out of the previous session's lift


# --------------------------------------------------------------------------- #
# Voice assistant flow through the pipeline (scripted recognition results, fake voice)
# --------------------------------------------------------------------------- #
def build_assistant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, virtual_sleep, **assistant: object):
    """A pipeline whose recognition stage returns whatever the test scripts, with a recording voice."""
    StubYolo.instances.clear()
    monkeypatch.setattr("src.core.focus_engine.YoloDetector", StubYolo)
    log: list[str] = []
    settings = (
        Settings()
        .updated("camera", target_fps=30.0)
        .updated("session", log_dir=str(tmp_path))
        .updated("face", draw_landmarks=False)
        .updated("hands", draw_landmarks=False)
        .updated("attention", calibration_seconds=0.0, pose_smoothing=1.0)
        .updated("assistant", **{"user_name": "", "welcome_enabled": False, **assistant})  # name-free sentences, no start-up welcome unless a test asks
    )
    camera, voice, face, recognition = FakeCamera(log), FakeVoice(log), FakeFace(log), FakeRecognition()
    clock = FakeClock()
    virtual_sleep(clock)
    engine = LoggingEngine(settings, face_tracker=face, phone_monitor=NoPhone(), pose_estimator=FakePose(), recognition=recognition)
    engine._log = log
    pipeline = MonitoringPipeline(
        settings, camera=camera, engine=engine, session=SessionManager(settings.session, clock=clock), voice=voice, clock=clock
    )
    pipeline.start()
    return pipeline, voice, recognition, camera, log


def run_steps(pipeline: MonitoringPipeline, seconds: float, fps: int = 30) -> FrameResult:
    result = None
    for _ in range(round(seconds * fps)):
        result = pipeline.step()
    return result


class TestSpokenWelcome:
    """"Good afternoon, <name>. Welcome. ..." when monitoring starts, then objects are named as usual."""

    WELCOME_14 = (
        "Good afternoon, Abdul Sattar. Welcome. Are you ready to focus? "
        "Hold something in your hand and I will tell you what it is."
    )

    def make(self, tmp_path, monkeypatch, virtual_sleep, hour: int = 14, **assistant):
        pipeline, voice, recognition, *_ = build_assistant(
            tmp_path, monkeypatch, virtual_sleep, **{"user_name": "Abdul Sattar", "welcome_enabled": True, **assistant}
        )
        pipeline._wall_clock = lambda: datetime(2026, 12, 22, hour, 5)
        return pipeline, voice, recognition

    def test_the_welcome_is_the_first_thing_said_and_is_said_once(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, _ = self.make(tmp_path, monkeypatch, virtual_sleep)
        run_steps(pipeline, 3.0)
        assert voice.said == [self.WELCOME_14]

    @pytest.mark.parametrize(("hour", "word"), [(8, "Good morning"), (14, "Good afternoon"), (19, "Good evening"), (23, "Hello")])
    def test_it_follows_the_time_of_day(self, tmp_path, monkeypatch, virtual_sleep, hour: int, word: str) -> None:
        pipeline, voice, _ = self.make(tmp_path, monkeypatch, virtual_sleep, hour=hour)
        run_steps(pipeline, 1.0)
        assert voice.said[0].startswith(f"{word}, Abdul Sattar. Welcome.")

    def test_the_object_in_hand_is_named_right_after_without_a_second_hello(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition = self.make(tmp_path, monkeypatch, virtual_sleep)
        recognition.status = held_status("book")
        run_steps(pipeline, 3.0)
        assert voice.said == [self.WELCOME_14, "Abdul Sattar, you are holding a book."]

    def test_without_the_welcome_the_first_object_sentence_still_greets(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition = self.make(tmp_path, monkeypatch, virtual_sleep, welcome_enabled=False)
        recognition.status = held_status("book")
        run_steps(pipeline, 3.0)
        assert voice.said == ["Hello Abdul Sattar, you are holding a book."]

    def test_a_silent_voice_assistant_has_no_welcome(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, _ = self.make(tmp_path, monkeypatch, virtual_sleep, voice_enabled=False)
        run_steps(pipeline, 2.0)
        assert voice.said == []

    def test_a_busy_speech_engine_delays_the_welcome_instead_of_losing_it(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition = self.make(tmp_path, monkeypatch, virtual_sleep)
        voice.say_ok = False
        recognition.status = held_status("book")
        run_steps(pipeline, 1.0)
        assert voice.said == []
        voice.say_ok = True
        run_steps(pipeline, 2.0)
        assert voice.said[0] == self.WELCOME_14 and voice.said[1] == "Abdul Sattar, you are holding a book."

    def test_it_is_dropped_when_there_is_no_speech_engine(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition = self.make(tmp_path, monkeypatch, virtual_sleep)
        voice._available, voice.say_ok = False, False  # no engine: nothing can be said
        recognition.status = held_status("book")
        run_steps(pipeline, 2.0)
        assert voice.said == []
        voice._available, voice.say_ok = True, True  # the engine appears later: the start-up welcome is not replayed
        run_steps(pipeline, 2.0)
        assert not any("Welcome" in sentence for sentence in voice.said)

    def test_switching_the_welcome_off_while_it_waits_cancels_it(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, _ = self.make(tmp_path, monkeypatch, virtual_sleep)
        voice.say_ok = False
        run_steps(pipeline, 0.5)
        pipeline.apply_settings(pipeline.settings.updated("assistant", welcome_enabled=False))
        voice.say_ok = True
        run_steps(pipeline, 2.0)
        assert voice.said == []

    def test_it_does_not_promise_to_name_objects_when_hands_are_off(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, _ = self.make(tmp_path, monkeypatch, virtual_sleep)
        pipeline.apply_settings(pipeline.settings.updated("hands", enabled=False))
        run_steps(pipeline, 1.0)
        assert voice.said == ["Good afternoon, Abdul Sattar. Welcome. Are you ready to focus?"]

    def test_the_welcome_is_not_shown_as_the_last_object_announcement(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, _ = self.make(tmp_path, monkeypatch, virtual_sleep)
        result = run_steps(pipeline, 2.0)
        assert voice.said == [self.WELCOME_14] and result.last_announcement is None

    def test_a_voice_test_request_goes_before_the_welcome(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, _ = self.make(tmp_path, monkeypatch, virtual_sleep)
        pipeline.request_voice_test()
        run_steps(pipeline, 2.0)
        assert voice.said[0].startswith("Hello Abdul Sattar, this is a voice test") and voice.said[1] == self.WELCOME_14


class TestActivityCapture:
    """Through the whole pipeline: a new object in the hand is saved to the gallery once."""

    def test_a_held_object_is_saved_once_and_reported_in_the_frame_result(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, _, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep, user_name="Abdul Sattar")
        recognition.status = held_status("cell phone")
        last = run_steps(pipeline, 3.0)
        store = pipeline._activity.store
        records = store.records()
        assert len(records) == 1, "90 frames of the same object must give one snapshot"
        assert (records[0].label, records[0].association, records[0].status) == ("mobile phone", "held", "confirmed")
        assert records[0].sentence == "Abdul Sattar, you are holding a mobile phone."
        assert last.last_capture is not None and last.last_capture.id == records[0].id
        assert store.image_bytes(records[0])[:2] == b"\xff\xd8"

    def test_changing_objects_saves_each_one(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, _, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        for label in ("cell phone", "book", "cup"):
            recognition.status = held_status(label)
            run_steps(pipeline, 2.0)
        assert [r.label for r in pipeline._activity.store.records()] == ["cup", "book", "mobile phone"]

    def test_switching_capture_off_while_running_stops_saving(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, _, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        pipeline.apply_settings(pipeline.settings.updated("activity", enabled=False))
        recognition.status = held_status("book")
        last = run_steps(pipeline, 2.0)
        assert pipeline._activity.store.records() == [] and last.last_capture is None

    def test_capture_does_not_depend_on_the_voice_being_on(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep, voice_enabled=False)
        recognition.status = held_status("book")
        run_steps(pipeline, 2.0)
        assert voice.said == [] and len(pipeline._activity.store.records()) == 1

    def test_an_empty_hand_saves_nothing(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        run_steps(pipeline, 3.0)
        assert pipeline._activity.store.records() == []

    def test_the_saved_picture_starts_from_the_clean_frame(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        """The overlay (status banner, mesh) is drawn after the snapshot, so it must not be baked into it."""
        pipeline, _, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        pipeline.apply_settings(pipeline.settings.updated("activity", full_frame=True))
        recognition.status = held_status("book")
        last = run_steps(pipeline, 2.0)
        assert last.frame[10:40, 10:200].std() > 40, "premise: the live preview does have the status chip there"
        record = pipeline._activity.store.records()[0]
        import cv2
        import numpy as np

        saved = cv2.imdecode(np.frombuffer(pipeline._activity.store.image_bytes(record), np.uint8), cv2.IMREAD_COLOR)
        banner_region = saved[10:40, 10:200]  # where the state chip ("FOCUSED", ...) is drawn on the live preview
        assert banner_region.std() < 40, "the live status chip must not appear in the saved snapshot"


class TestVoiceAssistantFlow:
    def test_the_voice_test_speaks_even_when_the_assistant_is_switched_off(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition, *_ = build_assistant(
            tmp_path, monkeypatch, virtual_sleep, user_name="Abdul Sattar", voice_enabled=False
        )
        pipeline.request_voice_test()
        run_steps(pipeline, 1.0)
        assert len(voice.said) == 1 and voice.said[0].startswith("Hello Abdul Sattar, this is a voice test")
        run_steps(pipeline, 1.0)
        assert len(voice.said) == 1, "a test request is consumed once"

    def test_a_busy_speech_engine_delays_the_voice_test_instead_of_losing_it(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        voice.say_ok = False
        pipeline.request_voice_test()
        run_steps(pipeline, 1.0)
        assert voice.said == []
        voice.say_ok = True
        run_steps(pipeline, 0.5)
        assert len(voice.said) == 1 and "voice test" in voice.said[0]

    def test_the_voice_test_is_dropped_when_there_is_no_speech_engine(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        voice._available = False
        voice.say_ok = False
        pipeline.request_voice_test()
        run_steps(pipeline, 0.5)
        voice._available, voice.say_ok = True, True
        run_steps(pipeline, 0.5)
        assert voice.said == [], "no engine: the request must not pile up and fire later"

    def test_the_assistant_addresses_the_user_by_name_through_the_whole_pipeline(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep, user_name="Abdul Sattar")
        recognition.status = held_status("book")
        run_steps(pipeline, 2.0)
        assert voice.said == ["Hello Abdul Sattar, you are holding a book."]
        recognition.status = held_status("cup")
        run_steps(pipeline, 3.0)
        assert voice.said[-1] == "Abdul Sattar, you are holding a cup."

    def test_a_held_object_is_announced_once_not_on_every_frame(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        recognition.status = held_status("cell phone")
        last = run_steps(pipeline, 3.0)  # 90 frames
        assert voice.said == ["You are holding a mobile phone."]
        assert last.last_announcement is not None and last.last_announcement.text == voice.said[0]

    def test_a_voice_hold_keeps_the_app_quiet_and_nothing_is_lost(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        recognition.status = held_status("cell phone")
        pipeline.set_voice_hold(True)
        run_steps(pipeline, 3.0)
        assert voice.said == [] and voice.notified == [], "neither announcements nor alerts while a conversation is going on"
        pipeline.set_voice_hold(False)
        run_steps(pipeline, 1.0)
        assert voice.said == ["You are holding a mobile phone."], "the held-back announcement is made once the conversation is over"
        assert voice.notified, "alerts are decided again after the hold"

    def test_the_picture_is_still_analysed_and_recorded_during_a_hold(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        recognition.status = held_status("cell phone")
        pipeline.set_voice_hold(True)
        last = run_steps(pipeline, 2.0)
        assert last.snapshot.recognition.primary is not None and last.stats.active and voice.said == []

    def test_an_empty_hand_says_nothing(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        last = run_steps(pipeline, 3.0)
        assert voice.said == [] and last.last_announcement is None

    def test_changing_the_object_is_announced_immediately(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        recognition.status = held_status("cell phone")
        run_steps(pipeline, 2.0)
        recognition.status = held_status("bottle")
        run_steps(pipeline, 2.0)
        recognition.status = held_status("book")
        run_steps(pipeline, 2.0)
        assert voice.said == ["You are holding a mobile phone.", "You are holding a bottle.", "You are holding a book."]

    def test_the_cooldown_is_configurable_and_applies_to_the_same_object(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep, cooldown_seconds=5.0)
        shown, empty = held_status("cup"), RecognitionStatus()
        for _ in range(3):  # show the cup for 1 s, hide it for 1 s, three times: 6 s in total
            recognition.status = shown
            run_steps(pipeline, 1.0)
            recognition.status = empty
            run_steps(pipeline, 1.0)
        assert voice.said == ["You are holding a cup."], "re-showing the same cup inside 5 s must stay silent"
        recognition.status = shown
        run_steps(pipeline, 1.0)  # now ~6 s after the first announcement
        assert voice.said == ["You are holding a cup."] * 2

    def test_a_busy_speech_engine_delays_the_announcement_instead_of_losing_it(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        voice.say_ok = False
        recognition.status = held_status("book")
        busy = run_steps(pipeline, 1.0)
        assert voice.said == [] and busy.last_announcement is None, "nothing may be recorded as announced yet"
        voice.say_ok = True
        free = run_steps(pipeline, 0.2)
        assert voice.said == ["You are holding a book."] and free.last_announcement is not None

    def test_the_voice_assistant_switch_works_while_running(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        pipeline.apply_settings(pipeline.settings.updated("assistant", voice_enabled=False))
        recognition.status = held_status("cup")
        run_steps(pipeline, 2.0)
        assert voice.said == []
        pipeline.apply_settings(pipeline.settings.updated("assistant", voice_enabled=True))
        run_steps(pipeline, 0.5)
        assert voice.said == ["You are holding a cup."], "what is in the hand is announced once voice is back on"

    def test_the_assistant_and_the_focus_alerts_have_separate_switches(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        pipeline.apply_settings(pipeline.settings.updated("alerts", enabled=False))
        recognition.status = held_status("cup")
        run_steps(pipeline, 1.0)
        assert voice.said == ["You are holding a cup."]
        assert voice.enabled_calls[-1] is False

    def test_the_voice_assistant_is_silent_when_there_is_no_speech_engine(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        voice.say_ok = False  # what VoiceAlertManager.say does when no engine is running
        recognition.status = held_status("cup")
        last = run_steps(pipeline, 2.0)  # must not raise, must keep running
        assert pipeline.running and last.last_announcement is None

    def test_a_new_session_forgets_earlier_announcements(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, voice, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        recognition.status = held_status("cup")
        run_steps(pipeline, 1.0)
        pipeline.stop()
        pipeline.start()
        run_steps(pipeline, 0.5)
        assert voice.said == ["You are holding a cup."] * 2

    def test_one_camera_feeds_everything(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, _, _, camera, log = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        run_steps(pipeline, 1.0)
        assert log.count("camera.open") == 1 and camera.reads == 30
        pipeline.stop()
        assert camera.released == 1

    def test_the_overlay_draws_the_hand_and_the_object(self, tmp_path, monkeypatch, virtual_sleep) -> None:
        pipeline, _, recognition, *_ = build_assistant(tmp_path, monkeypatch, virtual_sleep)
        empty = run_steps(pipeline, 0.2).frame.copy()
        recognition.status = held_status("cup", box=(300, 200, 400, 300))
        with_cup = run_steps(pipeline, 0.2).frame
        # the green "held" rectangle is padded by 3 px, so its top-left corner is at (297, 197)
        assert tuple(with_cup[197, 350]) == GREEN and tuple(empty[197, 350]) == (0, 0, 0)


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
class FakePipeline:
    """Stands in for MonitoringPipeline; created inside the worker thread like the real one."""

    instances: list["FakePipeline"] = []

    def __init__(self, settings: Settings, fail_start: Exception | None = None, step_error: Exception | None = None) -> None:
        self.settings = settings
        self.fail_start, self.step_error = fail_start, step_error
        self.steps = 0
        self.stopped = 0
        self.applied: list[Settings] = []
        self.recalibrations = 0
        self.voice_tests = 0
        self.holds: list[bool] = []
        self.thread_name: str | None = None
        FakePipeline.instances.append(self)

    def start(self) -> list[str]:
        self.thread_name = threading.current_thread().name
        if self.fail_start:
            raise self.fail_start
        return ["demo warning"]

    def step(self):
        if self.step_error and self.steps >= 3:
            raise self.step_error
        time.sleep(0.002)
        self.steps += 1
        return f"frame-{self.steps}"

    def stop(self) -> SessionStats:
        self.stopped += 1
        return SessionStats(duration_s=1.0)

    def apply_settings(self, settings: Settings) -> None:
        self.applied.append(settings)

    def recalibrate(self) -> None:
        self.recalibrations += 1

    def request_voice_test(self) -> None:
        self.voice_tests += 1

    def set_voice_hold(self, hold: bool) -> None:
        self.holds.append(hold)


def wait_for(predicate, timeout: float = 3.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def make_worker(factory=FakePipeline, **kwargs) -> VisionWorker:
    FakePipeline.instances = []
    return VisionWorker(Settings(), pipeline_factory=factory, **kwargs)


class TestVisionWorker:
    def test_runs_on_its_own_thread_and_publishes_frames(self) -> None:
        worker = make_worker()
        assert worker.start()
        try:
            assert wait_for(lambda: worker.read().frame_id > 3)
            state = worker.read()
            assert state.status == STATUS_RUNNING and state.warnings == ("demo warning",)
            assert state.result is not None
            assert FakePipeline.instances[0].thread_name == "vision-worker"  # not the caller's thread
        finally:
            worker.stop()

    def test_stop_releases_the_pipeline_exactly_once(self) -> None:
        worker = make_worker()
        worker.start()
        wait_for(lambda: worker.read().frame_id > 1)
        worker.stop()
        worker.stop()
        state = worker.read()
        assert FakePipeline.instances[0].stopped == 1
        assert state.status == STATUS_IDLE and state.error is None
        assert state.final_stats is not None and state.result is None
        assert not worker.is_active

    def test_cannot_start_twice(self) -> None:
        worker = make_worker()
        assert worker.start()
        try:
            assert worker.start() is False
            assert len(FakePipeline.instances) == 1
        finally:
            worker.stop()

    def test_can_restart_after_stopping(self) -> None:
        worker = make_worker()
        worker.start()
        worker.stop()
        assert worker.start()
        try:
            assert wait_for(lambda: worker.read().status == STATUS_RUNNING)
            assert len(FakePipeline.instances) == 2
        finally:
            worker.stop()

    def test_settings_and_commands_are_applied_on_the_worker_thread(self) -> None:
        worker = make_worker()
        worker.start()
        try:
            wait_for(lambda: worker.read().status == STATUS_RUNNING)
            new = Settings().updated("eyes", ear_threshold=0.18)
            worker.update_settings(new)
            worker.request_recalibration()
            pipeline = FakePipeline.instances[0]
            assert wait_for(lambda: pipeline.applied and pipeline.recalibrations == 1)
            assert pipeline.applied[-1] is new
            time.sleep(0.05)
            assert pipeline.recalibrations == 1  # a request is consumed once, not repeated every frame
        finally:
            worker.stop()

    def test_a_voice_test_request_reaches_the_pipeline_once(self) -> None:
        worker = make_worker()
        worker.start()
        try:
            wait_for(lambda: worker.read().status == STATUS_RUNNING)
            worker.request_voice_test()
            pipeline = FakePipeline.instances[0]
            assert wait_for(lambda: pipeline.voice_tests == 1)
            time.sleep(0.05)
            assert pipeline.voice_tests == 1
        finally:
            worker.stop()

    def test_a_voice_hold_reaches_the_pipeline_only_when_it_changes(self) -> None:
        worker = make_worker()
        worker.start()
        try:
            wait_for(lambda: worker.read().status == STATUS_RUNNING)
            pipeline = FakePipeline.instances[0]
            time.sleep(0.05)
            assert pipeline.holds == [], "nothing is sent while nothing changes"
            worker.set_voice_hold(True)
            assert wait_for(lambda: pipeline.holds == [True])
            time.sleep(0.05)
            assert pipeline.holds == [True]
            worker.set_voice_hold(False)
            assert wait_for(lambda: pipeline.holds == [True, False])
        finally:
            worker.stop()

    def test_a_hold_set_before_the_camera_started_applies_when_it_does(self) -> None:
        worker = make_worker()
        worker.set_voice_hold(True)
        worker.start()
        try:
            assert wait_for(lambda: FakePipeline.instances and FakePipeline.instances[0].holds == [True])
        finally:
            worker.stop()

    def test_camera_error_at_start_is_reported_in_the_state(self) -> None:
        worker = make_worker(lambda s: FakePipeline(s, fail_start=CameraError("no webcam found")))
        worker.start()
        assert wait_for(lambda: worker.read().status == STATUS_ERROR)
        state = worker.read()
        assert "no webcam found" in (state.error or "")
        assert FakePipeline.instances[0].stopped == 1  # resources released even though start failed
        assert not worker.is_active

    def test_unexpected_crash_is_reported_not_swallowed(self) -> None:
        worker = make_worker(lambda s: FakePipeline(s, step_error=ValueError("bad frame")))
        worker.start()
        assert wait_for(lambda: worker.read().status == STATUS_ERROR)
        state = worker.read()
        assert "bad frame" in (state.error or "") and "Unexpected" in (state.error or "")
        assert FakePipeline.instances[0].stopped == 1
        assert state.result is not None  # the last good frame stays visible for diagnosis

    def test_worker_stops_itself_when_the_dashboard_goes_away(self) -> None:
        worker = make_worker(heartbeat_timeout_s=0.3)
        worker.start()
        assert wait_for(lambda: worker.read().frame_id > 1)
        # The UI stops calling read() (browser closed).  The camera must be released anyway.
        assert wait_for(lambda: not worker.is_active, timeout=3.0)
        assert FakePipeline.instances[0].stopped == 1

    def test_polling_keeps_the_worker_alive(self) -> None:
        worker = make_worker(heartbeat_timeout_s=0.3)
        worker.start()
        try:
            end = time.time() + 0.9
            while time.time() < end:
                worker.read()
                time.sleep(0.05)
            assert worker.is_active
        finally:
            worker.stop()

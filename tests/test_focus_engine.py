"""Unit tests for the focus engine: state priority, alert mapping and per-frame flow."""

from __future__ import annotations

import numpy as np
import pytest

from src.alerts.voice_alert import AlertType
from src.core.focus_engine import FocusEngine, FocusState, alert_for_state, resolve_state
from src.detection.attention import AttentionState, AttentionStatus, HeadPose
from src.detection.eye_tracking import EyeStatus
from src.detection.phone_detection import PhoneBox, PhoneModelError, PhoneStatus
from src.utils.config import AlertConfig, Settings
from tests.helpers import FakeRecognition, StubYolo, held_status, make_landmarks

F, D, Z, P, N = (
    FocusState.FOCUSED,
    FocusState.DISTRACTED,
    FocusState.DROWSY,
    FocusState.PHONE_DETECTED,
    FocusState.NO_FACE,
)


# --------------------------------------------------------------------------- #
# Pure decision functions
# --------------------------------------------------------------------------- #
def eyes(prolonged: bool = False) -> EyeStatus:
    return EyeStatus(ear=0.05 if prolonged else 0.3, eyes_closed=prolonged, prolonged_closure=prolonged)


def attention(state: AttentionState) -> AttentionStatus:
    return AttentionStatus(state=state)


def phone(confirmed: bool = False) -> PhoneStatus:
    return PhoneStatus(confirmed=confirmed)


@pytest.mark.parametrize(
    "prolonged, attn, phone_confirmed, expected",
    [
        (False, AttentionState.FOCUSED, False, F),
        (False, AttentionState.LOOKING_AWAY, False, D),
        (False, AttentionState.NO_FACE, False, N),
        (True, AttentionState.FOCUSED, False, Z),
        (True, AttentionState.LOOKING_AWAY, False, Z),  # drowsy outranks looking away
        (False, AttentionState.FOCUSED, True, P),
        (True, AttentionState.LOOKING_AWAY, True, P),  # phone outranks everything
        (False, AttentionState.NO_FACE, True, P),  # a phone held up while the face is lost is still a phone
    ],
)
def test_state_priority(prolonged: bool, attn: AttentionState, phone_confirmed: bool, expected: FocusState) -> None:
    assert resolve_state(eyes(prolonged), attention(attn), phone(phone_confirmed)) is expected


def test_alert_mapping_and_escalation() -> None:
    config = AlertConfig(escalate_after_seconds=20.0)
    assert alert_for_state(P, 0.0, config) is AlertType.PHONE
    assert alert_for_state(Z, 0.0, config) is AlertType.EYES_CLOSED
    assert alert_for_state(D, 5.0, config) is AlertType.LOOKING_AWAY
    assert alert_for_state(D, 20.0, config) is AlertType.FOCUS_REMINDER  # long distraction escalates
    assert alert_for_state(F, 100.0, config) is None
    assert alert_for_state(N, 100.0, config) is None  # silent when nobody is at the desk


# --------------------------------------------------------------------------- #
# Engine flow with fakes
# --------------------------------------------------------------------------- #
class FakeFaceTracker:
    def __init__(self) -> None:
        self.ear = 0.30
        self.visible = True
        self.closed = False

    def detect(self, frame: np.ndarray, now: float):
        return make_landmarks(self.ear, self.ear) if self.visible else None

    def close(self) -> None:
        self.closed = True


class FakePose:
    def __init__(self) -> None:
        self.pose: HeadPose | None = HeadPose(0.0, 0.0)

    def estimate(self, landmarks) -> HeadPose | None:
        return self.pose

    def reset(self) -> None:  # pragma: no cover - trivial
        pass


class FakePhone:
    def __init__(self) -> None:
        self.status = PhoneStatus()
        self.load_error: Exception | None = None
        self.process_error: Exception | None = None
        self.process_calls = 0
        self.loaded = False

    def load(self) -> None:
        if self.load_error:
            raise self.load_error
        self.loaded = True

    def process(self, frame: np.ndarray, now: float) -> PhoneStatus:
        self.process_calls += 1
        if self.process_error:
            raise self.process_error
        return self.status

    def update_config(self, config) -> None:  # pragma: no cover - trivial
        pass

    def reset(self) -> None:  # pragma: no cover - trivial
        self.status = PhoneStatus()


FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
DT = 0.1


def make_engine(**phone_kwargs: object):
    settings = (
        Settings()
        .updated("attention", calibration_seconds=0.0, pose_smoothing=1.0, look_away_seconds=2.0, recover_seconds=0.5)
        .updated("eyes", smoothing_frames=1, prolonged_closure_seconds=1.5)
        .updated("hands", enabled=False)  # hand / object recognition has its own tests (test_recognition.py)
        .updated("objects", enabled=False)
    )
    face, pose, phone_monitor = FakeFaceTracker(), FakePose(), FakePhone()
    engine = FocusEngine(settings, face_tracker=face, phone_monitor=phone_monitor, pose_estimator=pose)
    engine.start_session()
    return engine, face, pose, phone_monitor


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def run(self, engine: FocusEngine, seconds: float):
        snapshot = None
        for _ in range(round(seconds / DT)):
            snapshot = engine.process(FRAME, self.t)
            self.t += DT
        return snapshot


class TestEngineFlow:
    def test_becomes_focused_when_a_face_looks_at_the_screen(self) -> None:
        engine, *_ = make_engine()
        snapshot = Clock().run(engine, 2.0)
        assert snapshot.state is F and snapshot.face_present
        assert snapshot.eyes.ear == pytest.approx(0.30, abs=1e-3)

    def test_distracted_after_looking_away_long_enough_and_duration_counts_up(self) -> None:
        engine, _, pose, _ = make_engine()
        clock = Clock()
        clock.run(engine, 2.0)
        pose.pose = HeadPose(yaw=60.0, pitch=0.0)
        brief = clock.run(engine, 1.0)
        assert brief.state is F  # 1 s < 2 s limit: small movements are ignored
        distracted = clock.run(engine, 3.0)
        assert distracted.state is D
        assert distracted.state_duration_s == pytest.approx(2.0, abs=0.35)  # since the state flipped

    def test_prolonged_eye_closure_is_drowsy_but_a_blink_is_not(self) -> None:
        engine, face, _, _ = make_engine()
        clock = Clock()
        clock.run(engine, 2.0)
        face.ear = 0.05
        blink = clock.run(engine, 0.3)
        assert blink.state is F
        sleepy = clock.run(engine, 2.0)
        assert sleepy.state is Z
        face.ear = 0.30
        assert clock.run(engine, 1.0).state is F

    def test_confirmed_phone_wins(self) -> None:
        engine, _, _, phone_monitor = make_engine()
        clock = Clock()
        clock.run(engine, 2.0)
        phone_monitor.status = PhoneStatus(confirmed=True, boxes=(PhoneBox(0, 0, 9, 9, 0.7),), confidence=0.7)
        assert clock.run(engine, 0.2).state is P

    def test_no_face_after_grace_period(self) -> None:
        engine, face, _, _ = make_engine()
        clock = Clock()
        clock.run(engine, 2.0)
        face.visible = False
        assert clock.run(engine, 1.0).state is F  # dropout shorter than the 1.5 s grace
        snapshot = clock.run(engine, 1.5)
        assert snapshot.state is N and snapshot.face_present is False and snapshot.landmarks is None
        assert snapshot.eyes.ear is None  # a lost face must never look like closed eyes

    def test_processing_time_is_reported(self) -> None:
        engine, *_ = make_engine()
        assert Clock().run(engine, 0.1).processing_ms >= 0.0

    def test_start_session_resets_state(self) -> None:
        engine, face, *_ = make_engine()
        clock = Clock()
        clock.run(engine, 2.0)
        engine.start_session()
        assert clock.run(engine, 0.1).state is N  # must re-confirm focus after a restart

    def test_process_before_load_without_a_face_tracker_fails_clearly(self) -> None:
        engine = FocusEngine(Settings(), phone_monitor=FakePhone(), pose_estimator=FakePose())
        with pytest.raises(RuntimeError, match="load"):
            engine.process(FRAME, 0.0)

    def test_close_releases_the_face_tracker_once(self) -> None:
        engine, face, *_ = make_engine()
        engine.close()
        engine.close()
        assert face.closed


class TestPhoneFailureHandling:
    def test_missing_phone_model_is_a_warning_not_a_crash(self) -> None:
        engine, _, _, phone_monitor = make_engine()
        phone_monitor.load_error = PhoneModelError("could not download yolov8n.pt (offline)")
        warnings = engine.load()
        assert len(warnings) == 1 and "Phone detection is disabled" in warnings[0] and "offline" in warnings[0]
        snapshot = Clock().run(engine, 1.0)  # everything else keeps working
        assert snapshot.state in (F, N) and "offline" in (snapshot.phone_error or "")
        assert phone_monitor.process_calls == 0

    def test_an_inference_crash_disables_phone_detection_only(self) -> None:
        engine, _, _, phone_monitor = make_engine()
        phone_monitor.process_error = RuntimeError("CUDA out of memory")
        clock = Clock()
        snapshot = clock.run(engine, 2.0)
        assert snapshot.state is F  # eyes + attention unaffected
        assert phone_monitor.process_calls == 1  # not retried every frame
        assert "CUDA" in (snapshot.phone_error or "")

    def test_toggling_phone_detection_off_and_on_allows_a_retry(self) -> None:
        engine, _, _, phone_monitor = make_engine()
        phone_monitor.process_error = RuntimeError("boom")
        clock = Clock()
        clock.run(engine, 0.3)
        assert phone_monitor.process_calls == 1
        phone_monitor.process_error = None
        settings = engine.settings
        engine.apply_settings(settings.updated("phone", enabled=False))
        engine.apply_settings(settings.updated("phone", enabled=True))
        clock.run(engine, 0.3)
        assert phone_monitor.process_calls > 1
        assert engine.phone_error is None


# --------------------------------------------------------------------------- #
# Hand / object recognition inside the engine (fake recognition stage, stub YOLO)
# --------------------------------------------------------------------------- #
class PhoneWithSharedModel(FakePhone):
    """A phone monitor that supports the shared YOLO model (like the real ``PhoneMonitor``)."""

    def __init__(self) -> None:
        super().__init__()
        self.yolo: object | None = None

    def attach_yolo(self, yolo: object) -> None:
        self.yolo = yolo


@pytest.fixture
def stub_yolo(monkeypatch: pytest.MonkeyPatch):
    StubYolo.instances.clear()
    monkeypatch.setattr("src.core.focus_engine.YoloDetector", StubYolo)
    return StubYolo


def make_recognition_engine(phone_enabled: bool = True, objects_enabled: bool = True, **objects: object):
    settings = (
        Settings()
        .updated("attention", calibration_seconds=0.0, pose_smoothing=1.0)
        .updated("phone", enabled=phone_enabled, confidence=0.35, inference_interval_seconds=0.2)
        .updated("objects", enabled=objects_enabled, candidate_confidence=0.25, inference_interval_seconds=0.3, **objects)
    )
    face, pose, phone_monitor, recognition = FakeFaceTracker(), FakePose(), PhoneWithSharedModel(), FakeRecognition()
    engine = FocusEngine(settings, face_tracker=face, phone_monitor=phone_monitor, pose_estimator=pose, recognition=recognition)
    engine.start_session()
    return engine, phone_monitor, recognition


class TestRecognitionInEngine:
    def test_the_recognition_result_travels_in_the_snapshot_and_does_not_change_the_focus_state(self, stub_yolo) -> None:
        engine, _, recognition = make_recognition_engine()
        engine.load()
        recognition.status = held_status("cup")
        snapshot = Clock().run(engine, 2.0)
        assert snapshot.recognition.primary is not None and snapshot.recognition.primary.label == "cup"
        assert snapshot.state is F, "holding a cup is not a distraction"

    def test_a_held_phone_still_drives_the_phone_state_through_the_phone_monitor(self, stub_yolo) -> None:
        engine, phone_monitor, recognition = make_recognition_engine()
        engine.load()
        recognition.status = held_status("cell phone")
        phone_monitor.status = PhoneStatus(confirmed=True, boxes=(PhoneBox(0, 0, 9, 9, 0.7),), confidence=0.7)
        assert Clock().run(engine, 0.3).state is P

    def test_the_lifecycle_reaches_the_recognition_stage(self, stub_yolo) -> None:
        engine, _, recognition = make_recognition_engine()
        engine.load()
        engine.start_session()
        assert recognition.resets >= 2  # make_recognition_engine started one session already
        engine.close()
        engine.close()
        assert recognition.closed >= 1

    def test_load_warnings_from_recognition_are_passed_on(self, stub_yolo) -> None:
        engine, _, recognition = make_recognition_engine()
        recognition.warnings = ["Hand tracking is disabled: could not download hand_landmarker.task"]
        assert engine.load() == recognition.warnings

    def test_a_recognition_crash_is_contained_and_not_retried_every_frame(self, stub_yolo) -> None:
        engine, _, recognition = make_recognition_engine()
        engine.load()
        recognition.process_error = RuntimeError("tensor shape mismatch")
        clock = Clock()
        snapshot = clock.run(engine, 2.0)
        assert snapshot.state is F, "eyes and attention are unaffected"
        assert recognition.process_calls == 1
        assert "tensor shape" in (snapshot.recognition.error or "") and "tensor shape" in (engine.objects_error or "")
        assert snapshot.recognition.primary is None

    def test_toggling_object_recognition_off_and_on_allows_a_retry(self, stub_yolo) -> None:
        engine, _, recognition = make_recognition_engine()
        engine.load()
        recognition.process_error = RuntimeError("boom")
        clock = Clock()
        clock.run(engine, 0.3)
        recognition.process_error = None
        settings = engine.settings
        engine.apply_settings(settings.updated("objects", enabled=False))
        engine.apply_settings(settings.updated("objects", enabled=True))
        clock.run(engine, 0.3)
        assert recognition.process_calls > 1 and engine.objects_error is None

    def test_new_settings_reach_the_recognition_stage(self, stub_yolo) -> None:
        engine, _, recognition = make_recognition_engine()
        engine.load()
        new = engine.settings.updated("assistant", cooldown_seconds=9.0)
        engine.apply_settings(new)
        assert recognition.applied[-1] is new


class TestSharedYolo:
    def test_there_is_exactly_one_yolo_model_shared_by_phone_and_objects(self, stub_yolo) -> None:
        engine, phone_monitor, recognition = make_recognition_engine()
        engine.load()
        engine.apply_settings(engine.settings.updated("objects", known_confidence=0.5))
        assert len(stub_yolo.instances) == 1
        assert phone_monitor.yolo is recognition.yolo is stub_yolo.instances[0]

    def test_it_looks_for_the_union_of_classes_at_the_lowest_confidence_and_the_faster_interval(self, stub_yolo) -> None:
        engine, _, recognition = make_recognition_engine()
        engine.load()
        classes, confidence, throttle = stub_yolo.instances[0].configured[-1]
        assert classes == {"cell phone"} | recognition.classes
        assert confidence == 0.25  # the object candidate threshold is lower than the phone's 0.35
        assert throttle == 0.2  # the phone's 0.2 s beats the objects' 0.3 s

    def test_with_objects_off_only_phones_are_searched_and_the_phone_schedules_itself(self, stub_yolo) -> None:
        engine, *_ = make_recognition_engine(objects_enabled=False)
        engine.load()
        assert stub_yolo.instances[0].configured[-1] == (frozenset({"cell phone"}), 0.35, 0.0)

    def test_with_phone_off_only_the_object_classes_are_searched(self, stub_yolo) -> None:
        engine, _, recognition = make_recognition_engine(phone_enabled=False)
        engine.load()
        assert stub_yolo.instances[0].configured[-1] == (recognition.classes, 0.25, 0.3)

    def test_with_both_off_no_model_is_loaded_at_all(self, stub_yolo) -> None:
        engine, *_ = make_recognition_engine(phone_enabled=False, objects_enabled=False)
        engine.load()
        assert stub_yolo.instances == []

    def test_switching_object_recognition_on_later_loads_the_model_then(self, stub_yolo) -> None:
        engine, *_ = make_recognition_engine(phone_enabled=False, objects_enabled=False)
        engine.load()
        engine.apply_settings(engine.settings.updated("objects", enabled=True))
        assert len(stub_yolo.instances) == 1
        assert stub_yolo.instances[0].configured[-1][2] == 0.3

    def test_changing_a_threshold_at_run_time_reconfigures_the_shared_model(self, stub_yolo) -> None:
        engine, *_ = make_recognition_engine()
        engine.load()
        engine.apply_settings(engine.settings.updated("objects", candidate_confidence=0.30, known_confidence=0.5))
        assert stub_yolo.instances[0].configured[-1][1] == 0.30

    def test_a_missing_yolo_model_disables_phone_and_objects_but_not_the_rest(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def broken(config):
            raise PhoneModelError("could not download yolov8n.pt (offline)")

        monkeypatch.setattr("src.core.focus_engine.YoloDetector", broken)
        engine, phone_monitor, recognition = make_recognition_engine()
        warnings = engine.load()
        assert any("Phone detection is disabled" in w and "offline" in w for w in warnings)
        assert any("Object recognition is disabled" in w and "offline" in w for w in warnings)
        snapshot = Clock().run(engine, 1.0)
        assert snapshot.state in (F, N)
        assert phone_monitor.process_calls == 0 and recognition.process_calls == 0
        assert "offline" in (snapshot.phone_error or "") and "offline" in (snapshot.recognition.error or "")

    def test_the_cache_is_cleared_for_a_new_session(self, stub_yolo) -> None:
        engine, *_ = make_recognition_engine()
        engine.load()
        engine.start_session()
        assert stub_yolo.instances[0].resets == 1


def test_manual_recalibration_is_not_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, *_ = make_engine()
    calls: list[bool] = []
    monkeypatch.setattr(engine._attention, "start_calibration", lambda strict=True: calls.append(strict))
    engine.recalibrate()
    assert calls == [False]

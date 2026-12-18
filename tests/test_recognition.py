"""Hand + object recognition: temporal confirmation, naming, "Unknown Object" and hand association.

Hands and YOLO are replaced by scripted fakes so each rule can be exercised exactly.  Nothing here
claims anything about real-camera accuracy; see tests/manual/guided_webcam_test.py for that.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.core.recognition import Observation, ObjectTracker, RecognitionEngine
from src.detection.hand_object import Association, AssociationResult
from src.detection.hand_tracking import HandModelError
from src.detection.object_catalog import UNKNOWN_LABEL
from src.detection.yolo_backend import DetectionBatch, ObjectBox
from src.utils.config import Settings
from tests.helpers import make_hand

H, N, X = Association.HELD, Association.NEAR, Association.NONE
FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
COCO = frozenset(
    {"person", "cell phone", "bottle", "book", "cup", "laptop", "keyboard", "mouse", "remote", "chair", "tv", "scissors"}
)


# --------------------------------------------------------------------------- #
# ObjectTracker (pure logic)
# --------------------------------------------------------------------------- #
def observation(label: str = "cup", assoc: Association = X, conf: float = 0.8) -> Observation:
    return Observation(label, conf, (0, 0, 10, 10), AssociationResult(level=assoc))


class TestTracker:
    def test_an_object_needs_several_consecutive_runs_to_be_confirmed(self) -> None:
        tracker = ObjectTracker(confirm=3, clear=3)
        confirmed, pending = tracker.update([observation()])
        assert confirmed == [] and [o.label for o in pending] == ["cup"]
        tracker.update([observation()])
        confirmed, pending = tracker.update([observation()])
        assert [o.label for o in confirmed] == ["cup"] and pending == []

    def test_a_single_flash_never_confirms(self) -> None:
        tracker = ObjectTracker(confirm=2, clear=3)
        tracker.update([observation()])
        confirmed, _ = tracker.update([])  # gone again
        assert confirmed == []
        confirmed, _ = tracker.update([observation()])  # the streak restarts from one
        assert confirmed == []

    def test_one_missed_run_does_not_drop_a_confirmed_object(self) -> None:
        tracker = ObjectTracker(confirm=2, clear=3)
        for _ in range(2):
            tracker.update([observation()])
        for _ in range(2):  # two misses: still there
            confirmed, _ = tracker.update([])
            assert [o.label for o in confirmed] == ["cup"]
        confirmed, _ = tracker.update([])  # third miss clears it
        assert confirmed == []

    def test_association_is_the_weakest_of_the_last_runs(self) -> None:
        tracker = ObjectTracker(confirm=2, clear=3)
        tracker.update([observation(assoc=H)])
        confirmed, _ = tracker.update([observation(assoc=N)])
        assert confirmed[0].association is N, "one weaker reading lowers the verdict immediately"
        confirmed, _ = tracker.update([observation(assoc=H)])
        assert confirmed[0].association is N, "held needs to be seen in every one of the last runs"
        confirmed, _ = tracker.update([observation(assoc=H)])
        assert confirmed[0].association is H

    def test_best_object_first_held_then_near_then_alone_and_unknown_last(self) -> None:
        tracker = ObjectTracker(confirm=1, clear=3)
        confirmed, _ = tracker.update(
            [
                observation("laptop", X, 0.95),
                observation("cup", N, 0.60),
                observation("bottle", H, 0.50),
                observation(UNKNOWN_LABEL, X, 0.99),
            ]
        )
        assert [o.label for o in confirmed] == ["bottle", "cup", "laptop", UNKNOWN_LABEL]

    def test_two_boxes_of_one_class_count_once_with_the_stronger_association(self) -> None:
        tracker = ObjectTracker(confirm=1, clear=3)
        confirmed, _ = tracker.update([observation("cup", X, 0.9), observation("cup", H, 0.5)])
        assert len(confirmed) == 1 and confirmed[0].association is H

    def test_reset_forgets_everything(self) -> None:
        tracker = ObjectTracker(confirm=1, clear=3)
        tracker.update([observation()])
        tracker.reset()
        assert tracker.snapshot() == ([], [])


# --------------------------------------------------------------------------- #
# RecognitionEngine with fakes
# --------------------------------------------------------------------------- #
class FakeHands:
    def __init__(self) -> None:
        self.hands: tuple = ()
        self.calls = 0
        self.fail: Exception | None = None
        self.closed = False

    def detect(self, frame, now):
        self.calls += 1
        if self.fail:
            raise self.fail
        return self.hands

    def close(self) -> None:
        self.closed = True


class FakeYolo:
    class_names = COCO

    def __init__(self) -> None:
        self.batch = DetectionBatch()
        self.seq = 0
        self.frames_asked = 0

    def push(self, *boxes: ObjectBox) -> None:
        """A NEW inference result (the next call to detect() sees a higher seq)."""
        self.seq += 1
        self.batch = DetectionBatch(boxes=tuple(boxes), seq=self.seq, ran=True)

    def detect(self, frame):
        self.frames_asked += 1
        return self.batch


def box(name: str, conf: float, x1: int = 250, y1: int = 170, x2: int = 390, y2: int = 310) -> ObjectBox:
    return ObjectBox(x1, y1, x2, y2, conf, 0, name)


def make_engine(**objects: object):
    settings = Settings().updated("objects", confirm_detections=2, clear_detections=3, **objects)
    hands = FakeHands()
    engine = RecognitionEngine(settings, hand_tracker=hands)  # type: ignore[arg-type]
    yolo = FakeYolo()
    engine.attach_yolo(yolo)  # type: ignore[arg-type]
    return engine, hands, yolo


class Run:
    """Feeds frames to an engine; every call to ``see`` is one NEW YOLO result."""

    def __init__(self, engine: RecognitionEngine, yolo: FakeYolo) -> None:
        self.engine, self.yolo, self.t = engine, yolo, 0.0

    def see(self, *boxes: ObjectBox, times: int = 1):
        status = None
        for _ in range(times):
            self.yolo.push(*boxes)
            self.t += 0.3
            status = self.engine.process(FRAME, self.t)
        return status


HOLDING_HAND = make_hand(center=(320, 240), size=100)  # inside box(...) above, so fingertips are on the object
FAR_HAND = make_hand(center=(80, 80), size=60)


class TestNaming:
    def test_an_empty_hand_reports_a_hand_and_no_object(self) -> None:
        engine, hands, yolo = make_engine()
        hands.hands = (HOLDING_HAND,)
        status = Run(engine, yolo).see(times=3)
        assert status.hands.enabled and status.hands.count == 1
        assert status.objects == () and status.primary is None

    def test_a_held_phone_is_named_and_marked_held_after_confirmation(self) -> None:
        engine, hands, yolo = make_engine()
        hands.hands = (HOLDING_HAND,)
        run = Run(engine, yolo)
        first = run.see(box("cell phone", 0.82))
        assert first.primary is None and len(first.candidates) == 1, "one sighting is not enough"
        status = run.see(box("cell phone", 0.82))
        assert status.primary is not None
        assert (status.primary.label, status.primary.association) == ("cell phone", H)
        assert status.primary.display_name == "Mobile Phone" and status.primary.confidence == pytest.approx(0.82)

    @pytest.mark.parametrize("name", ["bottle", "book", "cup", "laptop", "keyboard", "mouse", "remote"])
    def test_every_listed_object_is_recognised(self, name: str) -> None:
        engine, hands, yolo = make_engine()
        hands.hands = (FAR_HAND,)
        status = Run(engine, yolo).see(box(name, 0.7), times=2)
        assert status.primary is not None and status.primary.label == name

    def test_an_object_far_from_the_hands_is_named_but_not_held(self) -> None:
        engine, hands, yolo = make_engine()
        hands.hands = (FAR_HAND,)
        status = Run(engine, yolo).see(box("cup", 0.8), times=2)
        assert status.primary.association is X

    def test_no_hands_at_all_still_names_the_object(self) -> None:
        engine, _, yolo = make_engine()
        status = Run(engine, yolo).see(box("book", 0.8), times=2)
        assert status.primary.label == "book" and status.primary.association is X

    def test_classes_outside_the_list_are_ignored(self) -> None:
        engine, hands, yolo = make_engine()
        hands.hands = (HOLDING_HAND,)
        status = Run(engine, yolo).see(box("chair", 0.9), box("tv", 0.9), times=3)
        assert status.objects == () and status.candidates == ()

    def test_objects_classes_all_accepts_everything_but_a_person(self) -> None:
        engine, _, yolo = make_engine(classes="all")
        status = Run(engine, yolo).see(box("chair", 0.9), box("person", 0.99), times=2)
        assert [o.label for o in status.objects] == ["chair"]


class TestUnknownObject:
    def test_low_confidence_object_in_the_hand_is_unknown_not_guessed(self) -> None:
        engine, hands, yolo = make_engine()
        hands.hands = (HOLDING_HAND,)
        status = Run(engine, yolo).see(box("book", 0.31), times=2)  # between 0.25 and 0.45
        assert status.primary.is_unknown and status.primary.display_name == "Unknown Object"
        assert status.primary.association is H

    def test_low_confidence_object_with_no_hand_is_ignored(self) -> None:
        engine, hands, yolo = make_engine()
        hands.hands = (FAR_HAND,)
        status = Run(engine, yolo).see(box("book", 0.31), times=3)
        assert status.objects == () and status.candidates == ()

    def test_below_the_candidate_confidence_nothing_is_reported_even_in_the_hand(self) -> None:
        engine, hands, yolo = make_engine()
        hands.hands = (HOLDING_HAND,)
        status = Run(engine, yolo).see(box("book", 0.20), times=3)
        assert status.objects == () and status.candidates == ()

    def test_the_name_threshold_is_configurable(self) -> None:
        engine, hands, yolo = make_engine(known_confidence=0.30)
        hands.hands = (FAR_HAND,)
        status = Run(engine, yolo).see(box("book", 0.35), times=2)
        assert status.primary.label == "book"


class TestPhoneConsistency:
    def test_a_phone_the_phone_detector_would_flag_is_named_too(self) -> None:
        # 0.40 is below the object threshold (0.45) but above the phone threshold (0.35).
        engine, hands, yolo = make_engine()
        hands.hands = (FAR_HAND,)
        assert Run(engine, yolo).see(box("cell phone", 0.40), times=2).primary.label == "cell phone"

    def test_with_phone_detection_off_the_object_threshold_applies(self) -> None:
        engine, hands, yolo = make_engine()
        engine.apply_settings(engine._settings.updated("phone", enabled=False))
        hands.hands = (FAR_HAND,)
        assert Run(engine, yolo).see(box("cell phone", 0.40), times=3).objects == ()


class TestCachedBatches:
    def test_the_same_yolo_result_is_not_counted_twice(self) -> None:
        engine, hands, yolo = make_engine()
        hands.hands = (FAR_HAND,)
        yolo.push(box("cup", 0.8))
        first = engine.process(FRAME, 1.0)
        for i in range(10):  # ten more frames with the SAME batch (no new inference)
            status = engine.process(FRAME, 1.0 + 0.07 * (i + 1))
        assert first.primary is None and status.primary is None, "needs two real inferences, not eleven frames"
        assert not status.inference_ran
        yolo.push(box("cup", 0.8))
        assert engine.process(FRAME, 2.0).primary is not None

    def test_boxes_persist_between_inferences(self) -> None:
        engine, hands, yolo = make_engine()
        hands.hands = (FAR_HAND,)
        run = Run(engine, yolo)
        run.see(box("cup", 0.8), times=2)
        status = engine.process(FRAME, run.t + 0.07)  # no new inference
        assert status.primary is not None and status.primary.label == "cup"


class TestHands:
    def test_hands_entering_and_leaving_the_frame(self) -> None:
        engine, hands, yolo = make_engine()
        run = Run(engine, yolo)
        assert run.see().hands.count == 0
        hands.hands = (HOLDING_HAND,)
        assert run.see().hands.count == 1
        hands.hands = (HOLDING_HAND, FAR_HAND)
        assert run.see().hands.count == 2
        hands.hands = ()
        assert run.see().hands.count == 0

    def test_hand_model_runs_on_every_nth_frame_only(self) -> None:
        settings = Settings().updated("hands", frame_interval=3)
        hands = FakeHands()
        engine = RecognitionEngine(settings, hand_tracker=hands)  # type: ignore[arg-type]
        engine.attach_yolo(FakeYolo())  # type: ignore[arg-type]
        hands.hands = (HOLDING_HAND,)
        for i in range(9):
            status = engine.process(FRAME, i * 0.07)
        assert hands.calls == 3
        assert status.hands.count == 1, "in-between frames reuse the last result"

    def test_a_crashing_hand_model_is_switched_off_and_objects_keep_working(self) -> None:
        engine, hands, yolo = make_engine()
        hands.fail = RuntimeError("boom")
        run = Run(engine, yolo)
        first = run.see(box("cup", 0.8))
        assert not first.hands.enabled and "boom" in (first.hands.error or "")
        status = run.see(box("cup", 0.8))
        assert hands.calls == 1, "not retried every frame"
        assert status.primary is not None and status.primary.association is X

    def test_a_missing_hand_model_is_a_warning_not_a_crash(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fail(_config):
            raise HandModelError("could not download hand_landmarker.task (offline)")

        monkeypatch.setattr("src.core.recognition.HandTracker", fail)
        engine = RecognitionEngine(Settings())
        warnings = engine.load()
        assert len(warnings) == 1 and "Hand tracking is disabled" in warnings[0] and "offline" in warnings[0]
        yolo = FakeYolo()
        engine.attach_yolo(yolo)  # type: ignore[arg-type]
        status = Run(engine, yolo).see(box("cup", 0.8), times=2)
        assert not status.hands.enabled and status.primary.label == "cup"

    def test_hand_tracking_can_be_switched_off(self) -> None:
        engine, hands, yolo = make_engine()
        engine.apply_settings(engine._settings.updated("hands", enabled=False))
        hands.hands = (HOLDING_HAND,)
        status = Run(engine, yolo).see(box("cup", 0.8), times=2)
        assert hands.calls == 0 and not status.hands.enabled
        assert status.primary.association is X, "without hands nothing can be called held"

    def test_close_releases_the_hand_model_once(self) -> None:
        engine, hands, _ = make_engine()
        engine.close()
        engine.close()
        assert hands.closed


class TestSwitches:
    def test_object_recognition_off_still_tracks_hands(self) -> None:
        engine, hands, yolo = make_engine(enabled=False)
        hands.hands = (HOLDING_HAND,)
        status = Run(engine, yolo).see(box("cup", 0.9), times=3)
        assert not status.objects_enabled and status.hands.count == 1
        assert status.primary is None and yolo.frames_asked == 0, "YOLO must not even be asked"

    def test_switching_objects_off_forgets_what_was_seen(self) -> None:
        engine, hands, yolo = make_engine()
        run = Run(engine, yolo)
        assert run.see(box("cup", 0.8), times=2).primary is not None
        engine.apply_settings(engine._settings.updated("objects", enabled=False))
        assert engine.process(FRAME, 99.0).primary is None
        engine.apply_settings(engine._settings.updated("objects", enabled=True))
        assert engine.process(FRAME, 100.0).primary is None, "stale objects must not come back"

    def test_without_a_yolo_model_object_recognition_reports_why(self) -> None:
        engine = RecognitionEngine(Settings(), hand_tracker=FakeHands())  # type: ignore[arg-type]
        status = engine.process(FRAME, 0.0)
        assert not status.objects_enabled and status.error

    def test_unknown_class_names_in_the_setting_are_reported(self) -> None:
        settings = Settings().updated("objects", classes="cup, unicorn")
        engine = RecognitionEngine(settings, hand_tracker=FakeHands())  # type: ignore[arg-type]
        warnings = engine.attach_yolo(FakeYolo())  # type: ignore[arg-type]
        assert any("unicorn" in w for w in warnings)
        assert engine.selected_classes == {"cup"}

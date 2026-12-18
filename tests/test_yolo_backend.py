"""The shared YOLO backend: one inference per frame, throttled, serving phone detection and objects.

A scripted fake stands in for the Ultralytics model (these tests check scheduling and filtering,
not detection quality; real-model behaviour is covered by ``python main.py --check`` and the
guided webcam test).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.detection.phone_detection import PHONE_CLASS_NAME, PhoneDetector
from src.detection.yolo_backend import YoloDetector
from src.utils.config import PhoneConfig
from tests.helpers import FakeClock

NAMES = {0: "person", 39: "bottle", 67: "cell phone", 73: "book"}


class _Tensor:
    def __init__(self, values) -> None:
        self._values = np.asarray(values)

    def cpu(self) -> "_Tensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._values


class _Boxes:
    def __init__(self, rows: list[tuple[int, int, int, int, float, int]]) -> None:
        self.xyxy = _Tensor([r[:4] for r in rows])
        self.conf = _Tensor([r[4] for r in rows])
        self.cls = _Tensor([r[5] for r in rows])

    def __len__(self) -> int:
        return len(self.conf.numpy())


class _Result:
    def __init__(self, rows) -> None:
        self.boxes = _Boxes(rows) if rows else None


class FakeModel:
    """Looks like ``ultralytics.YOLO``: ``names`` and ``predict``.  Counts and records every call."""

    names = NAMES

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.script: list[tuple[int, int, int, int, float, int]] = []

    def predict(self, source, classes, conf, imgsz, device, verbose):
        self.calls.append({"classes": classes, "conf": conf, "imgsz": imgsz})
        rows = [r for r in self.script if (classes is None or r[5] in classes) and r[4] >= conf]
        return [_Result(rows)]


def frame() -> np.ndarray:
    return np.zeros((48, 64, 3), dtype=np.uint8)


def make(clock: FakeClock | None = None, config: PhoneConfig | None = None):
    model, clock = FakeModel(), clock or FakeClock()
    detector = YoloDetector(config or PhoneConfig(), clock=clock, model=model)
    model.calls.clear()  # forget the warm-up inference
    return detector, model, clock


class TestSetup:
    def test_warm_up_runs_once_and_does_not_fill_the_cache(self) -> None:
        model = FakeModel()
        detector = YoloDetector(PhoneConfig(), clock=FakeClock(), model=model)
        assert len(model.calls) == 1 and model.calls[0]["classes"] is None
        detector.configure(["bottle"], 0.3, 0.0)
        assert detector.detect(frame()).ran, "the warm-up result must not be served as a detection"

    def test_class_names_come_from_the_model(self) -> None:
        detector, _, _ = make()
        assert detector.class_names == frozenset(NAMES.values())

    def test_configure_reports_unknown_class_names(self) -> None:
        detector, _, _ = make()
        assert detector.configure(["bottle", "unicorn", "book"], 0.3, 0.0) == ["unicorn"]

    def test_nothing_selected_means_no_inference_at_all(self) -> None:
        detector, model, _ = make()
        batch = detector.detect(frame())
        assert batch.boxes == () and not batch.ran and model.calls == []


class TestFiltering:
    def test_only_the_requested_classes_and_confidence_are_asked_for(self) -> None:
        detector, model, _ = make()
        model.script = [(1, 2, 30, 40, 0.9, 39), (5, 6, 20, 30, 0.2, 73), (0, 0, 9, 9, 0.8, 0)]
        detector.configure(["bottle", "book"], 0.25, 0.0)
        batch = detector.detect(frame())
        assert model.calls[-1] == {"classes": [39, 73], "conf": 0.25, "imgsz": PhoneConfig().image_size}
        assert [(b.class_name, b.confidence) for b in batch.boxes] == [("bottle", pytest.approx(0.9))]

    def test_boxes_are_sorted_best_first_and_carry_names_and_ids(self) -> None:
        detector, model, _ = make()
        model.script = [(1, 1, 5, 5, 0.4, 73), (2, 2, 6, 6, 0.9, 39), (3, 3, 7, 7, 0.6, 67)]
        detector.configure(["bottle", "book", "cell phone"], 0.3, 0.0)
        boxes = detector.detect(frame()).boxes
        assert [b.class_name for b in boxes] == ["bottle", "cell phone", "book"]
        assert (boxes[0].x1, boxes[0].y1, boxes[0].x2, boxes[0].y2, boxes[0].class_id) == (2, 2, 6, 6, 39)

    def test_an_empty_result_is_an_empty_batch(self) -> None:
        detector, _, _ = make()
        detector.configure(["bottle"], 0.3, 0.0)
        assert detector.detect(frame()).boxes == ()


class TestOneInferencePerFrame:
    def test_two_consumers_asking_about_the_same_frame_cost_one_inference(self) -> None:
        detector, model, _ = make()
        detector.configure(["bottle"], 0.3, 0.0)
        shared = frame()
        first, second = detector.detect(shared), detector.detect(shared)
        assert len(model.calls) == 1
        assert first.ran and not second.ran
        assert first.seq == second.seq, "same result, same sequence number"

    def test_a_new_frame_runs_again_when_not_throttled(self) -> None:
        detector, model, _ = make()
        detector.configure(["bottle"], 0.3, 0.0)
        a, b = detector.detect(frame()), detector.detect(frame())
        assert len(model.calls) == 2 and b.seq == a.seq + 1


class TestThrottle:
    def test_new_frames_inside_the_interval_reuse_the_last_result(self) -> None:
        detector, model, clock = make()
        model.script = [(1, 1, 5, 5, 0.9, 39)]
        detector.configure(["bottle"], 0.3, 0.3)
        first = detector.detect(frame())
        for _ in range(4):  # 4 frames at ~15 fps = 0.27 s, well inside 0.3 s
            clock.advance(0.066)
            cached = detector.detect(frame())
            assert not cached.ran and cached.seq == first.seq and cached.boxes == first.boxes
        assert len(model.calls) == 1

    def test_it_runs_again_once_the_interval_has_passed(self) -> None:
        detector, model, clock = make()
        detector.configure(["bottle"], 0.3, 0.3)
        first = detector.detect(frame())
        clock.advance(0.31)
        second = detector.detect(frame())
        assert second.ran and second.seq == first.seq + 1 and len(model.calls) == 2

    def test_ten_percent_slack_so_a_consumer_on_the_same_interval_is_not_starved(self) -> None:
        detector, model, clock = make()
        detector.configure(["bottle"], 0.3, 0.3)
        detector.detect(frame())
        clock.advance(0.29)  # 97 % of the interval: a self-scheduling consumer asking "now" gets a fresh result
        assert detector.detect(frame()).ran
        clock.advance(0.20)  # 67 %: still too soon
        assert not detector.detect(frame()).ran

    def test_interval_zero_never_throttles(self) -> None:
        detector, model, clock = make()
        detector.configure(["bottle"], 0.3, 0.0)
        for _ in range(5):
            detector.detect(frame())
        assert len(model.calls) == 5


class TestCacheInvalidation:
    def test_changing_the_classes_discards_the_cached_result(self) -> None:
        detector, model, _ = make()
        model.script = [(1, 1, 5, 5, 0.9, 39), (2, 2, 6, 6, 0.9, 73)]
        detector.configure(["bottle"], 0.3, 10.0)
        assert [b.class_name for b in detector.detect(frame()).boxes] == ["bottle"]
        detector.configure(["bottle", "book"], 0.3, 10.0)
        assert {b.class_name for b in detector.detect(frame()).boxes} == {"bottle", "book"}

    def test_changing_the_confidence_discards_the_cached_result(self) -> None:
        detector, model, _ = make()
        model.script = [(1, 1, 5, 5, 0.4, 39)]
        detector.configure(["bottle"], 0.6, 10.0)
        assert detector.detect(frame()).boxes == ()
        detector.configure(["bottle"], 0.3, 10.0)
        assert len(detector.detect(frame()).boxes) == 1

    def test_reconfiguring_with_the_same_values_keeps_the_cache(self) -> None:
        detector, model, _ = make()
        detector.configure(["bottle"], 0.3, 10.0)
        detector.detect(frame())
        detector.configure(["bottle"], 0.3, 10.0)
        assert not detector.detect(frame()).ran and len(model.calls) == 1

    def test_reset_forgets_the_cache_and_the_schedule(self) -> None:
        detector, model, _ = make()
        detector.configure(["bottle"], 0.3, 10.0)
        detector.detect(frame())
        detector.reset()
        assert detector.detect(frame()).ran


class TestSharedWithPhoneDetection:
    def test_phone_detector_filters_its_own_class_and_confidence_from_the_shared_batch(self) -> None:
        detector, model, _ = make()
        model.script = [
            (1, 1, 9, 9, 0.80, 67),  # a phone
            (2, 2, 8, 8, 0.20, 67),  # a weak phone: below the phone threshold, kept for the object stage
            (3, 3, 7, 7, 0.90, 39),  # a bottle: not the phone detector's business
        ]
        detector.configure([PHONE_CLASS_NAME, "bottle"], 0.15, 0.0)
        phone = PhoneDetector(PhoneConfig(confidence=0.35), yolo=detector)
        boxes = phone.detect(frame())
        assert [(b.x1, round(b.confidence, 2)) for b in boxes] == [(1, 0.8)]

    def test_a_shared_detector_is_not_reconfigured_by_the_phone_detector(self) -> None:
        detector, _, _ = make()
        detector.configure(["bottle"], 0.3, 0.0)
        PhoneDetector(PhoneConfig(), yolo=detector)
        # still configured for the bottle only: the phone class was NOT silently added
        assert detector._class_ids == (39,)

    def test_a_private_detector_is_configured_for_phones(self, monkeypatch: pytest.MonkeyPatch) -> None:
        model = FakeModel()
        monkeypatch.setattr(
            "src.detection.phone_detection.YoloDetector",
            lambda config: YoloDetector(config, clock=FakeClock(), model=model),
        )
        phone = PhoneDetector(PhoneConfig(confidence=0.35))
        model.script = [(1, 1, 9, 9, 0.8, 67), (3, 3, 7, 7, 0.9, 39)]
        assert [b.x1 for b in phone.detect(frame())] == [1]
        assert model.calls[-1]["classes"] == [67] and model.calls[-1]["conf"] == 0.35

    def test_a_model_without_a_phone_class_is_rejected(self) -> None:
        class NoPhones(FakeModel):
            names = {0: "person"}

        detector = YoloDetector(PhoneConfig(), clock=FakeClock(), model=NoPhones())
        with pytest.raises(Exception, match="cell phone"):
            PhoneDetector(PhoneConfig(), yolo=detector)

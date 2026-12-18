"""Unit tests for phone confirmation logic and scheduling (fake detector, no YOLO)."""

from __future__ import annotations

import numpy as np
import pytest

from src.detection.phone_detection import PhoneBox, PhoneConfirmer, PhoneMonitor
from src.utils.config import ConfigError, PhoneConfig

BOX = PhoneBox(10, 20, 110, 220, 0.62)
BLANK = np.zeros((48, 64, 3), dtype=np.uint8)


def cfg(**overrides: float) -> PhoneConfig:
    base = dict(confirm_detections=3, clear_detections=3, inference_interval_seconds=0.3)
    base.update(overrides)
    return PhoneConfig(**base)  # type: ignore[arg-type]


class TestPhoneConfirmer:
    def test_single_detection_never_confirms(self) -> None:
        confirmer = PhoneConfirmer(cfg())
        status = confirmer.update([BOX])
        assert status.confirmed is False
        assert status.boxes == (BOX,)  # still visible as a candidate for drawing
        assert status.consecutive_hits == 1

    def test_confirms_after_the_required_consecutive_detections(self) -> None:
        confirmer = PhoneConfirmer(cfg(confirm_detections=3))
        flags = [confirmer.update([BOX]).confirmed for _ in range(4)]
        assert flags == [False, False, True, True]

    def test_a_gap_resets_the_streak(self) -> None:
        confirmer = PhoneConfirmer(cfg(confirm_detections=3))
        confirmer.update([BOX])
        confirmer.update([BOX])
        confirmer.update([])  # miss: streak back to zero
        assert confirmer.update([BOX]).confirmed is False
        assert confirmer.update([BOX]).confirmed is False
        assert confirmer.update([BOX]).confirmed is True

    def test_confirmed_phone_survives_short_dropouts(self) -> None:
        confirmer = PhoneConfirmer(cfg(confirm_detections=2, clear_detections=3))
        confirmer.update([BOX])
        assert confirmer.update([BOX]).confirmed
        assert confirmer.update([]).confirmed  # 1 miss
        assert confirmer.update([]).confirmed  # 2 misses
        assert confirmer.update([BOX]).confirmed  # seen again: miss streak is broken
        assert confirmer.update([]).confirmed

    def test_clears_after_enough_consecutive_misses(self) -> None:
        confirmer = PhoneConfirmer(cfg(confirm_detections=2, clear_detections=3))
        confirmer.update([BOX])
        confirmer.update([BOX])
        flags = [confirmer.update([]).confirmed for _ in range(3)]
        assert flags == [True, True, False]

    def test_reports_the_best_confidence(self) -> None:
        confirmer = PhoneConfirmer(cfg())
        status = confirmer.update([PhoneBox(0, 0, 5, 5, 0.40), PhoneBox(0, 0, 9, 9, 0.81)])
        assert status.confidence == pytest.approx(0.81)

    def test_reset(self) -> None:
        confirmer = PhoneConfirmer(cfg(confirm_detections=1))
        assert confirmer.update([BOX]).confirmed
        confirmer.reset()
        assert confirmer.update([]).confirmed is False


class FakeDetector:
    """Returns scripted results and counts how often YOLO would have run."""

    def __init__(self, script: list[list[PhoneBox]]) -> None:
        self.script = list(script)
        self.calls = 0

    def detect(self, frame_bgr: np.ndarray) -> list[PhoneBox]:
        self.calls += 1
        return self.script.pop(0) if self.script else []


class TestPhoneMonitor:
    def test_runs_inference_only_at_the_configured_interval(self) -> None:
        detector = FakeDetector([[]] * 100)
        monitor = PhoneMonitor(cfg(inference_interval_seconds=0.3), detector=detector)
        for i in range(30):  # 30 frames at 10 fps = 3 seconds
            monitor.process(BLANK, now=i * 0.1)
        assert detector.calls == 10  # once every 0.3 s, not on every frame

    def test_status_between_inferences_keeps_the_confirmed_decision(self) -> None:
        detector = FakeDetector([[BOX]] * 5)
        monitor = PhoneMonitor(cfg(confirm_detections=2, inference_interval_seconds=0.3), detector=detector)
        monitor.process(BLANK, 0.0)
        confirmed = monitor.process(BLANK, 0.3)
        assert confirmed.confirmed and confirmed.inference_ran
        between = monitor.process(BLANK, 0.35)
        assert between.confirmed and not between.inference_ran and between.boxes == (BOX,)
        assert detector.calls == 2

    def test_one_frame_phone_never_confirms_end_to_end(self) -> None:
        detector = FakeDetector([[BOX]])  # a phone in a single inference, then nothing
        monitor = PhoneMonitor(cfg(confirm_detections=3), detector=detector)
        statuses = [monitor.process(BLANK, now=i * 0.3) for i in range(8)]
        assert not any(s.confirmed for s in statuses)

    def test_disabled_does_nothing_and_never_calls_the_model(self) -> None:
        detector = FakeDetector([[BOX]] * 10)
        monitor = PhoneMonitor(cfg(enabled=False), detector=detector)
        status = monitor.process(BLANK, 0.0)
        assert detector.calls == 0
        assert status.confirmed is False and status.boxes == ()

    def test_disabling_at_runtime_clears_state(self) -> None:
        detector = FakeDetector([[BOX]] * 10)
        monitor = PhoneMonitor(cfg(confirm_detections=1, inference_interval_seconds=0.0), detector=detector)
        assert monitor.process(BLANK, 0.0).confirmed
        monitor.update_config(cfg(enabled=False))
        assert monitor.process(BLANK, 1.0).confirmed is False
        monitor.update_config(cfg(enabled=True, confirm_detections=1, inference_interval_seconds=0.0))
        assert monitor.process(BLANK, 2.0).confirmed  # fresh start after re-enabling

    def test_reports_inference_time(self) -> None:
        monitor = PhoneMonitor(cfg(), detector=FakeDetector([[]]))
        status = monitor.process(BLANK, 0.0)
        assert status.inference_ran and status.inference_ms is not None and status.inference_ms >= 0


@pytest.mark.parametrize("bad", [{"confidence": 0.0}, {"confidence": 1.0}, {"confirm_detections": 0}, {"image_size": 8}])
def test_invalid_phone_config_rejected(bad: dict) -> None:
    with pytest.raises(ConfigError):
        PhoneConfig(**bad)

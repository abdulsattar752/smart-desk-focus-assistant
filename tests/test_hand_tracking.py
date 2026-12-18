"""Hand landmarks (geometry), the one-time model download, and the real HandLandmarker on a blank frame."""

from __future__ import annotations

import io
import urllib.error
from pathlib import Path

import numpy as np
import pytest

from src.detection.hand_tracking import (
    FINGERTIP_INDICES,
    HAND_LANDMARK_COUNT,
    HandLandmarks,
    HandModelError,
    HandTracker,
    ensure_hand_model,
    hand_connections,
)
from src.utils.config import HandsConfig, resolve_path
from src.utils.model_download import MIN_MODEL_BYTES, download_model, model_is_present
from tests.helpers import make_hand


class TestHandLandmarks:
    def test_pixel_coordinates_scale_by_the_frame_size(self) -> None:
        normalized = np.zeros((21, 3), dtype=np.float32)
        normalized[:, 0], normalized[:, 1] = 0.5, 0.25
        hand = HandLandmarks(normalized, frame_width=640, frame_height=480)
        assert hand.pixel_xy.shape == (21, 2)
        assert tuple(hand.pixel_xy[0]) == (320.0, 120.0)

    def test_bounding_box_size_and_palm_centre(self) -> None:
        hand = make_hand(center=(300, 200), size=120)
        x1, y1, x2, y2 = hand.bounding_box
        assert (y2 - y1) == pytest.approx(120, abs=0.5) and x1 < 300 < x2
        assert hand.size == pytest.approx(120, abs=0.5), "size is the longer side of the box"
        px, py = hand.palm_center
        assert 270 < px < 330 and 200 < py < 260  # between the knuckles and the wrist

    def test_fingertips_are_the_five_tips(self) -> None:
        hand = make_hand()
        assert hand.fingertips.shape == (5, 2)
        assert np.allclose(hand.fingertips, hand.pixel_xy[list(FINGERTIP_INDICES)])

    def test_size_is_never_zero(self) -> None:
        flat = HandLandmarks(np.zeros((21, 3), dtype=np.float32), 640, 480)
        assert flat.size >= 1.0  # a degenerate hand must not divide by zero downstream

    def test_a_hand_has_21_landmarks(self) -> None:
        assert HAND_LANDMARK_COUNT == 21 and make_hand().normalized.shape == (21, 3)


# --------------------------------------------------------------------------- #
# Model download (the network is faked: nothing is fetched)
# --------------------------------------------------------------------------- #
class FakeDownload(io.BytesIO):
    pass


@pytest.fixture
def fake_network(monkeypatch: pytest.MonkeyPatch):
    state = {"payload": b"x" * (MIN_MODEL_BYTES + 10), "error": None, "requests": []}

    def urlopen(request, timeout):
        state["requests"].append(request)
        if state["error"]:
            raise state["error"]
        return FakeDownload(state["payload"])

    monkeypatch.setattr("src.utils.model_download.urllib.request.urlopen", urlopen)
    return state


class TestModelDownload:
    def test_a_model_that_is_already_there_is_never_downloaded(self, tmp_path: Path, fake_network) -> None:
        present = tmp_path / "hand.task"
        present.write_bytes(b"y" * (MIN_MODEL_BYTES + 1))
        config = HandsConfig(model_path=str(present))
        assert ensure_hand_model(config) == present
        assert fake_network["requests"] == []

    def test_a_missing_model_is_downloaded_once_and_kept(self, tmp_path: Path, fake_network) -> None:
        target = tmp_path / "models" / "hand.task"
        config = HandsConfig(model_path=str(target))
        assert ensure_hand_model(config) == target and target.stat().st_size == MIN_MODEL_BYTES + 10
        assert not target.with_suffix(".task.part").exists()
        ensure_hand_model(config)
        assert len(fake_network["requests"]) == 1
        assert fake_network["requests"][0].get_header("User-agent") == "smart-desk-focus-assistant"

    def test_the_request_carries_no_personal_data(self, tmp_path: Path, fake_network) -> None:
        download_model("https://example.invalid/m.task", tmp_path / "m.task", "Model", HandModelError)
        request = fake_network["requests"][0]
        assert request.full_url == "https://example.invalid/m.task" and request.data is None
        assert dict(request.header_items()) == {"User-agent": "smart-desk-focus-assistant"}

    def test_a_cut_off_download_is_rejected_and_leaves_nothing_behind(self, tmp_path: Path, fake_network) -> None:
        fake_network["payload"] = b"tiny"
        target = tmp_path / "hand.task"
        with pytest.raises(HandModelError, match="too small"):
            download_model("https://example.invalid/m", target, "Hand model", HandModelError)
        assert not target.exists() and not list(tmp_path.glob("*.part"))

    def test_a_network_failure_gives_a_helpful_error_and_no_corrupt_file(self, tmp_path: Path, fake_network) -> None:
        fake_network["error"] = urllib.error.URLError("no route to host")
        target = tmp_path / "hand.task"
        with pytest.raises(HandModelError) as info:
            download_model("https://example.invalid/m", target, "Hand model", HandModelError)
        message = str(info.value)
        assert "no route to host" in message and "https://example.invalid/m" in message and str(target) in message
        assert not target.exists() and not list(tmp_path.glob("*.part"))

    def test_a_truncated_file_on_disk_is_not_trusted(self, tmp_path: Path) -> None:
        broken = tmp_path / "hand.task"
        broken.write_bytes(b"half a model")
        assert not model_is_present(broken)
        assert not model_is_present(tmp_path / "missing.task")


# --------------------------------------------------------------------------- #
# The real MediaPipe model (skipped when it has not been downloaded yet)
# --------------------------------------------------------------------------- #
needs_model = pytest.mark.skipif(
    not model_is_present(resolve_path(HandsConfig().model_path)),
    reason="models/hand_landmarker.task is not downloaded (run `python main.py --check` once)",
)


@needs_model
class TestRealHandLandmarker:
    """Real model, synthetic input.  A blank frame has no hand: this checks the API wiring, not accuracy."""

    def test_a_blank_frame_has_no_hands_and_timestamps_may_repeat_or_go_back(self) -> None:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        with HandTracker(HandsConfig()) as tracker:
            assert tracker.detect(blank, 10.0) == ()
            assert tracker.detect(blank, 10.0) == ()  # same timestamp: bumped internally, MediaPipe needs increasing ones
            assert tracker.detect(blank, 9.0) == ()
        tracker.close()  # closing twice is fine

    def test_the_skeleton_has_21_connections_between_valid_landmarks(self) -> None:
        connections = hand_connections()
        assert len(connections) == 21
        assert all(0 <= a < 21 and 0 <= b < 21 for a, b in connections)

    def test_a_broken_model_file_is_a_model_error_not_a_crash(self, tmp_path: Path) -> None:
        bogus = tmp_path / "bogus.task"
        bogus.write_bytes(b"not a model" * 200_000)  # big enough to pass the size check
        with pytest.raises(HandModelError, match="Failed to load"):
            HandTracker(HandsConfig(model_path=str(bogus)))

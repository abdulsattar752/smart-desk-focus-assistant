"""The detection gallery: when snapshots are taken, what is saved, and that it can be listed, exported and deleted.

These tests write real JPEG files into pytest's temporary folders (never into the project's ``activity/``).
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.activity import (
    ActivityRecorder,
    ActivityStore,
    CaptureGate,
    snapshot_image,
    status_of,
)
from src.core.recognition import HandsStatus, RecognitionStatus, RecognizedObject
from src.detection.hand_object import Association
from src.detection.object_catalog import UNKNOWN_LABEL
from src.utils.config import ActivityConfig, ConfigError
from tests.helpers import make_hand

H, N, X = Association.HELD, Association.NEAR, Association.NONE


def frame(width: int = 640, height: int = 480) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = (40, 60, 80)
    return image


def obj(label="cell phone", assoc=H, conf=0.85, box=(250, 170, 390, 310), *, uncertain=False, confirmed=True, source="yolo"):
    return RecognizedObject(label, conf, box, assoc, "", confirmed=confirmed, source=source, uncertain=uncertain)


def status(primary: RecognizedObject | None, hands=()) -> RecognitionStatus:
    return RecognitionStatus(
        objects_enabled=True,
        hands=HandsStatus(enabled=True, hands=tuple(hands)),
        objects=(primary,) if primary else (),
        primary=primary,
    )


class StepClock:
    """A wall clock that advances by one second each time it is read (distinct, ordered file names)."""

    def __init__(self) -> None:
        self.now = datetime(2026, 12, 22, 15, 30, 12)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture
def store(tmp_path: Path) -> ActivityStore:
    return ActivityStore(ActivityConfig(), root=tmp_path / "activity", clock=StepClock())


# --------------------------------------------------------------------------- #
class TestSnapshotImage:
    def test_it_never_modifies_the_camera_frame(self) -> None:
        original = frame()
        before = original.copy()
        snapshot_image(original, obj(), [make_hand()])
        assert np.array_equal(original, before)

    def test_the_default_is_a_crop_not_the_whole_frame(self) -> None:
        picture = snapshot_image(frame(), obj(), [make_hand()])
        assert picture.shape[0] < 480 and picture.shape[1] < 640

    def test_full_frame_keeps_the_whole_frame(self) -> None:
        assert snapshot_image(frame(), obj(), [make_hand()], full_frame=True).shape == (480, 640, 3)

    def test_the_box_and_label_are_drawn_on_the_picture(self) -> None:
        raw = frame()
        picture = snapshot_image(raw, obj(), [make_hand()], full_frame=True)
        assert (picture != raw).any(axis=2).sum() > 200, "box, label and hand skeleton must be visible"

    def test_the_crop_includes_the_hand_when_the_object_is_held(self) -> None:
        hand = make_hand(center=(160.0, 240.0), size=100.0)  # far to the left of the object box
        held = snapshot_image(frame(), obj(box=(400, 200, 480, 280), assoc=H), [hand])
        alone = snapshot_image(frame(), obj(box=(400, 200, 480, 280), assoc=X), [hand])
        assert held.shape[1] > alone.shape[1], "a held object's crop must also contain the hand"

    def test_a_tiny_object_still_gets_a_usable_thumbnail(self) -> None:
        picture = snapshot_image(frame(), obj(box=(300, 220, 312, 232), assoc=X), [])
        assert min(picture.shape[:2]) >= 200

    def test_an_object_at_the_edge_is_clamped_into_the_frame(self) -> None:
        picture = snapshot_image(frame(), obj(box=(600, 440, 640, 480), assoc=X), [])
        assert picture.size > 0 and picture.shape[0] <= 480 and picture.shape[1] <= 640


class TestStatus:
    def test_status_words(self) -> None:
        assert status_of(obj()) == "confirmed"
        assert status_of(obj(uncertain=True)) == "uncertain"
        assert status_of(obj(UNKNOWN_LABEL, H, 0.3, uncertain=True)) == "unknown"


# --------------------------------------------------------------------------- #
class TestStore:
    def test_a_snapshot_is_a_real_jpeg_with_its_metadata(self, store: ActivityStore) -> None:
        record = store.save(frame(), obj(), [make_hand()], "Abdul Sattar, you are holding a mobile phone.")
        assert record is not None
        data = store.image_bytes(record)
        assert data is not None and data[:2] == b"\xff\xd8", "a JPEG starts with FF D8"
        decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.size > 0
        assert (record.label, record.confidence, record.association, record.in_hand) == ("mobile phone", 0.85, "held", True)
        assert (record.status, record.source) == ("confirmed", "yolo")
        assert record.sentence.startswith("Abdul Sattar, you are holding")
        assert record.captured_at == "2026-12-22T15:30:13" and record.time_text == "15:30:13" and record.date_text == "2026-12-22"

    def test_the_index_is_one_json_line_per_snapshot_and_has_no_pixels(self, store: ActivityStore) -> None:
        store.save(frame(), obj(), [], "a")
        store.save(frame(), obj("book", N, 0.7), [], "b")
        lines = (store.root / "detections.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2 and all(json.loads(line)["image"].endswith(".jpg") for line in lines)
        assert max(len(line) for line in lines) < 1000

    def test_records_are_listed_newest_first(self, store: ActivityStore) -> None:
        for name in ("a", "b", "c"):
            store.save(frame(), obj(name), [], name)
        assert [r.label for r in store.records()] == ["c", "b", "a"]

    def test_two_snapshots_in_the_same_millisecond_never_overwrite_each_other(self, tmp_path: Path) -> None:
        fixed = datetime(2026, 12, 22, 15, 30, 12)
        s = ActivityStore(ActivityConfig(), root=tmp_path / "a", clock=lambda: fixed)
        first, second = s.save(frame(), obj(), [], ""), s.save(frame(), obj(), [], "")
        assert first.id != second.id and len(list((tmp_path / "a" / "images").glob("*.jpg"))) == 2

    def test_unknown_objects_are_saved_with_their_status(self, store: ActivityStore) -> None:
        record = store.save(frame(), obj(UNKNOWN_LABEL, H, 0.3, uncertain=True), [make_hand()], "?")
        assert (record.label, record.status) == ("unknown object", "unknown")

    def test_a_label_with_odd_characters_makes_a_safe_file_name(self, store: ActivityStore) -> None:
        record = store.save(frame(), obj("../../etc/pass wd\\x"), [], "")
        assert "/" not in record.image and "\\" not in record.image and ".." not in record.image
        assert (store.root / "images" / record.image).is_file()

    def test_delete_removes_the_file_and_the_entry(self, store: ActivityStore) -> None:
        a, b = store.save(frame(), obj("a"), [], ""), store.save(frame(), obj("b"), [], "")
        assert store.delete([a.id]) == 1
        assert [r.id for r in store.records()] == [b.id]
        assert not (store.root / "images" / a.image).exists() and (store.root / "images" / b.image).exists()

    def test_deleting_an_unknown_id_changes_nothing(self, store: ActivityStore) -> None:
        store.save(frame(), obj(), [], "")
        assert store.delete(["does-not-exist"]) == 0 and store.delete([]) == 0 and store.count() == 1

    def test_delete_all_removes_every_image_even_strays(self, store: ActivityStore) -> None:
        store.save(frame(), obj("a"), [], "")
        store.save(frame(), obj("b"), [], "")
        (store.root / "images" / "stray.jpg").write_bytes(b"x")
        assert store.delete_all() == 2
        assert store.records() == [] and list((store.root / "images").glob("*.jpg")) == []

    def test_the_folder_is_size_limited_oldest_first(self, tmp_path: Path) -> None:
        s = ActivityStore(ActivityConfig(max_images=3), root=tmp_path / "a", clock=StepClock())
        for i in range(5):
            s.save(frame(), obj(f"thing{i}"), [], "")
        assert [r.label for r in s.records()] == ["thing4", "thing3", "thing2"]
        assert len(list((tmp_path / "a" / "images").glob("*.jpg"))) == 3

    def test_a_damaged_index_line_is_skipped(self, store: ActivityStore) -> None:
        store.save(frame(), obj("good"), [], "")
        with (store.root / "detections.jsonl").open("a", encoding="utf-8") as f:
            f.write("{not json\n[1,2,3]\n\n")
        assert [r.label for r in store.records()] == ["good"]

    def test_an_index_entry_pointing_outside_the_folder_is_ignored(self, store: ActivityStore, tmp_path: Path) -> None:
        secret = tmp_path / "secret.jpg"
        secret.write_bytes(b"private")
        record = store.save(frame(), obj(), [], "")
        entry = json.loads((store.root / "detections.jsonl").read_text(encoding="utf-8").splitlines()[0])
        entry.update(id="evil", image="../../secret.jpg")
        with (store.root / "detections.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        assert [r.id for r in store.records()] == [record.id], "path-traversal entries must be dropped"
        assert secret.read_bytes() == b"private"
        store.delete_all()
        assert secret.exists(), "deleting must never touch files outside the activity folder"

    def test_a_missing_image_file_is_reported_as_none(self, store: ActivityStore) -> None:
        record = store.save(frame(), obj(), [], "")
        (store.root / "images" / record.image).unlink()
        assert store.image_bytes(record) is None

    def test_an_empty_store_lists_nothing_and_uses_no_space(self, tmp_path: Path) -> None:
        s = ActivityStore(ActivityConfig(), root=tmp_path / "nothing")
        assert s.records() == [] and s.count() == 0 and s.total_bytes() == 0 and s.delete_all() == 0

    def test_total_bytes_counts_the_images(self, store: ActivityStore) -> None:
        store.save(frame(), obj(), [], "")
        assert store.total_bytes() > 500


class TestZip:
    def test_the_archive_has_every_image_and_a_csv_table(self, store: ActivityStore) -> None:
        records = [store.save(frame(), obj(name), [], f"said {name}") for name in ("phone", "cup")]
        with zipfile.ZipFile(io.BytesIO(store.zip_bytes())) as archive:
            names = set(archive.namelist())
            assert names == {"detections.csv", *(f"images/{r.image}" for r in records)}
            rows = list(csv.DictReader(io.StringIO(archive.read("detections.csv").decode("utf-8"))))
            assert [r["label"] for r in rows] == ["cup", "phone"]  # newest first, like the gallery
            assert rows[0]["sentence"] == "said cup" and rows[0]["in_hand"] == "True"
            assert archive.testzip() is None

    def test_a_selection_exports_only_the_chosen_snapshots(self, store: ActivityStore) -> None:
        a, b = store.save(frame(), obj("a"), [], ""), store.save(frame(), obj("b"), [], "")
        with zipfile.ZipFile(io.BytesIO(store.zip_bytes([b.id]))) as archive:
            assert f"images/{b.image}" in archive.namelist() and f"images/{a.image}" not in archive.namelist()

    def test_an_empty_gallery_still_gives_a_valid_archive(self, tmp_path: Path) -> None:
        with zipfile.ZipFile(io.BytesIO(ActivityStore(ActivityConfig(), root=tmp_path / "x").zip_bytes())) as archive:
            assert archive.namelist() == ["detections.csv"]


# --------------------------------------------------------------------------- #
class TestCaptureGate:
    def run(self, gate: CaptureGate, sequence: list[tuple[float, RecognizedObject | None]]) -> list[float]:
        captured = []
        for now, primary in sequence:
            if gate.propose(primary, now):
                gate.commit(primary, now)
                captured.append(now)
        return captured

    def test_an_object_is_captured_once_not_every_frame(self) -> None:
        gate = CaptureGate(ActivityConfig())
        assert self.run(gate, [(t / 10, obj()) for t in range(300)]) == [0.0]

    def test_a_different_object_is_captured_after_the_short_gap(self) -> None:
        gate = CaptureGate(ActivityConfig(min_gap_seconds=1.0))
        seq = [(t / 10, obj("cell phone")) for t in range(30)] + [(3 + t / 10, obj("book")) for t in range(30)]
        assert self.run(gate, seq) == [0.0, 3.0]

    def test_the_minimum_gap_is_respected_between_two_objects(self) -> None:
        gate = CaptureGate(ActivityConfig(min_gap_seconds=1.0))
        seq = [(0.0, obj("a")), (0.3, obj("b")), (0.6, obj("b")), (1.1, obj("b"))]
        assert self.run(gate, seq) == [0.0, 1.1]

    def test_stronger_evidence_about_the_same_object_is_captured(self) -> None:
        gate = CaptureGate(ActivityConfig(min_gap_seconds=0.0, capture_cooldown_seconds=0.0))
        assert self.run(gate, [(0.0, obj("cup", N)), (1.0, obj("cup", N)), (2.0, obj("cup", H))]) == [0.0, 2.0]

    def test_a_sure_name_after_a_guess_is_captured(self) -> None:
        gate = CaptureGate(ActivityConfig(min_gap_seconds=0.0, capture_cooldown_seconds=0.0))
        assert self.run(gate, [(0.0, obj("cup", H, uncertain=True)), (1.0, obj("cup", H))]) == [0.0, 1.0]

    def test_weaker_evidence_is_not_captured_again(self) -> None:
        gate = CaptureGate(ActivityConfig(min_gap_seconds=0.0, capture_cooldown_seconds=0.0))
        assert self.run(gate, [(0.0, obj("cup", H)), (1.0, obj("cup", N)), (2.0, obj("cup", H))]) == [0.0]

    def test_returning_inside_the_cooldown_is_not_captured_but_after_it_is(self) -> None:
        gate = CaptureGate(ActivityConfig(capture_cooldown_seconds=10.0, min_gap_seconds=0.0))
        seq = [(0.0, obj()), (1.0, None), (2.0, obj()), (11.0, None), (12.0, obj())]
        assert self.run(gate, seq) == [0.0, 12.0]

    def test_without_an_object_nothing_is_captured(self) -> None:
        assert self.run(CaptureGate(ActivityConfig()), [(t, None) for t in range(10)]) == []

    def test_unconfirmed_objects_are_never_captured(self) -> None:
        assert self.run(CaptureGate(ActivityConfig()), [(0.0, obj(confirmed=False))]) == []

    def test_only_in_hand_skips_objects_that_are_not_near_a_hand(self) -> None:
        assert self.run(CaptureGate(ActivityConfig(only_in_hand=True)), [(0.0, obj("cup", X))]) == []
        assert self.run(CaptureGate(ActivityConfig(only_in_hand=False)), [(0.0, obj("cup", X))]) == [0.0]

    def test_unknown_objects_in_the_hand_are_captured(self) -> None:
        assert self.run(CaptureGate(ActivityConfig()), [(0.0, obj(UNKNOWN_LABEL, H, 0.3, uncertain=True))]) == [0.0]

    def test_disabled_captures_nothing(self) -> None:
        assert self.run(CaptureGate(ActivityConfig(enabled=False)), [(0.0, obj())]) == []

    def test_reset_forgets_the_history(self) -> None:
        gate = CaptureGate(ActivityConfig(capture_cooldown_seconds=100.0))
        assert self.run(gate, [(0.0, obj())]) == [0.0]
        gate.reset()
        assert self.run(gate, [(5.0, obj())]) == [5.0]


class TestRecorder:
    def test_a_new_object_is_saved_once(self, tmp_path: Path) -> None:
        rec = ActivityRecorder(ActivityConfig(), ActivityStore(ActivityConfig(), root=tmp_path / "a"))
        for t in range(50):
            rec.consider(frame(), status(obj(), [make_hand()]), t / 10, "sentence")
        assert rec.store.count() == 1 and rec.last_record is not None and rec.last_record.sentence == "sentence"

    def test_switching_capture_off_saves_nothing(self, tmp_path: Path) -> None:
        cfg = ActivityConfig(enabled=False)
        rec = ActivityRecorder(cfg, ActivityStore(cfg, root=tmp_path / "a"))
        assert rec.consider(frame(), status(obj()), 0.0) is None and rec.store.count() == 0

    def test_it_can_be_switched_on_while_running(self, tmp_path: Path) -> None:
        off = ActivityConfig(enabled=False)
        rec = ActivityRecorder(off, ActivityStore(off, root=tmp_path / "a"))
        rec.consider(frame(), status(obj()), 0.0)
        rec.update_config(ActivityConfig(enabled=True))
        assert rec.consider(frame(), status(obj()), 1.0) is not None

    def test_recognition_being_off_saves_nothing(self, tmp_path: Path) -> None:
        rec = ActivityRecorder(ActivityConfig(), ActivityStore(ActivityConfig(), root=tmp_path / "a"))
        off = RecognitionStatus(objects_enabled=False, primary=obj())
        assert rec.consider(frame(), off, 0.0) is None

    def test_a_disk_error_never_stops_the_camera_loop_and_is_not_retried_every_frame(self, tmp_path: Path) -> None:
        class FullDisk(ActivityStore):
            calls = 0

            def save(self, *args, **kwargs):  # noqa: ANN002, ANN003
                FullDisk.calls += 1
                raise OSError("No space left on device")

        cfg = ActivityConfig()
        rec = ActivityRecorder(cfg, FullDisk(cfg, root=tmp_path / "a"))
        for t in range(30):
            rec.consider(frame(), status(obj()), t / 10, "")
        assert rec.last_error and "No space left" in rec.last_error
        assert FullDisk.calls == 1, "a failing disk must be retried at the capture cooldown, not on every frame"

    def test_a_new_session_may_capture_the_same_object_again(self, tmp_path: Path) -> None:
        rec = ActivityRecorder(ActivityConfig(), ActivityStore(ActivityConfig(), root=tmp_path / "a"))
        rec.consider(frame(), status(obj()), 0.0)
        rec.reset()
        rec.consider(frame(), status(obj()), 1.0)
        assert rec.store.count() == 2

    def test_changing_the_folder_starts_a_new_store(self, tmp_path: Path) -> None:
        rec = ActivityRecorder(ActivityConfig(folder=str(tmp_path / "one")))
        rec.consider(frame(), status(obj("a")), 0.0)
        rec.update_config(ActivityConfig(folder=str(tmp_path / "two")))
        rec.consider(frame(), status(obj("b")), 100.0)
        assert (tmp_path / "one" / "detections.jsonl").is_file() and (tmp_path / "two" / "detections.jsonl").is_file()


class TestConfig:
    def test_defaults_capture_a_crop_not_the_whole_frame(self) -> None:
        cfg = ActivityConfig()
        assert cfg.enabled and cfg.only_in_hand and not cfg.full_frame and cfg.max_images == 200

    @pytest.mark.parametrize(
        "field, value",
        [("folder", " "), ("capture_cooldown_seconds", -1.0), ("min_gap_seconds", -1.0), ("jpeg_quality", 10), ("max_images", 0)],
    )
    def test_invalid_values_are_rejected(self, field: str, value: object) -> None:
        with pytest.raises(ConfigError):
            ActivityConfig(**{field: value})

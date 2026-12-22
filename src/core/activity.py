"""The detection gallery: a snapshot of what you held, saved on your own computer.

Whenever a *new* object appears in your hand, the app can save a small picture of it together with
what it knew at that moment (name, confidence, was it in a hand, when).  The dashboard shows these
as a gallery with download and delete buttons.

Privacy
-------
* Nothing is uploaded.  Files live in ``ACTIVITY_FOLDER`` (default ``activity/``, git-ignored).
* By default the picture is a **crop around the hand and the object**, not the whole camera frame.
  ``ACTIVITY_FULL_FRAME=true`` saves the whole frame (your face is then in it).
* Automatic capture can be switched off (``ACTIVITY_ENABLED=false`` or the dashboard toggle) and
  every snapshot can be deleted from the dashboard.
* The folder is size-limited (``ACTIVITY_MAX_IMAGES``): the oldest snapshots are removed first.

Layout::

    activity/
        detections.jsonl        one JSON line per snapshot (metadata only, no pixels)
        images/20261222-153012-483-mobile-phone.jpg

The decision *when* to capture is pure logic (:class:`CaptureGate`); writing files is
:class:`ActivityStore`; :class:`ActivityRecorder` joins the two for the pipeline.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import json
import logging
import os
import re
import threading
import zipfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.core.recognition import HandsStatus, RecognitionStatus, RecognizedObject
from src.detection.hand_object import Association, rank
from src.detection.hand_tracking import HandLandmarks
from src.utils.config import ActivityConfig, resolve_path
from src.utils.drawing import draw_hands, draw_objects

logger = logging.getLogger(__name__)

INDEX_FILE = "detections.jsonl"
IMAGES_DIR = "images"
_SAFE_IMAGE_NAME = re.compile(r"^[A-Za-z0-9._-]+\.jpg$")  # what we write; anything else in the index is ignored
_MIN_CROP_SIDE = 240


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ActivityRecord:
    """One saved snapshot.

    Attributes:
        id: Unique, file-name-safe identifier (also the image's file name without ``.jpg``).
        captured_at: Local date and time, ISO format (``2026-12-22T15:30:12``).
        label: The name that was spoken ("mobile phone") or ``"unknown object"``.
        confidence: 0..1 as reported by the model that named it.
        association: ``"held"``, ``"near"`` or ``"none"`` (relation to the hand).
        in_hand: True if the object was held or near a hand.
        status: ``"confirmed"`` (confident name), ``"uncertain"`` (a guess) or ``"unknown"``.
        source: Which recogniser named it (``"yolo"`` or ``"openvocab"``).
        sentence: What the assistant says about it.
        image: File name inside ``images/``.
    """

    id: str
    captured_at: str
    label: str
    confidence: float
    association: str
    in_hand: bool
    status: str
    source: str
    sentence: str
    image: str

    @property
    def date_text(self) -> str:
        return self.captured_at[:10]

    @property
    def time_text(self) -> str:
        return self.captured_at[11:19]


def status_of(obj: RecognizedObject) -> str:
    """``"unknown"`` / ``"uncertain"`` / ``"confirmed"``: how sure the app is about ``obj``'s name."""
    if obj.is_unknown:
        return "unknown"
    return "uncertain" if obj.uncertain else "confirmed"


# --------------------------------------------------------------------------- #
# Picture
# --------------------------------------------------------------------------- #
def snapshot_image(
    frame_bgr: np.ndarray,
    obj: RecognizedObject,
    hands: Sequence[HandLandmarks],
    *,
    full_frame: bool = False,
) -> np.ndarray:
    """The picture to save: the object's box and label (and the hands) drawn on a copy of the frame.

    Args:
        frame_bgr: The *unannotated* camera frame; it is never modified.
        obj: The object that triggered the snapshot.
        hands: Visible hands (drawn, and included in the crop when the object is held or near one).
        full_frame: Keep the whole frame instead of cropping to the hand and object.
    """
    canvas = frame_bgr.copy()
    status = RecognitionStatus(objects_enabled=True, hands=HandsStatus(enabled=True, hands=tuple(hands)), objects=(obj,), primary=obj)
    draw_hands(canvas, status.hands)
    draw_objects(canvas, status)
    if full_frame:
        return canvas

    height, width = canvas.shape[:2]
    x1, y1, x2, y2 = obj.box
    if obj.association is not Association.NONE:  # keep the hand in the picture: it is the evidence
        for hand in hands:
            hx1, hy1, hx2, hy2 = hand.bounding_box
            x1, y1, x2, y2 = min(x1, hx1), min(y1, hy1), max(x2, hx2), max(y2, hy2)
    pad_x, pad_y = 0.2 * (x2 - x1), 0.2 * (y2 - y1)
    x1, y1, x2, y2 = x1 - pad_x, y1 - pad_y - 4, x2 + pad_x, y2 + pad_y + 26  # room for the label under the box
    # Never smaller than a sensible thumbnail: grow around the centre, then clamp into the frame.
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half_w, half_h = max((x2 - x1) / 2, _MIN_CROP_SIDE / 2), max((y2 - y1) / 2, _MIN_CROP_SIDE / 2)
    left, right = int(max(0, cx - half_w)), int(min(width, cx + half_w))
    top, bottom = int(max(0, cy - half_h)), int(min(height, cy + half_h))
    return canvas[top:bottom, left:right]


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #
class ActivityStore:
    """Saves snapshots and their metadata, lists them, deletes them and exports them as a ZIP.

    Thread-safe: the vision worker writes while the dashboard reads and deletes.

    Args:
        config: Folder, JPEG quality and size limit.
        root: Folder to use instead of ``config.folder`` (tests).
        clock: Returns the current local time (tests).
    """

    def __init__(
        self,
        config: ActivityConfig,
        root: Path | None = None,
        clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        self._config = config
        self._root = Path(root) if root is not None else resolve_path(config.folder)
        self._clock = clock
        self._lock = threading.RLock()

    @property
    def root(self) -> Path:
        return self._root

    def update_config(self, config: ActivityConfig) -> None:
        """Apply a new JPEG quality / size limit.  (A changed folder needs a new store.)"""
        self._config = config

    # ------------------------------------------------------------------ #
    @property
    def _images(self) -> Path:
        return self._root / IMAGES_DIR

    @property
    def _index(self) -> Path:
        return self._root / INDEX_FILE

    def save(
        self,
        frame_bgr: np.ndarray,
        obj: RecognizedObject,
        hands: Sequence[HandLandmarks],
        sentence: str = "",
    ) -> ActivityRecord | None:
        """Write a snapshot of ``obj`` and return its record (``None`` if the picture could not be encoded)."""
        picture = snapshot_image(frame_bgr, obj, hands, full_frame=self._config.full_frame)
        if picture.size == 0:
            return None
        ok, encoded = cv2.imencode(".jpg", picture, [int(cv2.IMWRITE_JPEG_QUALITY), self._config.jpeg_quality])
        if not ok:
            return None

        with self._lock:
            self._images.mkdir(parents=True, exist_ok=True)
            now = self._clock()
            label = obj.spoken_name
            slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:30] or "object"
            base = f"{now:%Y%m%d-%H%M%S}-{now.microsecond // 1000:03d}-{slug}"
            record_id, suffix = base, 1
            while (self._images / f"{record_id}.jpg").exists():
                suffix += 1
                record_id = f"{base}-{suffix}"
            (self._images / f"{record_id}.jpg").write_bytes(encoded.tobytes())

            record = ActivityRecord(
                id=record_id,
                captured_at=now.strftime("%Y-%m-%dT%H:%M:%S"),
                label=label,
                confidence=round(float(obj.confidence), 3),
                association=obj.association.value,
                in_hand=obj.association is not Association.NONE,
                status=status_of(obj),
                source=obj.source,
                sentence=sentence,
                image=f"{record_id}.jpg",
            )
            with self._index.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(dataclasses.asdict(record), ensure_ascii=False) + "\n")
            self._prune()
        logger.info("Activity snapshot saved: %s (%.0f%%)", label, 100 * obj.confidence)
        return record

    def records(self) -> list[ActivityRecord]:
        """All snapshots, newest first.  Damaged lines in the index are skipped."""
        with self._lock:
            return list(reversed(self._read_all()))

    def get(self, record_id: str) -> ActivityRecord | None:
        return next((r for r in self.records() if r.id == record_id), None)

    def image_bytes(self, record: ActivityRecord) -> bytes | None:
        """The JPEG bytes of ``record`` (``None`` if the file was removed by hand)."""
        if not _SAFE_IMAGE_NAME.match(record.image):
            return None
        path = self._images / record.image
        try:
            return path.read_bytes()
        except OSError:
            return None

    def count(self) -> int:
        return len(self.records())

    def total_bytes(self) -> int:
        """Disk space used by the images."""
        with self._lock:
            return sum(p.stat().st_size for p in self._images.glob("*.jpg")) if self._images.is_dir() else 0

    def delete(self, record_ids: Iterable[str]) -> int:
        """Delete snapshots (image file and index entry).  Returns how many were removed."""
        wanted = set(record_ids)
        if not wanted:
            return 0
        with self._lock:
            keep, removed = [], 0
            for record in self._read_all():
                if record.id in wanted:
                    self._remove_image(record)
                    removed += 1
                else:
                    keep.append(record)
            self._write_all(keep)
        return removed

    def delete_all(self) -> int:
        """Delete every snapshot, including stray image files, and empty the index."""
        with self._lock:
            count = len(self._read_all())
            if self._images.is_dir():
                for path in self._images.glob("*.jpg"):
                    path.unlink(missing_ok=True)
            self._write_all([])
        return count

    def zip_bytes(self, record_ids: Iterable[str] | None = None) -> bytes:
        """A ZIP archive with the images and a ``detections.csv`` table (all snapshots by default)."""
        with self._lock:
            records = list(reversed(self._read_all()))
            if record_ids is not None:
                wanted = set(record_ids)
                records = [r for r in records if r.id in wanted]
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                table = io.StringIO()
                writer = csv.writer(table)
                writer.writerow([f.name for f in dataclasses.fields(ActivityRecord)])
                for record in records:
                    writer.writerow([getattr(record, f.name) for f in dataclasses.fields(ActivityRecord)])
                    data = self.image_bytes(record)
                    if data is not None:
                        archive.writestr(f"images/{record.image}", data, compress_type=zipfile.ZIP_STORED)
                archive.writestr("detections.csv", table.getvalue(), compress_type=zipfile.ZIP_DEFLATED)
            return buffer.getvalue()

    # ------------------------------------------------------------------ #
    def _read_all(self) -> list[ActivityRecord]:
        """Records oldest first."""
        if not self._index.is_file():
            return []
        names = {f.name for f in dataclasses.fields(ActivityRecord)}
        records: list[ActivityRecord] = []
        with self._index.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    data = json.loads(line)
                    if not isinstance(data, dict):
                        continue  # valid JSON, but not a record (e.g. a list)
                    record = ActivityRecord(**{k: v for k, v in data.items() if k in names})
                except (ValueError, TypeError):
                    continue  # a damaged or foreign line must not break the gallery
                if _SAFE_IMAGE_NAME.match(record.image):
                    records.append(record)
        return records

    def _write_all(self, records: Sequence[ActivityRecord]) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        temporary = self._index.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(dataclasses.asdict(record), ensure_ascii=False) + "\n")
        os.replace(temporary, self._index)  # readers see either the old or the new index, never half of one

    def _remove_image(self, record: ActivityRecord) -> None:
        if _SAFE_IMAGE_NAME.match(record.image):
            (self._images / record.image).unlink(missing_ok=True)

    def _prune(self) -> None:
        records = self._read_all()
        excess = len(records) - self._config.max_images
        if excess <= 0:
            return
        for record in records[:excess]:
            self._remove_image(record)
        self._write_all(records[excess:])


# --------------------------------------------------------------------------- #
# When to capture
# --------------------------------------------------------------------------- #
def _level(obj: RecognizedObject) -> int:
    return rank(obj.association) * 2 + (0 if obj.uncertain else 1)


class CaptureGate:
    """Decides, without touching the disk, whether the current object deserves a new snapshot.

    * A snapshot is taken once per appearance, not every frame.
    * A different object, or stronger evidence about the same one (near -> held, a guess -> a sure
      name), is captured straight away.
    * The same object is not captured again within ``capture_cooldown_seconds``.
    * Unconfirmed objects are never captured.  With ``only_in_hand`` an object that is not near a hand is not
      captured either.
    """

    def __init__(self, config: ActivityConfig) -> None:
        self._config = config
        self._current: tuple[str, int] | None = None
        self._last_any: float | None = None
        self._last_by_label: dict[str, float] = {}

    def update_config(self, config: ActivityConfig) -> None:
        self._config = config

    def reset(self) -> None:
        self._current = None
        self._last_any = None
        self._last_by_label.clear()

    def propose(self, obj: RecognizedObject | None, now: float) -> bool:
        """True if ``obj`` should be captured now.  The only state it touches is "the object has left"."""
        cfg = self._config
        if obj is None:
            self._current = None  # it left: the next appearance counts as new
            return False
        if not cfg.enabled or not obj.confirmed:
            return False
        if cfg.only_in_hand and obj.association is Association.NONE:
            return False
        if self._last_any is not None and now - self._last_any < cfg.min_gap_seconds:
            return False
        if self._current is not None and self._current[0] == obj.label and _level(obj) <= self._current[1]:
            return False
        last_same = self._last_by_label.get(obj.label)
        return not (last_same is not None and now - last_same < cfg.capture_cooldown_seconds)

    def commit(self, obj: RecognizedObject, now: float) -> None:
        """Record that ``obj`` was captured (or that an attempt was made) at ``now``."""
        level = _level(obj)
        if self._current is not None and self._current[0] == obj.label:
            level = max(level, self._current[1])
        self._current = (obj.label, level)
        self._last_any = now
        self._last_by_label[obj.label] = now


_SHARED_STORES: dict[Path, ActivityStore] = {}
_SHARED_LOCK = threading.Lock()


def shared_store(config: ActivityConfig) -> ActivityStore:
    """The one :class:`ActivityStore` for ``config.folder`` in this process.

    The vision worker saves snapshots while the dashboard lists and deletes them.  Both must use the
    *same* store object, because the store's lock is what keeps a delete (which rewrites the index)
    from racing a save (which appends to it).
    """
    root = resolve_path(config.folder)
    with _SHARED_LOCK:
        store = _SHARED_STORES.get(root)
        if store is None:
            store = _SHARED_STORES[root] = ActivityStore(config)
        else:
            store.update_config(config)
        return store


class ActivityRecorder:
    """The pipeline's single entry point: ``consider(frame, recognition, now)`` after each frame.

    Args:
        config: Activity settings.
        store: Where snapshots go (defaults to ``ActivityStore(config)``).
    """

    def __init__(self, config: ActivityConfig, store: ActivityStore | None = None) -> None:
        self._config = config
        self._store = store or shared_store(config)
        self._gate = CaptureGate(config)
        self.last_record: ActivityRecord | None = None
        self.last_error: str | None = None

    @property
    def store(self) -> ActivityStore:
        return self._store

    def update_config(self, config: ActivityConfig) -> None:
        if config.folder != self._config.folder:
            self._store = shared_store(config)  # the folder changed: start using the new one
        else:
            self._store.update_config(config)
        self._gate.update_config(config)
        self._config = config

    def reset(self) -> None:
        """New session: forget what was captured recently (saved files are untouched)."""
        self._gate.reset()
        self.last_record = None

    def consider(
        self,
        frame_bgr: np.ndarray,
        recognition: RecognitionStatus,
        now: float,
        sentence: str = "",
    ) -> ActivityRecord | None:
        """Save a snapshot if the gate says so.  Never raises: a full disk must not stop the camera loop."""
        primary = recognition.primary if recognition.objects_enabled else None
        if not self._gate.propose(primary, now) or primary is None:
            return None
        record: ActivityRecord | None = None
        try:
            record = self._store.save(frame_bgr, primary, recognition.hands.hands, sentence)
            self.last_error = None
        except OSError as exc:
            self.last_error = f"Could not save the snapshot: {exc}"
            logger.error(self.last_error)
        self._gate.commit(primary, now)  # also after a failure, so a broken disk is retried slowly, not every frame
        if record is not None:
            self.last_record = record
        return record

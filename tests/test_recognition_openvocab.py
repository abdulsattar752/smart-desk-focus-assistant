"""The open-vocabulary tier inside the recognition engine (scripted fake model; no process, no weights).

Each rule from the design is exercised on its own: when a request is sent, which results count, how a name
is confirmed, what is thrown away as background, how the two recognisers are merged and when old evidence
is forgotten.  What the real model gets right on real photos is measured separately (see docs).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.core.recognition import RecognitionEngine, RecognizedObject
from src.detection.hand_object import Association
from src.detection.object_catalog import UNKNOWN_LABEL
from src.detection.openvocab import model_labels
from src.detection.openvocab_client import STATE_ERROR, STATE_LOADING, STATE_READY, OpenVocabInfo, OpenVocabResult
from src.utils.config import Settings
from tests.helpers import make_hand
from tests.test_recognition import FRAME, FakeHands, FakeYolo, Run, box

H, N, X = Association.HELD, Association.NEAR, Association.NONE
HAND = make_hand(center=(320, 240), size=100)  # fingertips near (290..350, 190); crop region is about (210,130)-(410,350)
REGION_FINGERTIP_BOX = (260, 180, 360, 300)  # frame pixels: covers the fingertips -> HELD
BESIDE_THE_HAND = (390, 320, 410, 348)  # inside the crop but more than 0.35 hand-sizes from the hand -> background


def logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


class FakeOpenVocab:
    """A scripted stand-in for the model-process client."""

    def __init__(self) -> None:
        self.labels, self.negatives = model_labels()
        self.state, self.busy = STATE_READY, False
        self.submits: list[tuple[np.ndarray, tuple]] = []
        self.results: list[OpenVocabResult] = []
        self.configs: list = []
        self.started = self.closed = False

    @property
    def info(self) -> OpenVocabInfo:
        return OpenVocabInfo(self.state, "", self.busy, 1.0, len(self.results))

    def start(self) -> None:
        self.started = True

    def submit(self, image: np.ndarray, meta=None) -> bool:
        if self.state != STATE_READY or self.busy:
            return False
        self.submits.append((image, meta))
        self.busy = True
        return True

    def poll(self):
        result, self.results = (self.results[-1] if self.results else None), []
        return result

    def apply_config(self, config) -> None:
        self.configs.append(config)

    def close(self) -> None:
        self.closed = True

    def reply(self, *hits: tuple[str, float, tuple[int, int, int, int]], rivals: dict[str, float] | None = None) -> None:
        """Answer the last request: each hit is ``(label, score, frame-pixel box)``; ``rivals`` adds a second name per box."""
        image, meta = self.submits[-1]
        (left, top, right, bottom), hands = meta
        width, height = right - left, bottom - top
        logits = np.full((max(1, len(hits)), len(self.labels)), logit(0.003), dtype=np.float32)
        boxes = np.tile(np.array([0.5, 0.5, 0.05, 0.05], dtype=np.float32), (logits.shape[0], 1))
        for row, (label, score, (x1, y1, x2, y2)) in enumerate(hits):
            logits[row, self.labels.index(label)] = logit(score)
            for rival, rival_score in (rivals or {}).items():
                logits[row, self.labels.index(rival)] = logit(rival_score)
            boxes[row] = [((x1 + x2) / 2 - left) / width, ((y1 + y2) / 2 - top) / height, (x2 - x1) / width, (y2 - y1) / height]
        if not hits:
            logits[:] = logit(0.003)
        self.busy = False
        self.results.append(OpenVocabResult(meta, logits, boxes, 1.0))


def make_ov_engine(**openvocab: object):
    settings = Settings().updated("objects", confirm_detections=2, clear_detections=3).updated("openvocab", **openvocab)
    hands, yolo, ov = FakeHands(), FakeYolo(), FakeOpenVocab()
    engine = RecognitionEngine(settings, hand_tracker=hands, openvocab=ov)  # type: ignore[arg-type]
    engine.attach_yolo(yolo)  # type: ignore[arg-type]
    hands.hands = (HAND,)
    return engine, hands, yolo, ov, Run(engine, yolo)


def cycle(run: Run, ov: FakeOpenVocab, *hits, **kwargs):
    """One full round trip: a frame sends the request, the model answers, the next frame reads the answer."""
    run.t += 1.1
    run.see()
    assert ov.busy, "a request should have been sent"
    ov.reply(*hits, **kwargs)
    run.t += 0.1
    return run.see()


class TestRequests:
    def test_a_picture_of_the_area_around_the_hand_is_sent_when_a_hand_is_visible(self) -> None:
        _, _, _, ov, run = make_ov_engine()
        run.see()
        assert len(ov.submits) == 1
        image, (region, hands) = ov.submits[0]
        left, top, right, bottom = region
        assert image.shape[:2] == (bottom - top, right - left)
        assert left < 270 and top < 190 and right > 350 and bottom > 290, "the hand plus padding, not the whole frame"
        assert (right - left) * (bottom - top) < 0.5 * 640 * 480
        assert hands == (HAND,)

    def test_nothing_is_sent_without_a_hand(self) -> None:
        _, hands, _, ov, run = make_ov_engine()
        hands.hands = ()
        run.see(times=5)
        assert ov.submits == []

    def test_only_one_request_is_in_flight_and_requests_are_spaced_by_the_interval(self) -> None:
        _, _, _, ov, run = make_ov_engine(interval_seconds=1.0)
        run.see(times=3)  # frames at 0.3, 0.6, 0.9 s: the first request (sent at 0.3 s) is still unanswered
        assert len(ov.submits) == 1
        ov.reply()
        run.t = 0.3 + 0.55
        run.see()  # now 0.85 s after the request was sent: answered, but the interval (1 s) has not passed
        assert len(ov.submits) == 1
        run.t = 0.3 + 0.8
        run.see()  # 1.1 s after the request
        assert len(ov.submits) == 2

    @pytest.mark.parametrize("state", [STATE_LOADING, STATE_ERROR])
    def test_nothing_is_sent_while_the_model_is_not_ready(self, state: str) -> None:
        _, _, _, ov, run = make_ov_engine()
        ov.state = state
        run.see(times=3)
        assert ov.submits == []

    def test_a_confident_yolo_name_in_the_hand_saves_the_cpu(self) -> None:
        _, _, _, ov, run = make_ov_engine()
        run.see(box("cell phone", 0.85), times=2)  # YOLO confirms a held phone with a high score
        ov.submits.clear()
        run.t += 2
        run.see(box("cell phone", 0.85))
        assert ov.submits == []

    def test_an_unsure_yolo_name_still_asks_the_second_model(self) -> None:
        _, _, _, ov, run = make_ov_engine()
        run.see(box("cup", 0.5), times=2)  # confirmed but below the "sure" level
        ov.busy = False
        ov.submits.clear()
        run.t += 2
        run.see(box("cup", 0.5))
        assert len(ov.submits) == 1

    def test_skip_when_sure_can_be_turned_off(self) -> None:
        _, _, _, ov, run = make_ov_engine(skip_when_sure=False)
        run.see(box("cell phone", 0.85), times=2)
        ov.busy = False
        ov.submits.clear()
        run.t += 2
        run.see(box("cell phone", 0.85))
        assert len(ov.submits) == 1

    def test_switched_off_means_no_request_and_an_off_status(self) -> None:
        _, _, _, ov, run = make_ov_engine(enabled=False)
        status = run.see(times=3)
        assert ov.submits == [] and status.openvocab.state == "off"

    def test_the_status_carries_the_model_state_for_the_dashboard(self) -> None:
        _, _, _, ov, run = make_ov_engine()
        ov.state = STATE_LOADING
        assert run.see().openvocab.state == STATE_LOADING


class TestNaming:
    def test_a_name_needs_two_results_in_a_row_before_it_is_used(self) -> None:
        _, _, _, ov, run = make_ov_engine()
        first = cycle(run, ov, ("pen", 0.80, REGION_FINGERTIP_BOX))
        assert first.primary is None and first.objects == ()
        assert [c.label for c in first.candidates] == ["pen"], "seen once: drawn thinly, never announced"
        second = cycle(run, ov, ("pen", 0.80, REGION_FINGERTIP_BOX))
        assert second.primary is not None
        assert (second.primary.label, second.primary.source, second.primary.association) == ("pen", "openvocab", H)
        assert second.primary.confirmed and not second.primary.uncertain

    def test_a_single_flash_never_confirms(self) -> None:
        _, _, _, ov, run = make_ov_engine()
        cycle(run, ov, ("pen", 0.80, REGION_FINGERTIP_BOX))
        cycle(run, ov)  # gone
        status = cycle(run, ov, ("pen", 0.80, REGION_FINGERTIP_BOX))
        assert status.primary is None

    def test_a_lower_score_is_still_a_name_but_marked_as_a_guess(self) -> None:
        _, _, _, ov, run = make_ov_engine()
        for _ in range(2):
            status = cycle(run, ov, ("pen", 0.50, REGION_FINGERTIP_BOX))
        assert status.primary.label == "pen" and status.primary.uncertain, "0.50 is below the sure level of 0.60"

    def test_a_close_rival_name_in_the_same_group_is_spoken_as_a_guess(self) -> None:
        _, _, _, ov, run = make_ov_engine()
        for _ in range(2):
            status = cycle(run, ov, ("book", 0.80, REGION_FINGERTIP_BOX), rivals={"notebook": 0.77})
        assert status.primary.label == "book" and status.primary.uncertain

    def test_a_close_rival_from_another_group_means_unknown_not_a_wrong_name(self) -> None:
        """The failure seen on real photos: a mouse scored almost as high as 'mobile phone'."""
        _, _, _, ov, run = make_ov_engine()
        for _ in range(2):
            status = cycle(run, ov, ("mobile phone", 0.64, REGION_FINGERTIP_BOX), rivals={"computer mouse": 0.60})
        assert status.primary is not None and status.primary.label == UNKNOWN_LABEL
        assert status.primary.association is H

    def test_an_unclear_object_that_only_hovers_near_the_hand_is_not_reported_at_all(self) -> None:
        _, _, _, ov, run = make_ov_engine()
        near_only = (360, 195, 440, 260)  # beside the fingertips: near, but no fingertip inside
        for _ in range(3):
            status = cycle(run, ov, ("mobile phone", 0.64, near_only), rivals={"computer mouse": 0.60})
        assert status.primary is None and status.candidates == ()

    def test_a_named_object_near_the_hand_is_reported_as_near(self) -> None:
        _, _, _, ov, run = make_ov_engine()
        near_only = (360, 195, 440, 260)
        for _ in range(2):
            status = cycle(run, ov, ("stapler", 0.80, near_only))
        assert status.primary is not None and status.primary.association is N

    def test_objects_that_do_not_touch_the_hand_are_background_and_ignored(self) -> None:
        _, _, _, ov, run = make_ov_engine()
        for _ in range(3):
            status = cycle(run, ov, ("book", 0.90, BESIDE_THE_HAND))
        assert status.primary is None and status.objects == () and status.candidates == ()

    def test_the_hand_itself_is_never_reported_as_an_object(self) -> None:
        _, _, _, ov, run = make_ov_engine()
        for _ in range(3):
            status = cycle(run, ov, ("hand", 0.95, REGION_FINGERTIP_BOX))
        assert status.primary is None and status.objects == ()

    def test_two_objects_are_both_tracked(self) -> None:
        _, _, _, ov, run = make_ov_engine()
        two = [("pen", 0.80, REGION_FINGERTIP_BOX), ("stapler", 0.75, (360, 195, 440, 260))]
        for _ in range(2):
            status = cycle(run, ov, *two)
        assert sorted(o.label for o in status.objects) == ["pen", "stapler"]
        assert status.primary.label == "pen", "held beats near"


class TestForgetting:
    def confirmed_pen(self):
        engine, hands, yolo, ov, run = make_ov_engine()
        for _ in range(2):
            status = cycle(run, ov, ("pen", 0.80, REGION_FINGERTIP_BOX))
        assert status.primary.label == "pen"
        return engine, hands, ov, run

    def test_an_object_stays_between_results_and_is_dropped_after_two_empty_ones(self) -> None:
        _, _, ov, run = self.confirmed_pen()
        assert run.see().primary.label == "pen", "no new result yet: it stays"
        cycle(run, ov)  # one empty result
        assert cycle(run, ov).primary is None, "two empty results in a row clear it"

    def test_when_the_hand_leaves_the_name_is_forgotten_quickly(self) -> None:
        _, hands, _, run = self.confirmed_pen()
        hands.hands = ()
        run.t += 1.0
        assert run.see().primary is not None, "a moment without a hand is tolerated"
        run.t += 2.5
        assert run.see().primary is None

    def test_a_model_that_stops_answering_cannot_keep_an_old_name_alive_forever(self) -> None:
        _, _, ov, run = self.confirmed_pen()
        run.t += 1.1
        run.see()  # a new request goes out and is never answered
        run.t += 13
        assert run.see().primary is None


class TestMerging:
    def obj(self, label, confidence=0.8, box=(100, 100, 200, 200), association=H, source="yolo", uncertain=False):
        return RecognizedObject(label, confidence, box, association, "", True, source, uncertain)

    def merge(self, yolo, openvocab):
        return RecognitionEngine._merge(yolo, openvocab)

    def test_a_confident_yolo_name_beats_an_overlapping_open_vocabulary_name(self) -> None:
        merged = self.merge([self.obj("cell phone", 0.9)], [self.obj("computer mouse", 0.95, source="openvocab")])
        assert [o.label for o in merged] == ["cell phone"]

    def test_an_unsure_yolo_name_is_replaced_by_a_clearly_better_open_vocabulary_name(self) -> None:
        """A held pen detected as 'toothbrush' by the 80-class model."""
        merged = self.merge([self.obj("toothbrush", 0.50, uncertain=True)], [self.obj("pen", 0.80, source="openvocab")])
        assert [(o.label, o.source) for o in merged] == [("pen", "openvocab")]

    def test_an_unsure_yolo_name_is_kept_when_the_other_model_is_even_less_sure(self) -> None:
        merged = self.merge([self.obj("cup", 0.55, uncertain=True)], [self.obj("glass", 0.50, source="openvocab", uncertain=True)])
        assert [o.label for o in merged] == ["cup"]

    def test_an_unknown_yolo_box_gets_a_name_from_the_other_model(self) -> None:
        merged = self.merge([self.obj(UNKNOWN_LABEL, 0.3)], [self.obj("charger", 0.7, source="openvocab")])
        assert [o.label for o in merged] == ["charger"]

    def test_an_open_vocabulary_unknown_never_replaces_a_name(self) -> None:
        merged = self.merge([self.obj("book", 0.7, uncertain=False)], [self.obj(UNKNOWN_LABEL, 0.3, source="openvocab")])
        assert [o.label for o in merged] == ["book"]

    def test_objects_in_different_places_are_all_kept_best_first(self) -> None:
        merged = self.merge(
            [self.obj("cup", 0.8, (0, 0, 50, 50), N)],
            [self.obj("pen", 0.7, (300, 300, 380, 360), H, "openvocab")],
        )
        assert [o.label for o in merged] == ["pen", "cup"], "held before near"

    def test_a_guess_sorts_behind_a_sure_name_of_the_same_kind(self) -> None:
        merged = self.merge(
            [self.obj("cup", 0.7, (0, 0, 50, 50), H)],
            [self.obj("pen", 0.7, (300, 300, 380, 360), H, "openvocab", uncertain=True)],
        )
        assert [o.label for o in merged] == ["cup", "pen"]

    def test_no_open_vocabulary_objects_leaves_yolos_list_unchanged(self) -> None:
        yolo = [self.obj("cup", 0.8, association=N), self.obj("book", 0.6, (200, 0, 260, 50), X)]
        assert [o.label for o in self.merge(yolo, [])] == ["cup", "book"]


class TestLifecycle:
    def test_the_client_is_stopped_with_the_engine(self) -> None:
        engine, _, _, ov, _ = make_ov_engine()
        engine.close()
        assert ov.closed

    def test_switching_it_off_stops_the_model_process_and_forgets_old_evidence(self) -> None:
        engine, _, _, ov, run = make_ov_engine()
        for _ in range(2):
            status = cycle(run, ov, ("pen", 0.80, REGION_FINGERTIP_BOX))
        assert status.primary is not None
        engine.apply_settings(engine._settings.updated("openvocab", enabled=False))
        assert ov.closed, "the ~1 GB model process is not kept around while it cannot be used"
        assert run.see().primary is None

    def test_new_thresholds_reach_a_running_client(self) -> None:
        engine, _, _, ov, _ = make_ov_engine()
        engine.apply_settings(engine._settings.updated("openvocab", name_confidence=0.55))
        assert ov.configs[-1].name_confidence == 0.55 and not ov.closed

    @pytest.mark.parametrize("section", ["hands", "objects"])
    def test_switching_hands_or_objects_off_stops_the_model_process(self, section: str) -> None:
        engine, _, _, ov, _ = make_ov_engine()
        engine.apply_settings(engine._settings.updated(section, enabled=False))
        assert ov.closed

    def test_switching_the_feature_back_on_starts_a_new_process(self) -> None:
        engine, _, _, ov, _ = make_ov_engine()
        engine.apply_settings(engine._settings.updated("hands", enabled=False))
        assert ov.closed and engine._ov is None
        engine.apply_settings(engine._settings.updated("hands", enabled=True))
        assert engine._ov is not None and engine._ov is not ov

    @pytest.mark.parametrize("section", ["hands", "objects"])
    def test_the_model_is_not_even_started_while_it_could_not_be_used(self, section: str) -> None:
        settings = Settings().updated(section, enabled=False)
        ov = FakeOpenVocab()
        RecognitionEngine(settings, hand_tracker=None, openvocab=ov).load()  # type: ignore[arg-type]
        assert not ov.started

    def test_reset_forgets_open_vocabulary_evidence(self) -> None:
        engine, _, _, ov, run = make_ov_engine()
        for _ in range(2):
            cycle(run, ov, ("pen", 0.80, REGION_FINGERTIP_BOX))
        engine.reset()
        run.t = 100.0
        assert run.see().primary is None

    def test_load_starts_the_model_process_only_when_enabled(self) -> None:
        engine, _, _, ov, _ = make_ov_engine()
        engine.load()
        assert ov.started

        off_engine = RecognitionEngine(Settings().updated("openvocab", enabled=False), hand_tracker=FakeHands())  # type: ignore[arg-type]
        off_engine.load()  # must not create a client (the autouse test guard would otherwise swallow it)
        assert off_engine._ov is None

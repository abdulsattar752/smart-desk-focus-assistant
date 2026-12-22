"""Listening (``src/chat/listener.py``): when speech starts and ends, on synthetic sound and a fake microphone."""

from __future__ import annotations

import threading
from contextlib import contextmanager

import numpy as np
import pytest

from src.chat.listener import BLOCK_SECONDS, SAMPLE_RATE, Endpointer, MicError, MicListener
from src.utils.config import ChatConfig

BLOCK = round(SAMPLE_RATE * BLOCK_SECONDS)
HISS, SPEECH = 0.004, 0.12  # loudness (RMS) of a quiet room and of talking


def blocks_of(level: float, seconds: float, seed: int = 0) -> list[np.ndarray]:
    """Noise of a given loudness, as 50 ms blocks."""
    rng = np.random.default_rng(seed)
    return [(rng.standard_normal(BLOCK) * level).astype(np.float32) for _ in range(round(seconds / BLOCK_SECONDS))]


def feed_all(endpointer: Endpointer, levels: list[float]) -> str | None:
    for level in levels:
        result = endpointer.feed(level)
        if result:
            return result
    return None


def levels_of(level: float, seconds: float) -> list[float]:
    return [level] * round(seconds / BLOCK_SECONDS)


class TestEndpointer:
    def make(self, **kwargs) -> Endpointer:
        return Endpointer(**{"wait_s": 6.0, "max_s": 12.0, "end_silence_s": 1.0, **kwargs})

    def test_speech_followed_by_a_pause_is_finished(self) -> None:
        e = self.make()
        assert feed_all(e, levels_of(HISS, 0.5) + levels_of(SPEECH, 2.0) + levels_of(HISS, 1.5)) == "done"
        assert e.phase == "speaking"

    def test_the_start_of_the_speech_is_found_to_the_block(self) -> None:
        e = self.make()
        feed_all(e, levels_of(HISS, 1.0) + levels_of(SPEECH, 1.0) + levels_of(HISS, 1.5))
        assert e.speech_start == round(1.0 / BLOCK_SECONDS)
        assert e.last_loud == round(2.0 / BLOCK_SECONDS) - 1

    def test_silence_for_the_whole_wait_gives_up(self) -> None:
        e = self.make(wait_s=3.0)
        assert feed_all(e, levels_of(HISS, 5.0)) == "silence"
        assert e.speech_start is None

    def test_it_does_not_give_up_before_the_wait_is_over(self) -> None:
        e = self.make(wait_s=3.0)
        assert feed_all(e, levels_of(HISS, 3.2)) is None  # 0.4 s measuring the room + 2.8 s of waiting

    def test_a_click_is_not_speech(self) -> None:
        e = self.make(wait_s=3.0)
        assert feed_all(e, levels_of(HISS, 0.6) + [SPEECH, SPEECH] + levels_of(HISS, 4.0)) == "silence"

    def test_a_short_pause_inside_a_sentence_does_not_end_it(self) -> None:
        e = self.make()
        sentence = levels_of(SPEECH, 1.0) + levels_of(HISS, 0.5) + levels_of(SPEECH, 1.0)
        assert feed_all(e, levels_of(HISS, 0.5) + sentence) is None
        assert e.phase == "speaking"

    def test_it_stops_at_the_time_limit(self) -> None:
        e = self.make(max_s=3.0)
        assert feed_all(e, levels_of(HISS, 0.5) + levels_of(SPEECH, 10.0)) == "cut"

    def test_a_longer_pause_setting_waits_longer(self) -> None:
        e = self.make(end_silence_s=2.0)
        assert feed_all(e, levels_of(HISS, 0.5) + levels_of(SPEECH, 1.0) + levels_of(HISS, 1.5)) is None

    def test_starting_to_talk_straight_away_does_not_hide_the_speech(self) -> None:
        e = self.make()
        assert feed_all(e, levels_of(SPEECH, 2.0) + levels_of(HISS, 1.5)) == "done"
        assert e.speech_start is not None and e.threshold <= Endpointer.MAX_THRESHOLD

    def test_a_noisy_room_raises_the_bar_but_not_beyond_normal_speech(self) -> None:
        e = self.make()
        feed_all(e, levels_of(0.04, 0.6))
        assert 0.04 < e.threshold <= Endpointer.MAX_THRESHOLD

    def test_a_dead_quiet_microphone_still_has_a_sane_threshold(self) -> None:
        e = self.make()
        feed_all(e, levels_of(0.0, 0.6))
        assert e.threshold == Endpointer.MIN_THRESHOLD


def source_of(blocks: list[np.ndarray], then_raise: Exception | None = None):
    @contextmanager
    def source():
        def iterate():
            yield from blocks
            if then_raise:
                raise then_raise

        yield iterate()

    return source


def listener_for(blocks: list[np.ndarray], **config) -> MicListener:
    return MicListener(ChatConfig(**config), source=source_of(blocks))


class TestMicListener:
    def utterance(self) -> list[np.ndarray]:
        return blocks_of(HISS, 0.6) + blocks_of(SPEECH, 1.5, seed=1) + blocks_of(HISS, 2.0, seed=2)

    def test_it_returns_the_speech_with_a_little_sound_around_it(self) -> None:
        recording = listener_for(self.utterance()).listen()
        assert recording is not None
        assert recording.audio.dtype == np.float32 and recording.audio.ndim == 1
        assert 1.5 + 0.3 <= recording.seconds <= 1.5 + 0.3 + 0.25 + 0.05  # pre-roll and trailing sound, not the long pause

    def test_the_recording_is_mostly_speech_not_the_pause(self) -> None:
        recording = listener_for(self.utterance()).listen()
        loud = np.sqrt(np.mean(np.square(recording.audio[round(0.4 * SAMPLE_RATE): round(1.4 * SAMPLE_RATE)])))
        assert loud > 0.05

    def test_nothing_said_returns_none(self) -> None:
        assert listener_for(blocks_of(HISS, 8.0), wait_for_speech_seconds=2.0).listen() is None

    def test_a_source_that_ends_by_itself_returns_none(self) -> None:
        assert listener_for(blocks_of(HISS, 0.3)).listen() is None

    def test_cancel_stops_it_at_once(self) -> None:
        cancel = threading.Event()
        cancel.set()
        assert listener_for(self.utterance()).listen(cancel=cancel) is None

    def test_the_phase_is_reported_as_it_changes(self) -> None:
        phases: list[str] = []
        listener_for(self.utterance()).listen(on_phase=phases.append)
        assert phases == ["waiting", "speaking"]

    def test_a_microphone_problem_reaches_the_caller_as_a_friendly_error(self) -> None:
        listener = MicListener(ChatConfig(), source=source_of(blocks_of(HISS, 0.5), then_raise=MicError("The microphone stopped delivering sound.")))
        with pytest.raises(MicError, match="stopped delivering"):
            listener.listen()

    def test_nothing_is_ever_written_to_disk(self, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        listener_for(self.utterance()).listen()
        assert list(tmp_path.iterdir()) == []

    def test_a_missing_microphone_gives_the_friendly_message(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import sys
        import types

        class Broken:
            def __init__(self, **kwargs) -> None:
                raise OSError("no device")

        fake = types.ModuleType("sounddevice")
        fake.InputStream = Broken  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sounddevice", fake)
        with pytest.raises(MicError, match="could not open the microphone"):
            MicListener(ChatConfig()).listen()


class TestHowLoudItWas:
    def test_the_loudest_sound_is_reported_so_a_muted_microphone_can_be_told_from_a_quiet_voice(self) -> None:
        listener = listener_for(blocks_of(HISS, 8.0), wait_for_speech_seconds=2.0)
        assert listener.listen() is None
        assert 0.002 < listener.last_peak < 0.02

    def test_a_dead_microphone_reports_zero(self) -> None:
        listener = listener_for([np.zeros(BLOCK, np.float32)] * 100, wait_for_speech_seconds=2.0)
        assert listener.listen() is None and listener.last_peak == 0.0

    def test_it_starts_again_at_zero_for_each_question(self) -> None:
        listener = listener_for(blocks_of(SPEECH, 1.0) + blocks_of(HISS, 3.0))
        listener.listen()
        assert listener.last_peak > 0.05

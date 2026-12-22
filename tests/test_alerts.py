"""Unit tests for alert cooldown logic and the voice manager (fake speaker, no audio)."""

from __future__ import annotations

import threading
import time

import pytest

from src.alerts.voice_alert import ALERT_MESSAGES, AlertCooldown, AlertType, VoiceAlertManager, speak_test
from src.utils.config import AlertConfig
from tests.helpers import FakeClock


# --------------------------------------------------------------------------- #
# Cooldown logic
# --------------------------------------------------------------------------- #
class TestAlertCooldown:
    def test_first_alert_is_allowed(self) -> None:
        assert AlertCooldown(20, 5).try_acquire(AlertType.PHONE, now=0.0)

    def test_same_alert_is_blocked_during_cooldown(self) -> None:
        cooldown = AlertCooldown(cooldown_seconds=20, min_gap_seconds=0)
        assert cooldown.try_acquire(AlertType.PHONE, 0.0)
        assert not cooldown.try_acquire(AlertType.PHONE, 5.0)
        assert not cooldown.try_acquire(AlertType.PHONE, 19.9)

    def test_same_alert_is_allowed_again_after_cooldown(self) -> None:
        cooldown = AlertCooldown(cooldown_seconds=20, min_gap_seconds=0)
        cooldown.try_acquire(AlertType.PHONE, 0.0)
        assert cooldown.try_acquire(AlertType.PHONE, 20.0)

    def test_every_frame_polling_fires_only_once_per_cooldown(self) -> None:
        # The frame loop calls notify() ~15 times a second while a state persists.
        cooldown = AlertCooldown(cooldown_seconds=20, min_gap_seconds=5)
        fired = [t for t in (i / 15 for i in range(15 * 45)) if cooldown.try_acquire(AlertType.LOOKING_AWAY, t)]
        assert len(fired) == 3  # at ~0 s, ~20 s and ~40 s of a 45 s distraction
        assert fired[1] - fired[0] >= 20

    def test_different_alerts_respect_the_global_minimum_gap(self) -> None:
        cooldown = AlertCooldown(cooldown_seconds=20, min_gap_seconds=5)
        assert cooldown.try_acquire(AlertType.LOOKING_AWAY, 0.0)
        assert not cooldown.try_acquire(AlertType.PHONE, 2.0)  # too soon after *any* alert
        assert cooldown.try_acquire(AlertType.PHONE, 5.0)

    def test_different_alerts_are_independent_without_min_gap(self) -> None:
        cooldown = AlertCooldown(cooldown_seconds=20, min_gap_seconds=0)
        assert cooldown.try_acquire(AlertType.LOOKING_AWAY, 0.0)
        assert cooldown.try_acquire(AlertType.PHONE, 0.1)

    def test_a_blocked_attempt_does_not_extend_the_cooldown(self) -> None:
        cooldown = AlertCooldown(cooldown_seconds=10, min_gap_seconds=0)
        cooldown.try_acquire(AlertType.PHONE, 0.0)
        cooldown.try_acquire(AlertType.PHONE, 9.0)  # blocked; must not restart the timer
        assert cooldown.try_acquire(AlertType.PHONE, 10.0)

    def test_can_fire_does_not_record(self) -> None:
        cooldown = AlertCooldown(20, 0)
        assert cooldown.can_fire(AlertType.PHONE, 0.0)
        assert cooldown.can_fire(AlertType.PHONE, 0.1)  # still allowed: nothing was recorded

    def test_reset_forgets_history(self) -> None:
        cooldown = AlertCooldown(20, 5)
        cooldown.try_acquire(AlertType.PHONE, 0.0)
        cooldown.reset()
        assert cooldown.try_acquire(AlertType.PHONE, 0.5)

    def test_durations_can_change_at_runtime(self) -> None:
        cooldown = AlertCooldown(100, 0)
        cooldown.try_acquire(AlertType.PHONE, 0.0)
        assert not cooldown.try_acquire(AlertType.PHONE, 10.0)
        cooldown.update(cooldown_seconds=5, min_gap_seconds=0)
        assert cooldown.try_acquire(AlertType.PHONE, 10.0)

    def test_is_thread_safe_exactly_one_winner(self) -> None:
        cooldown = AlertCooldown(60, 0)
        winners: list[bool] = []
        barrier = threading.Barrier(8)

        def attempt() -> None:
            barrier.wait()
            winners.append(cooldown.try_acquire(AlertType.PHONE, 0.0))

        threads = [threading.Thread(target=attempt) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert winners.count(True) == 1


def test_required_alert_messages_exist() -> None:
    texts = set(ALERT_MESSAGES.values())
    assert {
        "Please focus on your work.",
        "You are looking away.",
        "Please put your phone away.",
        "Please keep your eyes open.",
    } <= texts
    assert set(ALERT_MESSAGES) == set(AlertType)


# --------------------------------------------------------------------------- #
# Voice manager
# --------------------------------------------------------------------------- #
class FakeSpeaker:
    """Records what would have been spoken; optionally takes time like real speech."""

    def __init__(self, duration: float = 0.0) -> None:
        self.spoken: list[tuple[str, int, float]] = []
        self.closed = False
        self._duration = duration

    def speak(self, text: str, rate: int, volume: float) -> None:
        time.sleep(self._duration)
        self.spoken.append((text, rate, volume))

    def close(self) -> None:
        self.closed = True


def wait_until(predicate, timeout: float = 2.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def make_manager(speaker: FakeSpeaker | None = None, clock: FakeClock | None = None, **config: float):
    speaker = speaker or FakeSpeaker()
    clock = clock or FakeClock()
    manager = VoiceAlertManager(AlertConfig(**config), speaker_factory=lambda: speaker, clock=clock)
    assert manager.start()
    return manager, speaker, clock


class TestVoiceAlertManager:
    def test_queued_alert_is_spoken_on_the_worker_thread(self) -> None:
        manager, speaker, _ = make_manager(speech_rate=190, volume=0.5)
        try:
            assert manager.notify(AlertType.PHONE)
            assert wait_until(lambda: speaker.spoken)
            assert speaker.spoken[0] == ("Please put your phone away.", 190, 0.5)
            assert manager.last_alert is not None and manager.last_alert.alert is AlertType.PHONE
        finally:
            manager.stop()

    def test_notify_never_blocks_the_caller(self) -> None:
        manager, _, _ = make_manager(speaker=FakeSpeaker(duration=0.5))
        try:
            started = time.perf_counter()
            manager.notify(AlertType.LOOKING_AWAY)
            assert time.perf_counter() - started < 0.1  # speech takes 0.5 s; notify returns at once
        finally:
            manager.stop()

    def test_repeated_notify_is_rate_limited_by_cooldown(self) -> None:
        manager, speaker, clock = make_manager(cooldown_seconds=20, min_gap_seconds=0)
        try:
            results = []
            for _ in range(100):  # 100 "frames" at the same instant / within the cooldown
                results.append(manager.notify(AlertType.LOOKING_AWAY))
                clock.advance(0.1)
                wait_until(lambda: not manager._speaking.is_set(), 0.5)
            assert results.count(True) == 1
            assert wait_until(lambda: len(speaker.spoken) == 1)
            clock.advance(20)
            assert manager.notify(AlertType.LOOKING_AWAY)  # cooldown over
        finally:
            manager.stop()

    def test_none_and_disabled_are_ignored(self) -> None:
        manager, speaker, _ = make_manager()
        try:
            assert manager.notify(None) is False
            manager.set_enabled(False)
            assert manager.notify(AlertType.PHONE) is False
            manager.set_enabled(True)
            assert manager.notify(AlertType.PHONE) is True
            assert wait_until(lambda: speaker.spoken)
        finally:
            manager.stop()

    def test_does_not_talk_over_itself(self) -> None:
        manager, speaker, clock = make_manager(speaker=FakeSpeaker(duration=0.3), cooldown_seconds=0, min_gap_seconds=0)
        try:
            assert manager.notify(AlertType.PHONE)
            assert wait_until(manager._speaking.is_set)
            clock.advance(1)
            assert manager.notify(AlertType.EYES_CLOSED) is False  # still speaking
            assert wait_until(lambda: not manager._speaking.is_set())
            assert len(speaker.spoken) == 1
        finally:
            manager.stop()

    def test_missing_speech_engine_degrades_gracefully(self) -> None:
        def broken() -> FakeSpeaker:
            raise RuntimeError("no SAPI voices installed")

        manager = VoiceAlertManager(AlertConfig(), speaker_factory=broken)
        assert manager.start() is False
        assert manager.available is False
        assert "no SAPI voices" in (manager.last_error or "")
        assert manager.notify(AlertType.PHONE) is False  # silently ignored, app keeps running

    def test_a_failing_sentence_does_not_kill_the_worker(self) -> None:
        class Flaky(FakeSpeaker):
            def speak(self, text: str, rate: int, volume: float) -> None:
                if not self.spoken and not getattr(self, "failed", False):
                    self.failed = True
                    raise RuntimeError("audio device busy")
                super().speak(text, rate, volume)

        speaker = Flaky()
        manager, _, clock = make_manager(speaker=speaker, cooldown_seconds=0, min_gap_seconds=0)
        try:
            manager.notify(AlertType.PHONE)
            assert wait_until(lambda: not manager._speaking.is_set() and manager.last_error)
            clock.advance(1)
            assert manager.notify(AlertType.PHONE)
            assert wait_until(lambda: speaker.spoken)
        finally:
            manager.stop()

    def test_stop_closes_the_speaker_and_is_idempotent(self) -> None:
        manager, speaker, _ = make_manager()
        manager.stop()
        manager.stop()
        assert speaker.closed
        assert manager.available is False
        assert not any(t.name == "voice-alerts" and t.is_alive() for t in threading.enumerate())

    def test_reset_clears_cooldown_history(self) -> None:
        manager, _, clock = make_manager(cooldown_seconds=100, min_gap_seconds=0)
        try:
            assert manager.notify(AlertType.PHONE)
            wait_until(lambda: not manager._speaking.is_set() and manager._queue.empty())
            clock.advance(1)
            assert not manager.notify(AlertType.PHONE)
            manager.reset()
            assert manager.notify(AlertType.PHONE)
        finally:
            manager.stop()


class TestSay:
    """``say`` is the voice assistant's path onto the same speech thread (no cooldown of its own)."""

    def test_a_sentence_is_spoken_on_the_worker_thread_with_the_configured_voice(self) -> None:
        manager, speaker, _ = make_manager(speech_rate=170, volume=0.4)
        try:
            assert manager.say("You are holding a mobile phone.")
            assert wait_until(lambda: speaker.spoken)
            assert speaker.spoken[0] == ("You are holding a mobile phone.", 170, 0.4)
        finally:
            manager.stop()

    def test_say_never_blocks_the_caller(self) -> None:
        manager, _, _ = make_manager(speaker=FakeSpeaker(duration=0.5))
        try:
            started = time.perf_counter()
            assert manager.say("You are holding a book.")
            assert time.perf_counter() - started < 0.1
        finally:
            manager.stop()

    def test_say_ignores_the_focus_alert_switch_and_cooldown(self) -> None:
        manager, speaker, _ = make_manager(cooldown_seconds=1000, min_gap_seconds=0)
        try:
            manager.set_enabled(False)  # focus alerts off; the assistant has its own switch
            assert manager.say("one")
            assert wait_until(lambda: len(speaker.spoken) == 1 and not manager._speaking.is_set())
            assert manager.say("two")  # no cooldown at this level: ObjectAnnouncer owns that rule
            assert wait_until(lambda: len(speaker.spoken) == 2)
        finally:
            manager.stop()

    def test_say_refuses_while_speaking_so_the_caller_can_retry(self) -> None:
        manager, speaker, _ = make_manager(speaker=FakeSpeaker(duration=0.3))
        try:
            assert manager.say("first")
            assert wait_until(manager._speaking.is_set)
            assert manager.say("second") is False  # engine busy: nothing queued, nothing lost silently
            assert manager.notify(AlertType.PHONE) is False
            assert wait_until(lambda: not manager._speaking.is_set())
            assert [text for text, *_ in speaker.spoken] == ["first"]
        finally:
            manager.stop()

    def test_say_and_alerts_share_one_voice_without_overlapping(self) -> None:
        manager, speaker, clock = make_manager(speaker=FakeSpeaker(duration=0.1), cooldown_seconds=0, min_gap_seconds=0)
        try:
            assert manager.say("assistant sentence")
            assert wait_until(lambda: not manager._speaking.is_set() and len(speaker.spoken) == 1)
            clock.advance(1)
            assert manager.notify(AlertType.PHONE)
            assert wait_until(lambda: len(speaker.spoken) == 2)
            assert [text for text, *_ in speaker.spoken] == ["assistant sentence", "Please put your phone away."]
        finally:
            manager.stop()

    def test_say_is_ignored_when_voice_is_unavailable_or_the_text_is_empty(self) -> None:
        def broken() -> FakeSpeaker:
            raise RuntimeError("no SAPI voices installed")

        down = VoiceAlertManager(AlertConfig(), speaker_factory=broken)
        down.start()
        assert down.say("hello") is False
        manager, speaker, _ = make_manager()
        try:
            assert manager.say("") is False
            assert speaker.spoken == []
        finally:
            manager.stop()


@pytest.mark.parametrize("bad", [{"speech_rate": 10}, {"volume": 2.0}, {"cooldown_seconds": -1}])
def test_invalid_alert_config_rejected(bad: dict) -> None:
    from src.utils.config import ConfigError

    with pytest.raises(ConfigError):
        AlertConfig(**bad)


class TestVoiceTest:
    """The "Test voice" button: speak once with the configured speed and volume, then clean up."""

    def test_speak_test_uses_the_configured_rate_and_volume(self) -> None:
        speaker = FakeSpeaker()
        ok, message = speak_test(AlertConfig(speech_rate=150, volume=0.3), "Hello Abdul Sattar, this is a test.", lambda: speaker)
        assert ok, message
        assert speaker.spoken == [("Hello Abdul Sattar, this is a test.", 150, 0.3)]

    def test_speak_test_waits_until_the_sentence_is_finished(self) -> None:
        speaker = FakeSpeaker(duration=0.3)
        started = time.perf_counter()
        ok, _ = speak_test(AlertConfig(), "A slightly longer sentence.", lambda: speaker)
        assert ok and speaker.spoken, "the sentence must have been spoken, not abandoned"
        assert time.perf_counter() - started >= 0.25

    def test_speak_test_reports_a_missing_speech_engine(self) -> None:
        def broken() -> FakeSpeaker:
            raise RuntimeError("no SAPI voices installed")

        ok, message = speak_test(AlertConfig(), "hi", broken)
        assert not ok and "no SAPI voices installed" in message

    def test_speak_test_stops_its_thread(self) -> None:
        before = {t.name for t in threading.enumerate()}
        speak_test(AlertConfig(), "hi", FakeSpeaker)
        assert {t.name for t in threading.enumerate()} <= before | {"MainThread"}

    def test_wait_until_done_times_out_when_speech_never_ends(self) -> None:
        manager, _, _ = make_manager(speaker=FakeSpeaker(duration=0.6))
        try:
            assert manager.say("long")
            assert not manager.wait_until_done(timeout=0.1)
            assert manager.wait_until_done(timeout=3.0)
        finally:
            manager.stop()

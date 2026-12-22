"""Listening: the microphone, and deciding when you started and stopped speaking.

Privacy, in plain words: the microphone is opened only while you press *Ask by voice*, the sound is kept
in memory only (a few seconds of numbers), is never written to disk or sent anywhere, and is thrown away as soon
as it has been turned into text.  It is half-duplex: nothing is recorded while the assistant is speaking.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass

import numpy as np

from src.utils.config import ChatConfig

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000  # what the speech model expects
BLOCK_SECONDS = 0.05
_PRE_ROLL_SECONDS = 0.3  # kept from before the first loud block, so the start of a word is not cut off
_TRAILING_SECONDS = 0.2  # kept after the last loud block

# What the dashboard shows while listening.
WAITING = "waiting"
SPEAKING = "speaking"


class MicError(Exception):
    """The microphone could not be used.  The message is written for the user."""


@dataclass(frozen=True)
class Recording:
    """What was heard: mono 16 kHz samples in -1..1, kept in memory only."""

    audio: np.ndarray
    seconds: float


class Endpointer:
    """Decides, block by block, when speech starts and ends.  Pure arithmetic: no audio device, easy to test.

    The loudness of the room is learned from the first ``calibration_s`` seconds (a low percentile, so that
    starting to talk straight away does not raise the bar), and speech is "louder than that by a margin".

    Args:
        wait_s: Give up if nothing is said within this long (after the room has been measured).
        max_s: Stop this long after speech started.
        end_silence_s: A pause this long ends the speech.
        block_s: Length of one block fed to :meth:`feed`.
    """

    CALIBRATION_S = 0.4
    START_BLOCKS = 3  # this many loud blocks in a row start the speech (a click or a cough is shorter)
    MIN_THRESHOLD = 0.008  # RMS, in the -1..1 sample scale: a quiet room's hiss (about 0.002 on the test laptop) stays below it
    MAX_THRESHOLD = 0.06  # a noisy room must not make normal speech undetectable
    NOISE_MARGIN = 3.0
    END_FRACTION = 0.6  # a block quieter than this share of the threshold counts as a pause

    def __init__(self, wait_s: float, max_s: float, end_silence_s: float, block_s: float = BLOCK_SECONDS) -> None:
        self._wait_blocks = round(wait_s / block_s)
        self._max_blocks = round(max_s / block_s)
        self._end_blocks = max(1, round(end_silence_s / block_s))
        self._calibration_blocks = max(1, round(self.CALIBRATION_S / block_s))
        self._levels: list[float] = []
        self.threshold = self.MIN_THRESHOLD
        self.index = -1  # index of the block just fed
        self.speech_start: int | None = None  # index of the first loud block of the speech
        self.last_loud: int | None = None
        self._loud_run = 0
        self._quiet_run = 0

    @property
    def phase(self) -> str:
        return SPEAKING if self.speech_start is not None else WAITING

    def feed(self, rms: float) -> str | None:
        """Take the loudness of the next block.  Returns ``"done"`` (finished speaking), ``"cut"`` (stopped at the
        time limit) or ``"silence"`` (nothing was said), otherwise ``None``."""
        self.index += 1
        if len(self._levels) < self._calibration_blocks:
            self._levels.append(rms)
            if len(self._levels) == self._calibration_blocks:
                floor = float(np.percentile(self._levels, 20))
                self.threshold = min(max(self.MIN_THRESHOLD, floor * self.NOISE_MARGIN), self.MAX_THRESHOLD)
            return None
        loud = rms > self.threshold
        if self.speech_start is None:
            self._loud_run = self._loud_run + 1 if loud else 0
            if self._loud_run >= self.START_BLOCKS:
                self.speech_start = self.index - self.START_BLOCKS + 1
                self.last_loud = self.index
                self._quiet_run = 0
            elif self.index - self._calibration_blocks + 1 >= self._wait_blocks:
                return "silence"
            return None
        if loud:
            self.last_loud, self._quiet_run = self.index, 0
        elif rms < self.threshold * self.END_FRACTION:
            self._quiet_run += 1
        if self._quiet_run >= self._end_blocks:
            return "done"
        if self.index - self.speech_start + 1 >= self._max_blocks:
            return "cut"
        return None


# --------------------------------------------------------------------------- #
# The microphone
# --------------------------------------------------------------------------- #
BlockSource = Callable[[], AbstractContextManager[Iterator[np.ndarray]]]


def sounddevice_source(config: ChatConfig) -> BlockSource:
    """A source of 50 ms blocks from the real microphone (the default one unless ``mic_index`` is set)."""

    class _Stream(AbstractContextManager):
        def __enter__(self) -> Iterator[np.ndarray]:
            try:
                import sounddevice as sd
            except (ImportError, OSError) as exc:
                raise MicError("The microphone library (sounddevice) is not available. Install it with: pip install sounddevice") from exc
            self._blocks: queue.Queue[np.ndarray] = queue.Queue()
            device = None if config.mic_index < 0 else config.mic_index
            try:
                self._stream = sd.InputStream(
                    samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=device,
                    blocksize=round(SAMPLE_RATE * BLOCK_SECONDS), callback=self._on_audio,
                )
                self._stream.start()
            except Exception as exc:  # PortAudioError and friends: a missing, busy or blocked microphone
                raise MicError(
                    "I could not open the microphone. Check that one is connected, that no other program is using it, "
                    "and that Windows lets desktop apps use it (Settings, Privacy, Microphone)."
                ) from exc
            return self._iterate()

        def _on_audio(self, indata: np.ndarray, frames: int, time_info, status) -> None:  # noqa: ANN001
            self._blocks.put(indata[:, 0].copy())

        def _iterate(self) -> Iterator[np.ndarray]:
            while True:
                try:
                    yield self._blocks.get(timeout=1.0)
                except queue.Empty:
                    raise MicError("The microphone stopped delivering sound.") from None

        def __exit__(self, *exc_info: object) -> None:
            stream = getattr(self, "_stream", None)
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:  # closing must never raise into the caller
                    logger.debug("Closing the microphone failed", exc_info=True)

    return _Stream


class MicListener:
    """Records one spoken question.

    Args:
        config: How long to wait, how long to listen, what pause ends a sentence, which microphone.
        source: Builds the block source (tests inject a fake; the default is the real microphone).
    """

    def __init__(self, config: ChatConfig, source: BlockSource | None = None) -> None:
        self._config = config
        self._custom_source = source is not None
        self._source = source or sounddevice_source(config)
        self.last_peak = 0.0  # the loudest block of the last listen() (RMS, 0..1): lets the caller say how loud the room was

    def update_config(self, config: ChatConfig) -> None:
        if not self._custom_source and config.mic_index != self._config.mic_index:
            self._source = sounddevice_source(config)  # another microphone was chosen
        self._config = config

    def listen(
        self,
        cancel: threading.Event | None = None,
        on_phase: Callable[[str], None] | None = None,
    ) -> Recording | None:
        """Listen for one question.

        Args:
            cancel: Set it to stop listening early.
            on_phase: Called with ``"waiting"`` and then ``"speaking"`` as the state changes.

        Returns:
            The speech (a little sound before and after included), or ``None`` when nothing was said.

        Raises:
            MicError: if the microphone cannot be used.
        """
        config = self._config
        endpointer = Endpointer(config.wait_for_speech_seconds, config.max_speech_seconds, config.end_of_speech_seconds)
        blocks: list[np.ndarray] = []
        self.last_peak = 0.0
        phase = WAITING
        if on_phase:
            on_phase(phase)
        with self._source() as stream:
            for block in stream:
                if cancel is not None and cancel.is_set():
                    return None
                blocks.append(block)
                rms = float(np.sqrt(np.mean(np.square(block, dtype=np.float64)))) if len(block) else 0.0
                self.last_peak = max(self.last_peak, rms)
                result = endpointer.feed(rms)
                if on_phase and endpointer.phase != phase:
                    phase = endpointer.phase
                    on_phase(phase)
                if result == "silence":
                    return None
                if result in ("done", "cut"):
                    break
            else:  # the source ended by itself
                return None
        start = max(0, (endpointer.speech_start or 0) - round(_PRE_ROLL_SECONDS / BLOCK_SECONDS))
        end = min(len(blocks), (endpointer.last_loud or len(blocks) - 1) + 1 + round(_TRAILING_SECONDS / BLOCK_SECONDS))
        audio = np.concatenate(blocks[start:end]).astype(np.float32, copy=False)
        return Recording(audio=audio, seconds=len(audio) / SAMPLE_RATE)


def measure_mic_level(config: ChatConfig, seconds: float = 1.0) -> float:
    """The average loudness of the room for ``seconds`` (a number only; nothing is kept).  For diagnostics."""
    levels: list[float] = []
    deadline = time.monotonic() + seconds
    with sounddevice_source(config)() as stream:
        for block in stream:
            levels.append(float(np.sqrt(np.mean(np.square(block, dtype=np.float64)))))
            if time.monotonic() >= deadline:
                break
    return float(np.mean(levels)) if levels else 0.0

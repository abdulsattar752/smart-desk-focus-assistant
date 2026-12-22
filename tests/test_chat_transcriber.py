"""Speech to text (``src/chat/transcriber.py``): clean-up, loading and error paths, with a fake model (no download)."""

from __future__ import annotations

import numpy as np
import pytest

from src.chat.transcriber import TranscriberError, WhisperTranscriber, clean_transcript, prepare_audio
from src.utils.config import ChatConfig


class FakeTorch:
    class _Ctx:
        def __enter__(self) -> None: ...
        def __exit__(self, *a: object) -> None: ...

    def inference_mode(self) -> "FakeTorch._Ctx":
        return self._Ctx()


class FakeProcessor:
    def __init__(self, text: str = " What am I holding? ") -> None:
        self.text, self.fed = text, None

    def __call__(self, samples, sampling_rate, return_tensors):  # noqa: ANN001
        self.fed = (samples, sampling_rate)

        class Out:
            input_features = "features"

        return Out()

    def batch_decode(self, ids, skip_special_tokens):  # noqa: ANN001
        return [self.text]


class FakeModel:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, features, max_new_tokens):  # noqa: ANN001
        self.calls += 1
        return "ids"


def loader_returning(processor: FakeProcessor, model: FakeModel, log: list[bool] | None = None):
    def load(config: ChatConfig, local_only: bool):  # noqa: ANN202
        if log is not None:
            log.append(local_only)
        return FakeTorch(), processor, model

    return load


AUDIO = (np.sin(np.linspace(0, 400, 16000)) * 0.1).astype(np.float32)  # one second


class TestAudioPreparation:
    def test_a_quiet_microphone_is_brought_up_to_a_normal_level(self) -> None:
        out = prepare_audio(AUDIO * 0.1)  # peak 0.01
        assert 0.1 < float(np.max(np.abs(out))) <= 0.7

    def test_the_boost_is_limited_so_hiss_is_not_turned_into_a_roar(self) -> None:
        hiss = np.full(16000, 0.0005, dtype=np.float32)
        assert float(np.max(np.abs(prepare_audio(hiss)))) == pytest.approx(0.006, abs=1e-4)

    def test_loud_audio_is_left_as_it_is_and_clipped_to_range(self) -> None:
        loud = np.array([0.9, -0.95, 0.5], dtype=np.float32)
        assert np.array_equal(prepare_audio(loud), loud)
        assert float(np.max(np.abs(prepare_audio(np.array([2.0, -3.0], dtype=np.float32))))) == 1.0

    def test_silence_and_stereo_shapes_do_not_raise(self) -> None:
        assert prepare_audio(np.zeros(100, np.float32)).shape == (100,)
        assert prepare_audio(np.zeros((50, 2), np.float32)).shape == (100,)
        assert prepare_audio(np.zeros(0, np.float32)).shape == (0,)

    def test_the_input_is_never_modified(self) -> None:
        quiet = AUDIO * 0.05
        before = quiet.copy()
        prepare_audio(quiet)
        assert np.array_equal(quiet, before)


class TestCleanTranscript:
    @pytest.mark.parametrize("raw, clean", [
        (" What am I holding? ", "What am I holding?"),
        ("[BLANK_AUDIO]", ""), ("(silence)", ""), ("[ Music ] hello (laughs) there", "hello there"), ("*cough* yes", "yes"),
        ("...", ""), ("  ", ""), ("How   many\ntimes", "How many times"),
    ])
    def test_clean_transcript(self, raw: str, clean: str) -> None:
        assert clean_transcript(raw) == clean


class TestTranscribe:
    def make(self, text: str = " What am I holding? ", **config) -> tuple[WhisperTranscriber, FakeProcessor, FakeModel, list[bool]]:
        processor, model, log = FakeProcessor(text), FakeModel(), []
        return WhisperTranscriber(ChatConfig(**config), loader=loader_returning(processor, model, log)), processor, model, log

    def test_it_returns_the_words(self) -> None:
        transcriber, processor, model, _ = self.make()
        assert transcriber.transcribe(AUDIO) == "What am I holding?"
        assert processor.fed[1] == 16000 and model.calls == 1

    def test_the_model_is_loaded_once_on_first_use(self) -> None:
        transcriber, _, _, log = self.make()
        assert not transcriber.loaded
        transcriber.transcribe(AUDIO); transcriber.transcribe(AUDIO)
        assert transcriber.loaded and log == [True]

    def test_a_sound_that_is_too_short_is_not_sent_to_the_model(self) -> None:
        transcriber, _, model, log = self.make()
        assert transcriber.transcribe(AUDIO[:2000]) == "" and model.calls == 0 and log == []

    def test_sound_tags_only_means_nothing_was_said(self) -> None:
        assert self.make("[BLANK_AUDIO]")[0].transcribe(AUDIO) == ""

    def test_a_failure_inside_the_model_is_a_friendly_error(self) -> None:
        transcriber, _, model, _ = self.make()
        model.generate = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[method-assign]
        with pytest.raises(TranscriberError, match="Speech recognition failed"):
            transcriber.transcribe(AUDIO)

    def test_a_different_model_is_loaded_after_the_setting_changes(self) -> None:
        transcriber, _, _, log = self.make()
        transcriber.transcribe(AUDIO)
        transcriber.update_config(ChatConfig(whisper_model="openai/whisper-tiny.en"))
        assert not transcriber.loaded
        transcriber.transcribe(AUDIO)
        assert log == [True, True]


class TestLoading:
    def test_a_model_that_is_not_there_is_downloaded_once_when_allowed(self) -> None:
        states, calls = [], []

        def loader(config: ChatConfig, local_only: bool):  # noqa: ANN202
            calls.append(local_only)
            if local_only:
                raise OSError("not cached")
            return FakeTorch(), FakeProcessor(), FakeModel()

        transcriber = WhisperTranscriber(ChatConfig(), on_state=lambda s, d: states.append(s), loader=loader)
        assert transcriber.transcribe(AUDIO) == "What am I holding?"
        assert calls == [True, False] and states == ["loading", "downloading", "loading"]

    def test_with_downloads_off_it_says_how_to_get_the_model(self) -> None:
        def loader(config: ChatConfig, local_only: bool):  # noqa: ANN202
            raise OSError("not cached")

        with pytest.raises(TranscriberError, match="CHAT_WHISPER_AUTO_DOWNLOAD=true"):
            WhisperTranscriber(ChatConfig(whisper_auto_download=False), loader=loader).transcribe(AUDIO)

    def test_a_failed_download_is_a_friendly_error_not_a_crash(self) -> None:
        def loader(config: ChatConfig, local_only: bool):  # noqa: ANN202
            raise OSError("not cached") if local_only else ConnectionError("offline")

        with pytest.raises(TranscriberError, match="could not be downloaded"):
            WhisperTranscriber(ChatConfig(), loader=loader).transcribe(AUDIO)

    def test_a_corrupt_model_is_a_friendly_error(self) -> None:
        def loader(config: ChatConfig, local_only: bool):  # noqa: ANN202
            raise ValueError("bad weights")

        with pytest.raises(TranscriberError, match="could not be loaded"):
            WhisperTranscriber(ChatConfig(), loader=loader).transcribe(AUDIO)

    def test_a_failed_load_can_be_retried(self) -> None:
        attempts = []

        def loader(config: ChatConfig, local_only: bool):  # noqa: ANN202
            attempts.append(local_only)
            if len(attempts) == 1:
                raise ValueError("first try fails")
            return FakeTorch(), FakeProcessor(), FakeModel()

        transcriber = WhisperTranscriber(ChatConfig(), loader=loader)
        with pytest.raises(TranscriberError):
            transcriber.transcribe(AUDIO)
        assert transcriber.transcribe(AUDIO) == "What am I holding?"

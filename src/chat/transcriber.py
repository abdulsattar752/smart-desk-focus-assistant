"""Speech to text with a Whisper model that runs on this computer (no internet needed after the first download).

The weights are ``.safetensors`` files (no code runs when they load) and nothing here uses ``trust_remote_code``.
The model is stored under ``models/huggingface`` in the project folder (git-ignored), like the object model.
The sound is turned into text in memory and is not kept.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np

from src.chat.listener import SAMPLE_RATE
from src.utils.config import ChatConfig, resolve_path

logger = logging.getLogger(__name__)

_MAX_NEW_TOKENS = 80
_TARGET_PEAK = 0.7
_MAX_GAIN = 12.0
_MIN_SECONDS = 0.3


class TranscriberError(Exception):
    """The speech model could not be loaded or used.  The message is written for the user."""


def prepare_audio(audio: np.ndarray) -> np.ndarray:
    """Mono float32, peak-normalised: a quiet microphone is brought up to a level the model reads well."""
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if 1e-4 < peak < _TARGET_PEAK:
        samples = samples * min(_TARGET_PEAK / peak, _MAX_GAIN)
    return np.clip(samples, -1.0, 1.0)


def clean_transcript(text: str) -> str:
    """The words only: sound tags such as ``[BLANK_AUDIO]`` or ``(music)`` and stray spacing removed."""
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if re.search(r"[A-Za-z0-9]", text) else ""


def load_whisper(config: ChatConfig, local_only: bool):  # noqa: ANN201
    """Load the Whisper model and its processor; ``(torch, processor, model)``.

    Raises:
        OSError: if ``local_only`` and the model is not on this computer (the caller may then download it).
        TranscriberError: if the packages are missing.
    """
    try:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()  # the library's deprecation notes are noise for the user
    except ImportError as exc:
        raise TranscriberError("The speech model needs the 'transformers' and 'torch' packages (pip install -r requirements.txt).") from exc
    model_id = config.whisper_model
    kwargs = {} if Path(model_id).is_dir() else {"cache_dir": str(resolve_path(config.whisper_dir))}
    processor = WhisperProcessor.from_pretrained(model_id, local_files_only=local_only, **kwargs)
    model = WhisperForConditionalGeneration.from_pretrained(model_id, local_files_only=local_only, use_safetensors=True, **kwargs)
    torch.set_num_threads(2)
    return torch, processor, model.eval()


class WhisperTranscriber:
    """Loads the model on first use (about 13 s, plus a one-time 280 MB download) and turns audio into text.

    Args:
        config: Which model, where it lives, whether it may be downloaded.
        on_state: Called with ``("downloading" | "loading", detail)`` while preparing.
        loader: Loads the model (tests inject a fake; the default is :func:`load_whisper`).
    """

    def __init__(
        self,
        config: ChatConfig,
        on_state: Callable[[str, str], None] | None = None,
        loader: Callable[[ChatConfig, bool], tuple] = load_whisper,
    ) -> None:
        self._config = config
        self._on_state = on_state or (lambda state, detail: None)
        self._loader = loader
        self._lock = threading.Lock()
        self._model = None
        self._processor = None
        self._torch = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def set_state_listener(self, on_state: Callable[[str, str], None]) -> None:
        """Be told about the one-time download and the loading (``("downloading" | "loading", detail)``)."""
        self._on_state = on_state

    def update_config(self, config: ChatConfig) -> None:
        if config.whisper_model != self._config.whisper_model or config.whisper_dir != self._config.whisper_dir:
            self._model = self._processor = None  # a different model: load it on the next question
        self._config = config

    # ------------------------------------------------------------------ #
    def load(self) -> None:
        """Make the model ready (a no-op when it already is).

        Raises:
            TranscriberError: if it is not on this computer and may not be downloaded, or cannot be loaded.
        """
        with self._lock:
            if self._model is not None:
                return
            config = self._config
            self._on_state("loading", "Looking for the speech model on this computer")
            try:
                loaded = self._loader(config, True)
            except OSError:
                if not config.whisper_auto_download or Path(config.whisper_model).is_dir():
                    raise TranscriberError(
                        "The speech model is not on this computer. Set CHAT_WHISPER_AUTO_DOWNLOAD=true to download it once "
                        "(about 280 MB) or point CHAT_WHISPER_MODEL at a local folder."
                    ) from None
                self._on_state("downloading", "Downloading the speech model (about 280 MB, one time only)")
                try:
                    loaded = self._loader(config, False)
                except TranscriberError:
                    raise
                except Exception as exc:
                    raise TranscriberError(
                        f"The speech model could not be downloaded ({exc.__class__.__name__}). Check the internet connection and try again."
                    ) from exc
                self._on_state("loading", "Preparing the speech model")
            except TranscriberError:
                raise
            except Exception as exc:
                raise TranscriberError(f"The speech model could not be loaded ({exc.__class__.__name__}).") from exc
            self._torch, self._processor, self._model = loaded

    def transcribe(self, audio: np.ndarray) -> str:
        """The words in ``audio`` (16 kHz mono), or ``""`` when there are none.

        Raises:
            TranscriberError: if the model cannot be loaded or fails.
        """
        samples = prepare_audio(audio)
        if samples.size < _MIN_SECONDS * SAMPLE_RATE:
            return ""
        self.load()
        assert self._processor is not None and self._model is not None and self._torch is not None
        try:
            features = self._processor(samples, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
            with self._torch.inference_mode():
                ids = self._model.generate(features, max_new_tokens=_MAX_NEW_TOKENS)
            text = self._processor.batch_decode(ids, skip_special_tokens=True)[0]
        except Exception as exc:
            logger.exception("Speech recognition failed")
            raise TranscriberError(f"Speech recognition failed ({exc.__class__.__name__}).") from exc
        return clean_transcript(text)

    def close(self) -> None:
        self._model = self._processor = None

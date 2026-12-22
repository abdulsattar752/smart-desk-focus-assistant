"""The OWL-ViT model wrapper.  Imported **only inside the model process** (it needs torch and transformers).

OWL-ViT (Google, Apache-2.0) is a text-prompted object detector: it scores every region of a picture
against every name it is given.  The weights are ``.safetensors`` files (no code is executed when they
load) and nothing here uses ``trust_remote_code``.

The model is stored under ``models/huggingface`` inside the project folder (git-ignored), so a copy of the
project is self-contained and the first download happens once.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

logger = logging.getLogger("openvocab")

PROMPT_TEMPLATE = "a photo of a {}"


class ModelNotAvailable(Exception):
    """The model is not on this computer and may not be downloaded."""


class OwlVitBackend:
    """Loads OWL-ViT and returns ``(logits, boxes)`` for a picture.

    Args:
        model_id: Hugging Face repository id, or a local folder.
        labels: The names to look for (the order fixes the columns of the logits).
        threads: CPU threads for PyTorch.
        auto_download: Fetch the model when it is not cached yet.
        cache_dir: Where downloaded files live.
        on_state: Called with ``("downloading" | "loading", detail)`` while preparing.
    """

    def __init__(
        self,
        model_id: str,
        labels: Sequence[str],
        *,
        threads: int = 2,
        auto_download: bool = True,
        cache_dir: Path | None = None,
        on_state: Callable[[str, str], None] | None = None,
    ) -> None:
        import torch
        from transformers import OwlViTForObjectDetection, OwlViTProcessor

        torch.set_num_threads(max(1, threads))
        self._torch = torch
        notify = on_state or (lambda state, detail: None)
        local_folder = Path(model_id).is_dir()
        kwargs = {"cache_dir": str(cache_dir)} if cache_dir is not None and not local_folder else {}

        notify("loading", "Looking for the model on this computer")
        try:
            processor, model = self._load(OwlViTProcessor, OwlViTForObjectDetection, model_id, local_only=True, **kwargs)
        except OSError:
            if not auto_download or local_folder:
                raise ModelNotAvailable(
                    "The open-vocabulary model is not on this computer. Set OPENVOCAB_AUTO_DOWNLOAD=true to "
                    "download it once (about 600 MB) or point OPENVOCAB_MODEL at a local folder."
                ) from None
            notify("downloading", "Downloading the open-vocabulary model (about 600 MB, one time only)")
            processor, model = self._load(OwlViTProcessor, OwlViTForObjectDetection, model_id, local_only=False, **kwargs)
            notify("loading", "Preparing the model")

        self._processor, self._model = processor, model.eval()
        prompts = [PROMPT_TEMPLATE.format(name) for name in labels]
        tokens = self._processor.tokenizer(prompts, padding="max_length", max_length=16, truncation=True, return_tensors="pt")
        self._input_ids, self._attention_mask = tokens["input_ids"], tokens["attention_mask"]

    @staticmethod
    def _load(processor_cls, model_cls, model_id: str, *, local_only: bool, **kwargs):  # noqa: ANN001, ANN205
        processor = processor_cls.from_pretrained(model_id, local_files_only=local_only, **kwargs)
        model = model_cls.from_pretrained(model_id, local_files_only=local_only, use_safetensors=True, **kwargs)
        return processor, model

    def detect(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(logits (boxes, names), boxes (boxes, 4) as cx, cy, w, h fractions)`` for one picture."""
        rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
        pixel_values = self._processor(images=rgb, return_tensors="pt")["pixel_values"]
        with self._torch.inference_mode():
            outputs = self._model(
                input_ids=self._input_ids,
                attention_mask=self._attention_mask,
                pixel_values=pixel_values,
            )
        logits = outputs.logits[0].float().cpu().numpy().astype(np.float32)
        boxes = outputs.pred_boxes[0].float().cpu().numpy().astype(np.float32)
        return logits, boxes

    def close(self) -> None:
        self._model = None

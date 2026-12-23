"""One interface for all inference variants: NumPy arrays in, logits out.

ONNX Runtime can be used without importing PyTorch, which matters for a fair memory
measurement. Thread counts are always explicit.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .config import BertConfig

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")  # official builds report usage by default


class TorchClassifier:
    """The PyTorch model in evaluation and inference mode."""

    def __init__(self, model, *, threads: int):
        import torch

        torch.set_num_threads(threads)
        self._torch, self._model = torch, model.eval()
        self.config = model.config

    def __call__(self, input_ids, token_type_ids, attention_mask) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            return self._model(*(torch.from_numpy(a) for a in (input_ids, token_type_ids, attention_mask))).numpy()


class OnnxClassifier:
    """An exported model in ONNX Runtime on the CPU."""

    def __init__(self, path: str | Path, *, threads: int, precision: str | None = None):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 3
        self._session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        saved = self._session.get_modelmeta().custom_metadata_map
        self.config, self.labels = BertConfig(**json.loads(saved["bert_config"])), json.loads(saved["labels"])
        if precision is not None and saved.get("precision") != precision:
            raise ValueError(f"{Path(path).name} is {saved.get('precision')!r}, not {precision!r}")

    def __call__(self, input_ids, token_type_ids, attention_mask) -> np.ndarray:
        _check(self.config, input_ids, token_type_ids, attention_mask)
        inputs = {"input_ids": input_ids, "token_type_ids": token_type_ids, "attention_mask": attention_mask}
        return self._session.run(None, inputs)[0]


def _check(config: BertConfig, ids, segments, mask) -> None:
    """The checks of ``model.check_inputs``, which an exported graph does not contain."""
    if ids.ndim != 2 or 0 in ids.shape:
        raise ValueError(f"input_ids needs the shape (batch, length) with at least one token, got {ids.shape}")
    if ids.shape[1] > config.max_position_embeddings:
        raise ValueError(f"{ids.shape[1]} tokens are more than the {config.max_position_embeddings} positions of this model")
    for name, array in (("token_type_ids", segments), ("attention_mask", mask)):
        if array.shape != ids.shape:
            raise ValueError(f"{name} has shape {array.shape}, but input_ids has {ids.shape}")
    if ids.min() < 0 or ids.max() >= config.vocab_size:
        raise ValueError(f"input_ids contains ids outside the vocabulary of {config.vocab_size}")
    if segments.min() < 0 or segments.max() >= config.type_vocab_size:
        raise ValueError(f"token_type_ids must be from 0 to {config.type_vocab_size - 1}")
    if not ((mask == 0) | (mask == 1)).all():
        raise ValueError("attention_mask may contain only 0 and 1")
    visible = mask.any(axis=1)
    if not visible.all():
        raise ValueError(f"attention_mask row {int(np.argmin(visible))} has no visible token")

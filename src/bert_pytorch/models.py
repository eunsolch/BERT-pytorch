"""The inference variants of the AG News classifier, all made from the same weights.

    python -m bert_pytorch.models        # download, export and quantize; about 1.2 GB in total

Files are kept in ``BERT_ARTIFACTS``, by default ``~/.cache/bert-pytorch``, outside the repository.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ONNX_FILES = {"onnx-fp32": "fp32.onnx", "onnx-int8": "int8.onnx", "onnx-int8-linear": "int8_linear.onnx"}
BACKENDS = ["pytorch", *ONNX_FILES]


def artifact(backend: str) -> Path:
    return Path(os.environ.get("BERT_ARTIFACTS", Path.home() / ".cache/bert-pytorch")) / ONNX_FILES[backend]


def load_classifier(backend: str, *, threads: int):
    """A callable from arrays to logits. ONNX variants are loaded without importing PyTorch."""
    from .runtime import OnnxClassifier, TorchClassifier

    if backend == "pytorch":
        from . import hub
        from .interop import load_checkpoint
        from .model import BertForSequenceClassification

        return TorchClassifier(load_checkpoint(BertForSequenceClassification, hub.fetch(hub.AG_NEWS_BERT)), threads=threads)
    path = artifact(backend)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} does not exist yet; run: python -m bert_pytorch.models")
    return OnnxClassifier(path, threads=threads, expect_int8=backend == "onnx-int8")


def build() -> dict:
    from . import hub
    from .data.ag_news import LABELS
    from .export import export_onnx
    from .interop import load_checkpoint
    from .model import BertForSequenceClassification
    from .quantize import inspect_model, quantize

    fp32 = artifact("onnx-fp32")
    fp32.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(load_checkpoint(BertForSequenceClassification, hub.fetch(hub.AG_NEWS_BERT)), fp32, LABELS)
    quantize(fp32, artifact("onnx-int8"))
    quantize(fp32, artifact("onnx-int8-linear"), embeddings=False)
    report = {name: {"bytes": artifact(name).stat().st_size, **inspect_model(artifact(name))} for name in ONNX_FILES}
    weights = hub.fetch(hub.AG_NEWS_BERT) / "model.safetensors"
    return {"pytorch": {"bytes": weights.stat().st_size, "file": "model.safetensors"}, **report}


def main() -> None:
    report = build()
    for name, facts in report.items():
        print(f"{name:<18}{facts['bytes'] / 1e6:8.1f} MB  {facts.get('weight_bytes', '')}")
    print(json.dumps(report["onnx-int8"]["operators"]))


if __name__ == "__main__":
    main()

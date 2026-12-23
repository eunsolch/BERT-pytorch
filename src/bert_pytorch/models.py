"""The inference variants of the AG News classifier, all made from the same weights.

    python -m bert_pytorch.models        # download, export and quantize; about 1.2 GB in total
    python -m bert_pytorch.models --inspect artifacts/my-mac/onnx/operators.json    # describe existing files

Files are kept in ``BERT_ARTIFACTS``, by default ``~/.cache/bert-pytorch``, outside the repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ONNX_FILES = {"onnx-fp32": "fp32.onnx", "onnx-int8": "int8.onnx", "onnx-int8-linear": "int8_linear.onnx"}
PRECISIONS = {"onnx-fp32": "fp32", "onnx-int8": "int8", "onnx-int8-linear": "int8, linear layers only"}
BACKENDS = ["pytorch", *ONNX_FILES]


def artifact(backend: str) -> Path:
    return Path(os.environ.get("BERT_ARTIFACTS", Path.home() / ".cache/bert-pytorch")) / ONNX_FILES[backend]


def file_hash(backend: str) -> str:
    """SHA-256 of the file behind a variant."""
    with artifact(backend).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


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
    return OnnxClassifier(path, threads=threads, precision=PRECISIONS[backend])


def build() -> None:
    from . import hub
    from .data.ag_news import LABELS
    from .export import export_onnx
    from .interop import load_checkpoint
    from .model import BertForSequenceClassification
    from .quantize import quantize

    fp32 = artifact("onnx-fp32")
    fp32.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(load_checkpoint(BertForSequenceClassification, hub.fetch(hub.AG_NEWS_BERT)), fp32, LABELS)
    quantize(fp32, artifact("onnx-int8"))
    quantize(fp32, artifact("onnx-int8-linear"), embeddings=False)


def describe() -> dict:
    """Operators and weight types of every ONNX file, and which operators ran for one text."""
    import numpy as np

    from .quantize import inspect_model, profile_operators

    ids = np.random.default_rng(0).integers(1000, 30000, (1, 128))
    batch = ids, np.zeros_like(ids), np.ones_like(ids)
    report = {}
    for name in ONNX_FILES:
        path = artifact(name)
        report[name] = {"bytes": path.stat().st_size, "sha256": file_hash(name), **inspect_model(path), "executed": profile_operators(path, batch, threads=4)}
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inspect", type=Path, help="write a description of the existing files instead of building them")
    args = parser.parse_args(argv)
    if args.inspect is None:
        build()
        for name in ONNX_FILES:
            print(f"{name:<18}{artifact(name).stat().st_size / 1e6:8.1f} MB")
        return
    args.inspect.parent.mkdir(parents=True, exist_ok=True)
    args.inspect.write_text(json.dumps(describe(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

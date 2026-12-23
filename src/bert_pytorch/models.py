"""The inference variants of the AG News classifier, all made from the same weights.

    python -m bert_pytorch.models        # download, export and quantize; about 1.3 GB in total
    python -m bert_pytorch.models --missing    # build only files that do not exist yet
    python -m bert_pytorch.models --inspect artifacts/my-mac/onnx/operators.json    # describe existing files
    python -m bert_pytorch.models --inspect artifacts/my-mac/mixed/onnx/operators.json --mixed    # see docs/mixed_precision.md

Files are kept in ``BERT_ARTIFACTS``, by default ``~/.cache/bert-pytorch``, outside the repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ONNX_FILES = {
    "onnx-fp32": "fp32.onnx", "onnx-int8": "int8.onnx", "onnx-int8-linear": "int8_linear.onnx", "onnx-int8-mixed": "int8_mixed.onnx",
}
# The two layers that docs/mixed_precision.md is about, called encoder layers 10 and 11 there.
FLOAT_LAYERS = ["bert.layers.9.ffn.linear2", "bert.layers.10.ffn.linear2"]
PRECISIONS = {
    "onnx-fp32": "fp32", "onnx-int8": "int8", "onnx-int8-linear": "int8, linear layers only",
    "onnx-int8-mixed": f"int8, float32: {', '.join(FLOAT_LAYERS)}",
}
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


def build(*, missing_only: bool = False) -> None:
    from . import hub
    from .data.ag_news import LABELS
    from .export import export_onnx
    from .interop import load_checkpoint
    from .model import BertForSequenceClassification
    from .quantize import quantize

    fp32 = artifact("onnx-fp32")
    fp32.parent.mkdir(parents=True, exist_ok=True)
    if not (missing_only and fp32.exists()):
        export_onnx(load_checkpoint(BertForSequenceClassification, hub.fetch(hub.AG_NEWS_BERT)), fp32, LABELS)
    for name, options in (("onnx-int8", {}), ("onnx-int8-linear", {"embeddings": False}), ("onnx-int8-mixed", {"keep_float": FLOAT_LAYERS})):
        if not (missing_only and artifact(name).exists()):
            quantize(fp32, artifact(name), **options)


def _example():
    """Random token ids. Only the operators matter here, not the answer."""
    import numpy as np

    ids = np.random.default_rng(0).integers(1000, 30000, (1, 128))
    return ids, np.zeros_like(ids), np.ones_like(ids)


def describe(names=("onnx-fp32", "onnx-int8", "onnx-int8-linear")) -> dict:
    """Operators and weight types of ONNX files, and which operators ran for one text."""
    from .quantize import inspect_model, profile_operators

    report = {}
    for name in names:
        path = artifact(name)
        report[name] = {"bytes": path.stat().st_size, "sha256": file_hash(name), **inspect_model(path), "executed": profile_operators(path, _example(), threads=4)}
    return report


def describe_mixed() -> dict:
    """The mixed file, with proof of where it differs from the INT8 and the FP32 file."""
    from .quantize import compare_weights, linear_layers

    name = "onnx-int8-mixed"
    layers = linear_layers(artifact(name), _example())
    kept = {layer["weight"] for layer in layers.values() if layer["weight_type"] == "float32"}
    int8, fp32 = (compare_weights(artifact(name), artifact(other)) for other in ("onnx-int8", "onnx-fp32"))
    return {name: {
        **describe([name])[name], "linear_layers": layers,
        "against_int8": {"sha256": file_hash("onnx-int8"), **int8},
        "against_fp32": {
            "sha256": file_hash("onnx-fp32"), "different": fp32["different"],
            "float_weights_are_identical": bool(kept) and not kept & {*fp32["different"], *fp32["only_in_first"]},
        },
    }}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inspect", type=Path, help="write a description of the existing files instead of building them")
    parser.add_argument("--mixed", action="store_true", help="describe the mixed-precision file, layer by layer")
    parser.add_argument("--missing", action="store_true", help="keep existing files and build only the others")
    args = parser.parse_args(argv)
    if args.mixed and args.inspect is None:
        parser.error("--mixed only describes existing files and needs --inspect; --missing builds the files that do not exist")
    if args.inspect is None:
        build(missing_only=args.missing)
        for name in ONNX_FILES:
            print(f"{name:<18}{artifact(name).stat().st_size / 1e6:8.1f} MB")
        return
    args.inspect.parent.mkdir(parents=True, exist_ok=True)
    args.inspect.write_text(json.dumps(describe_mixed() if args.mixed else describe(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

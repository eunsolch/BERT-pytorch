"""Accuracy on the AG News test set.

    python -m bert_pytorch.evaluate --backend pytorch
    python -m bert_pytorch.evaluate --backend onnx-int8 --out artifacts/my-mac/ag_news

Every text is run alone and without padding. For INT8 that is part of the definition: the range
of an activation is taken from the whole batch, so neighbours can change a prediction.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from .metrics import classification_metrics

MAX_LENGTH = 128  # what the checkpoint was fine-tuned with


def evaluate_texts(classify, encode, texts, labels, names, *, max_length: int, progress=None) -> dict:
    predictions, margins, lengths, truncated = [], [], [], 0
    for i, text in enumerate(texts):
        ids, segments = encode(text, max_length=max_length)
        if len(ids) == max_length:  # full: was something cut off?
            truncated += len(encode(text, max_length=max_length + 1)[0]) > max_length
        ids, segments = np.array([ids], np.int64), np.array([segments], np.int64)
        logits = classify(ids, segments, np.ones_like(ids))[0]
        order = np.argsort(logits)
        predictions.append(int(order[-1]))
        margins.append(round(float(logits[order[-1]] - logits[order[-2]]), 5))
        lengths.append(ids.shape[1])
        if progress and (i + 1) % 1000 == 0:
            progress(f"{i + 1} of {len(texts)}")
    return {
        "metrics": classification_metrics(labels, predictions, names),
        "tokens": {
            "median": float(np.median(lengths)), "p95": float(np.percentile(lengths, 95)), "max": max(lengths),
            "truncated": int(truncated),
        },
        "predictions": predictions,
        "margins": margins,  # distance between the two highest scores
    }


def compare_predictions(labels, before, after) -> dict:
    """How predictions changed, with a 95% interval for the change in accuracy on paired samples."""
    labels, before, after = map(np.asarray, (labels, before, after))
    lost = int(((before == labels) & (after != labels)).sum())
    won = int(((before != labels) & (after == labels)).sum())
    n, change = len(labels), won - lost
    spread = 1.96 * math.sqrt(won + lost - change**2 / n) / n
    return {
        "changed": int((before != after).sum()),
        "right_to_wrong": lost,
        "wrong_to_right": won,
        "wrong_to_other_wrong": int(((before != after) & (before != labels) & (after != labels)).sum()),
        "accuracy_change_points": 100 * change / n,
        # Without any change the formula would claim certainty, so there is no interval.
        "interval_95_points": [100 * (change / n - spread), 100 * (change / n + spread)] if won + lost else None,
    }


def main(argv=None) -> None:
    from . import hub
    from .data.ag_news import LABELS, load_test
    from .models import BACKENDS, file_hash, load_classifier
    from .text import TextEncoder

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, help="only the first texts, for a quick check; not a result")
    parser.add_argument("--out", type=Path, help="folder for metrics and predictions")
    args = parser.parse_args(argv)
    texts, labels = load_test()
    texts, labels = texts[: args.limit], labels[: args.limit]
    encode = TextEncoder(hub.fetch(hub.AG_NEWS_BERT) / "tokenizer.json")
    classify = load_classifier(args.backend, threads=args.threads)
    weights, start = hub.AG_NEWS_BERT.files["model.safetensors"], time.perf_counter()
    result = evaluate_texts(classify, encode, texts, labels, LABELS, max_length=MAX_LENGTH, progress=lambda s: print(s, flush=True))
    result = {
        "backend": args.backend,
        "dataset": {"repo": hub.AG_NEWS.repo, "revision": hub.AG_NEWS.revision, "part": "test", "texts": len(texts)},
        "checkpoint": {"repo": hub.AG_NEWS_BERT.repo, "revision": hub.AG_NEWS_BERT.revision},
        "model_file_sha256": weights if args.backend == "pytorch" else file_hash(args.backend),
        "versions": {name: metadata.version(name) for name in ("torch", "onnxruntime", "tokenizers", "numpy")},
        "max_length": MAX_LENGTH, "batch_size": 1, "threads": args.threads, "seconds": round(time.perf_counter() - start, 1),
        **result,
    }
    m = result["metrics"]
    print(f"{args.backend}: {m['correct']} of {m['total']} correct, accuracy {m['accuracy']:.4f}, macro F1 {m['macro_f1']:.4f}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        columns = [f"{p},{margin:.5f}" for p, margin in zip(result.pop("predictions"), result.pop("margins"))]
        (args.out / f"{args.backend}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        lines = ["row,prediction,margin", *(f"{i},{c}" for i, c in enumerate(columns))]
        (args.out / f"{args.backend}_predictions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

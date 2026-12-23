"""Classification metrics from counts. Class averages are macro: every class weighs the same."""
from __future__ import annotations

import numpy as np


def classification_metrics(labels, predictions, names: list[str]) -> dict:
    labels, predictions = np.asarray(labels, dtype=np.int64), np.asarray(predictions, dtype=np.int64)
    n = len(names)
    if labels.shape != predictions.shape or labels.ndim != 1 or not len(labels):
        raise ValueError(f"need equally many labels and predictions, got {labels.shape} and {predictions.shape}")
    if min(labels.min(), predictions.min()) < 0 or max(labels.max(), predictions.max()) >= n:
        raise ValueError(f"labels and predictions must be from 0 to {n - 1}")
    confusion = np.zeros((n, n), dtype=np.int64)  # rows: true class, columns: predicted class
    np.add.at(confusion, (labels, predictions), 1)
    hits, predicted, actual = np.diag(confusion), confusion.sum(0), confusion.sum(1)

    def ratio(a, b):  # 0 where a class was never predicted or never occurs
        return np.divide(a, b, out=np.zeros(n), where=b != 0)

    precision, recall = ratio(hits, predicted), ratio(hits, actual)
    f1 = ratio(2 * precision * recall, precision + recall)
    return {
        "correct": int(hits.sum()),
        "total": int(len(labels)),
        "accuracy": float(hits.sum() / len(labels)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(actual[i])}
            for i, name in enumerate(names)
        },
        "confusion": confusion.tolist(),
    }

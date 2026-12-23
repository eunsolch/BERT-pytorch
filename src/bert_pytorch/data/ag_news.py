"""AG News: short news texts in four classes. Only the test part is used here.

The dataset's licence is listed as "unknown" and its source allows non-commercial use, so this
project never stores or prints its texts. Row numbers, predictions and metrics are published.
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import hub

LABELS = ["World", "Sports", "Business", "Sci/Tech"]


def read(path: str | Path, *, per_class: int) -> tuple[list[str], list[int]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    features = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
    if features["label"]["names"] != LABELS:
        raise ValueError(f"unexpected label order {features['label']['names']}, expected {LABELS}")
    texts, labels = table["text"].to_pylist(), table["label"].to_pylist()
    counts = [labels.count(i) for i in range(len(LABELS))]
    if counts != [per_class] * len(LABELS):
        raise ValueError(f"expected {per_class} texts per class, found {counts}")
    return texts, labels


def load_test() -> tuple[list[str], list[int]]:
    """All 7,600 test texts with their labels, downloaded once at a pinned revision."""
    return read(hub.fetch(hub.AG_NEWS) / "data/test-00000-of-00001.parquet", per_class=1900)

"""Three small side experiments.

    python -m benchmarks.extras tokenization --out artifacts/my-mac/m2
    python -m benchmarks.extras padding --out artifacts/my-mac/m2      # how to form batches from real texts
    python -m benchmarks.extras reference --out artifacts/my-mac/m2    # is our PyTorch model a fair baseline?
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .conditions import Conditions, cpu_times, environment, problems, read_conditions
from .run import ROOT, THREADS, VARIANTS, child_environment, git_commit, rest

BATCH, FIXED = 8, 128


def encoded_texts(step: int = 1):
    from bert_pytorch import hub
    from bert_pytorch.data.ag_news import load_test
    from bert_pytorch.evaluate import MAX_LENGTH
    from bert_pytorch.text import TextEncoder

    encode = TextEncoder(hub.fetch(hub.AG_NEWS_BERT) / "tokenizer.json")
    rows = range(0, 7600, step)
    texts = load_test()[0]
    return list(rows), [encode(texts[i], max_length=MAX_LENGTH) for i in rows]


def tokenization() -> dict:
    """Time per text, one at a time, over the whole test set: three passes and their median."""
    from bert_pytorch import hub
    from bert_pytorch.data.ag_news import load_test
    from bert_pytorch.text import TextEncoder

    texts = load_test()[0]
    encode = TextEncoder(hub.fetch(hub.AG_NEWS_BERT) / "tokenizer.json")
    passes, spent = [], cpu_times()
    for _ in range(3):
        start = time.perf_counter()
        for text in texts:
            encode(text, max_length=128)
        passes.append(1e6 * (time.perf_counter() - start) / len(texts))
    return {
        "microseconds_per_text": passes, "median": statistics.median(passes), "texts": len(texts),
        "conditions": [read_conditions(spent)._asdict()],
    }


def batches(rows: list, strategy: str) -> list[list[int]]:
    """Which rows go together. Sorting by length puts texts of similar length into one batch."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0])) if strategy == "sorted by length" else range(len(rows))
    order = list(order)
    return [order[i : i + BATCH] for i in range(0, len(order), BATCH)]


STRATEGIES = ("fixed 128", "longest in batch", "sorted by length")


def padding_of(variant: str) -> dict:
    """Runs in a process of its own. The strategies take turns, three times each."""
    from bert_pytorch.models import load_classifier
    from bert_pytorch.text import collate

    numbers, rows = encoded_texts(step=15)
    numbers, rows = numbers[:504], rows[:504]
    classify = load_classifier(variant, threads=THREADS)
    seconds, predictions = {s: [] for s in STRATEGIES}, {}
    padded, conditions = {s: 0 for s in STRATEGIES}, []
    classify(*collate(rows[:BATCH]))
    for turn in range(3):
        for strategy in STRATEGIES[turn:] + STRATEGIES[:turn]:
            groups = [collate([rows[i] for i in g], FIXED if strategy == "fixed 128" else None) for g in batches(rows, strategy)]
            padded[strategy] = 1 - sum(int(m.sum()) for _, _, m in groups) / sum(m.size for _, _, m in groups)
            start, spent = time.perf_counter(), cpu_times()
            outputs = [classify(*g).argmax(-1) for g in groups]
            seconds[strategy].append(time.perf_counter() - start)
            conditions.append(read_conditions(spent)._asdict())
            time.sleep(min(seconds[strategy][-1], 20))  # as in the main benchmark
            found = np.empty(len(rows), int)
            for group, output in zip(batches(rows, strategy), outputs):
                found[group] = output
            predictions[strategy] = found.tolist()
    alone = [int(classify(*collate([r])).argmax()) for r in rows]
    return {
        "variant": variant, "texts": len(rows), "batch": BATCH, "rows": "every 15th test text",
        "strategies": {
            s: {
                "seconds": seconds[s], "texts_per_second": len(rows) / statistics.median(seconds[s]), "padding_share": padded[s],
                "predictions_changed_against_single_texts": sum(a != b for a, b in zip(predictions[s], alone)),
            } for s in STRATEGIES
        },
        "conditions": conditions,
    }


def reference() -> dict:
    """Our PyTorch model next to Hugging Face's, same weights, taking turns in one process."""
    import torch
    import transformers

    from bert_pytorch import hub
    from bert_pytorch.models import load_classifier
    from bert_pytorch.runtime import TorchClassifier

    folder = hub.fetch(hub.AG_NEWS_BERT)
    models = {"this project": load_classifier("pytorch", threads=THREADS)}
    for attention in ("eager", "sdpa"):
        theirs = transformers.BertForSequenceClassification.from_pretrained(folder, attn_implementation=attention, use_kernels=False)

        class Adapter(torch.nn.Module):
            config = theirs.config

            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, ids, segments, mask):
                return self.model(ids, token_type_ids=segments, attention_mask=mask).logits

        models[f"transformers {transformers.__version__}, {attention}"] = TorchClassifier(Adapter(theirs), threads=THREADS)
    result, conditions = [], []
    for batch, length in ((1, 64), (8, 128)):
        ids = np.random.default_rng(0).integers(1000, 30000, (batch, length))
        given = ids, np.zeros_like(ids), np.ones_like(ids)
        for run in models.values():
            for _ in range(5):
                run(*given)
        samples, spent = {name: [] for name in models}, cpu_times()
        for turn in range(30):
            names = list(models)
            for name in names[turn % 3 :] + names[: turn % 3]:
                start = time.perf_counter()
                models[name](*given)
                samples[name].append(1e3 * (time.perf_counter() - start))
        conditions.append(read_conditions(spent)._asdict())
        result.append({"batch": batch, "length": length, "median_ms": {n: statistics.median(s) for n, s in samples.items()}, "samples_ms": samples})
    return {"cells": result, "conditions": conditions}


def in_child(*arguments: str) -> dict:
    """Thread limits work only if they are set before the libraries load. Disturbed results are refused."""
    rest(20)
    done = subprocess.run(
        [sys.executable, "-m", "benchmarks.extras", *arguments, "--child"], cwd=ROOT, capture_output=True, text=True,
        env={**child_environment(THREADS), "USE_HUB_KERNELS": "0"},
    )
    if done.returncode:
        raise RuntimeError(done.stderr[-2000:])
    result = json.loads(done.stdout.splitlines()[-1])
    found = sorted({p for c in result["conditions"] for p in problems(Conditions(**c))})
    if found:
        raise SystemExit(f"stopped: {', '.join(found)}; fix this and start again")
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=["tokenization", "padding", "reference"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child:
        run = {"tokenization": tokenization, "reference": reference, "padding": lambda: padding_of(args.variant)}
        print(json.dumps(run[args.experiment]()))
        return
    if args.experiment == "padding":
        result = []
        for variant in VARIANTS:
            result.append(in_child("padding", "--variant", variant))
            print(variant, {s: round(v["texts_per_second"], 1) for s, v in result[-1]["strategies"].items()}, flush=True)
    else:
        result = in_child(args.experiment)
        print(result.get("median", ""), [c["median_ms"] for c in result.get("cells", [])])
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        record = {"commit": git_commit(), "environment": environment(), "result": result}
        (args.out / f"{args.experiment}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

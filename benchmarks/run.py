"""Latency of the three variants, following docs/benchmark.md.

    python -m benchmarks.run --out artifacts/my-mac/m2      # continues if it was interrupted; other code needs a new folder
    python -m benchmarks.run --plan mixed --out artifacts/my-mac/mixed/m2      # the follow-up in docs/mixed_precision.md

Needs the files made by ``python -m bert_pytorch.models``.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .conditions import Conditions, environment, read_conditions

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("pytorch", "onnx-fp32", "onnx-int8")
CELLS = [(batch, length) for batch in (1, 4, 8) for length in (32, 64, 128, 256)]
ROUNDS, WARMUP, SAMPLES, THREADS, REST_SECONDS = 6, 5, 10, 4, 20


def order_of(number: int) -> tuple[str, ...]:
    # Not simply the first six permutations in order: neighbouring rounds then start alike.
    orders = list(itertools.permutations(VARIANTS))
    return orders[(0, 3, 4, 1, 2, 5)[number]]


def cells_of(number: int, cells: list[tuple[int, int]] = CELLS) -> list[tuple[int, int]]:
    return random.Random(number).sample(cells, len(cells))


class Plan(NamedTuple):
    """What is measured, and in which order in each round."""

    variants: tuple[str, ...]
    cells: list[tuple[int, int]]
    orders: list[tuple[str, ...]]


FOUR = (*VARIANTS, "onnx-int8-mixed")
# Each variant takes every position twice and directly follows every other variant twice within the rounds.
BALANCED = [(3, 1, 0, 2), (1, 2, 3, 0), (2, 0, 1, 3), (0, 3, 2, 1), (2, 0, 3, 1), (3, 2, 1, 0), (1, 3, 0, 2), (0, 1, 2, 3)]
PLANS = {
    "original": Plan(VARIANTS, CELLS, [order_of(number) for number in range(ROUNDS)]),
    "mixed": Plan(FOUR, [(b, n) for b in (1, 8) for n in (64, 128, 256)], [tuple(FOUR[i] for i in order) for order in BALANCED]),
}


def fill(encoded: list[list[int]], *, batch: int, length: int, cls: int, sep: int) -> np.ndarray:
    """Rows of exactly ``length`` real tokens: texts joined together between one [CLS] and one [SEP]."""
    tokens = [t for ids in encoded for t in ids if t not in (cls, sep)]
    needed = batch * (length - 2)
    tokens = (tokens * (needed // len(tokens) + 1 + batch))[: needed + batch]
    rows = [[cls, *tokens[i * (length - 2) + i : i * (length - 2) + i + length - 2], sep] for i in range(batch)]
    return np.array(rows, dtype=np.int64)


def name_of(batch: int, length: int) -> str:
    return f"{batch}x{length}"


def write_inputs(path: Path) -> None:
    from bert_pytorch import hub
    from bert_pytorch.data.ag_news import load_test
    from bert_pytorch.text import TextEncoder

    encode = TextEncoder(hub.fetch(hub.AG_NEWS_BERT) / "tokenizer.json")
    encoded = [encode(text, max_length=512)[0] for text in load_test()[0][:200]]
    cls, sep = encoded[0][0], encoded[0][-1]
    np.savez(path, **{name_of(b, n): fill(encoded, batch=b, length=n, cls=cls, sep=sep) for b, n in CELLS})


def child_environment(threads: int) -> dict:
    """Thread limits have to be set before the libraries are loaded."""
    limits = {name: str(threads) for name in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
    return {**os.environ, **limits, "ORT_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": str(ROOT)}


def start_worker(mode: str, variant: str, inputs: Path, cells: list[str], *options: str, threads: int = THREADS) -> dict:
    command = [
        sys.executable, "-m", "benchmarks.worker", mode, "--variant", variant, "--inputs", str(inputs),
        "--threads", str(threads), "--warmup", str(WARMUP), "--samples", str(SAMPLES), *options, "--cells", *cells,
    ]
    done = subprocess.run(command, cwd=ROOT, env=child_environment(threads), capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{variant} failed:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.splitlines()[-1])


def rest(seconds: int, *, any_conditions: bool = False) -> Conditions:
    """Wait at least ``seconds`` and until the Mac is cool. Returns the state in which work starts."""
    time.sleep(seconds)
    for _ in range(120):
        state = read_conditions()
        if any_conditions or state.thermal is None:
            return state
        if not state.mains or state.low_power:
            raise SystemExit("stopped: the Mac has to be on mains power with low-power mode off; start again to continue")
        if state.thermal == 0:
            return state
        time.sleep(5)
    raise SystemExit("stopped: the Mac did not cool down within ten minutes; start again to continue")


def close_block(rows: list[dict], *, expected: int) -> list[dict]:
    """A block counts only if every cell was accepted; otherwise it is measured again as a whole."""
    if sum(r["accepted"] for r in rows) == expected:
        return rows
    return [{**r, "accepted": False, "problems": r["problems"] or ["block not finished"]} for r in rows]


def file_hashes(variants: tuple[str, ...] = VARIANTS) -> dict[str, str]:
    """SHA-256 of the model files, so that results can be tied to them."""
    from bert_pytorch import hub
    from bert_pytorch.models import file_hash

    return {v: hub.AG_NEWS_BERT.files["model.safetensors"] if v == "pytorch" else file_hash(v) for v in variants}


def git_commit() -> str:
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()

    changed = git("status", "--porcelain", "--", "src", "benchmarks")
    return git("rev-parse", "HEAD") + (" with local changes" if changed else "")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", choices=PLANS, default="original")
    parser.add_argument("--rounds", type=int, help="fewer rounds than planned; for trials, never for results")
    parser.add_argument("--any-conditions", action="store_true", help="accept every block; for trials, never for results")
    args = parser.parse_args(argv)
    plan = PLANS[args.plan]
    rounds = args.rounds or len(plan.orders)
    if not 1 <= rounds <= len(plan.orders):
        parser.error(f"this plan has {len(plan.orders)} rounds")
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.out / "latency.jsonl"
    settings = {
        "commit": git_commit(), "plan": args.plan, "threads": THREADS, "warmup": WARMUP, "samples_per_round": SAMPLES, "rounds": rounds,
        "rest_seconds": REST_SECONDS, "conditions_checked": not args.any_conditions,
    }
    record = {"environment": environment(), "settings": settings, "model_files_sha256": file_hashes(plan.variants)}
    described = args.out / "environment.json"
    if raw.exists():
        before = json.loads(described.read_text(encoding="utf-8"))
        if before != record:
            raise SystemExit("the results in this folder come from other code, settings or software; use a new folder")
    described.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()] if raw.exists() else []
    finished = {(r["round"], r["variant"]) for r in rows if r["accepted"]}
    with tempfile.TemporaryDirectory() as folder:
        inputs = Path(folder) / "inputs.npz"
        write_inputs(inputs)
        for number in range(rounds):
            for position, variant in enumerate(plan.orders[number]):
                if (number, variant) in finished:
                    continue
                before = rest(REST_SECONDS, any_conditions=args.any_conditions)
                load = round(os.getloadavg()[0], 2)
                options = ["--any-conditions"] if args.any_conditions else []
                cells = [name_of(*c) for c in cells_of(number, plan.cells)]
                block = close_block(start_worker("latency", variant, inputs, cells, *options)["rows"], expected=len(cells))
                shared = {"variant": variant, "round": number, "position": position, "block": str(time.time_ns())}
                started = {"conditions_before": before._asdict(), "load_before": load}
                with raw.open("a", encoding="utf-8") as f:
                    f.writelines(json.dumps({**shared, **row, **started}) + "\n" for row in block)
                repeated = sum(not r["accepted"] for r in block)
                print(f"round {number + 1} {variant}: {len(block)} cells, {repeated} rejected", flush=True)
                if not block[-1]["accepted"]:
                    raise SystemExit(f"stopped: {', '.join(block[-1]['problems'])}; fix this and start again to continue")


if __name__ == "__main__":
    main()

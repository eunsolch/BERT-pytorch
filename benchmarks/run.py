"""Latency of the three variants, following docs/benchmark.md.

    python -m benchmarks.run --out docs/results/m2      # continues if it was interrupted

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

import numpy as np

from .conditions import Conditions, environment, problems, read_conditions

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("pytorch", "onnx-fp32", "onnx-int8")
CELLS = [(batch, length) for batch in (1, 4, 8) for length in (32, 64, 128, 256)]
ROUNDS, WARMUP, SAMPLES, THREADS, REST_SECONDS, ATTEMPTS = 6, 5, 10, 4, 20, 4


def order_of(number: int) -> tuple[str, ...]:
    # Not simply the first six permutations in order: neighbouring rounds then start alike.
    orders = list(itertools.permutations(VARIANTS))
    return orders[(0, 3, 4, 1, 2, 5)[number]]


def cells_of(number: int) -> list[tuple[int, int]]:
    return random.Random(number).sample(CELLS, len(CELLS))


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


def start_worker(mode: str, variant: str, inputs: Path, cells: list[str], *, threads: int = THREADS) -> dict:
    command = [
        sys.executable, "-m", "benchmarks.worker", mode, "--variant", variant, "--inputs", str(inputs),
        "--threads", str(threads), "--warmup", str(WARMUP), "--samples", str(SAMPLES), "--cells", *cells,
    ]
    done = subprocess.run(command, cwd=ROOT, env=child_environment(threads), capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{variant} failed:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.splitlines()[-1])


def rest(seconds: int) -> None:
    """Wait at least ``seconds`` and until the Mac reports a normal thermal state."""
    time.sleep(seconds)
    for _ in range(60):
        if read_conditions().thermal in (0, None):
            return
        time.sleep(5)


def git_commit() -> str:
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()

    changed = git("status", "--porcelain", "--", "src", "benchmarks")
    return git("rev-parse", "HEAD") + (" with local changes" if changed else "")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--any-conditions", action="store_true", help="accept every block; for trials, never for results")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.out / "latency.jsonl"
    settings = {
        "commit": git_commit(), "threads": THREADS, "warmup": WARMUP, "samples_per_round": SAMPLES, "rounds": args.rounds,
        "rest_seconds": REST_SECONDS, "conditions_checked": not args.any_conditions,
    }
    record = {"environment": environment(), "settings": settings}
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
        for number in range(args.rounds):
            for position, variant in enumerate(order_of(number)):
                if (number, variant) in finished:
                    continue
                for attempt in range(1, ATTEMPTS + 1):
                    rest(REST_SECONDS)
                    before, load = read_conditions(), round(os.getloadavg()[0], 2)
                    block = start_worker("latency", variant, inputs, [name_of(*c) for c in cells_of(number)])
                    after = Conditions(**block["conditions"])
                    found = problems(after) or problems(after._replace(mains=before.mains, low_power=before.low_power, thermal=before.thermal))
                    accepted = args.any_conditions or not found
                    with raw.open("a", encoding="utf-8") as f:
                        for row in block["rows"]:
                            f.write(json.dumps({
                                "variant": variant, "round": number, "position": position, "attempt": attempt,
                                "accepted": accepted, "problems": found, "conditions": after._asdict(), "load_before": load, **row,
                            }) + "\n")
                    print(f"round {number + 1} {variant}: {'accepted' if accepted else 'rejected, ' + ', '.join(found)}", flush=True)
                    if accepted:
                        break
                else:
                    raise SystemExit(f"{variant} was rejected {ATTEMPTS} times; fix the conditions and start again")


if __name__ == "__main__":
    main()

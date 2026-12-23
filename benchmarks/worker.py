"""One block of measurements in a process of its own. Started by ``benchmarks.run`` and ``benchmarks.memory``.

It prints one JSON line. The ONNX Runtime variants never import PyTorch.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time

import numpy as np

from bert_pytorch.models import load_classifier

from .conditions import cpu_times, footprint_mb, problems, read_conditions

LONGEST_PAUSE = 20.0  # seconds
ATTEMPTS = 4


def batch_from(ids: np.ndarray):
    return ids, np.zeros_like(ids), np.ones_like(ids)


def latency(classify, inputs, cells, warmup: int, samples: int, *, any_conditions: bool = False) -> list[dict]:
    """Times every cell. A disturbed cell is repeated, and the block ends if that does not help."""
    rows = []
    gc.disable()
    for name in cells:
        batch = batch_from(inputs[name])
        for attempt in range(1, ATTEMPTS + 1):
            begin = time.perf_counter_ns()
            for _ in range(warmup):
                classify(*batch)
            times, spent = [], cpu_times()
            for _ in range(samples):
                start = time.perf_counter_ns()
                classify(*batch)
                times.append((time.perf_counter_ns() - start) / 1e6)
            # Judge before the pause: afterwards the machine has recovered.
            conditions, seconds = read_conditions(spent), (time.perf_counter_ns() - begin) / 1e9
            found = problems(conditions)
            rows.append({
                "batch": batch[0].shape[0], "length": batch[0].shape[1], "attempt": attempt, "accepted": any_conditions or not found,
                "problems": found, "conditions": conditions._asdict(), "samples_ms": times,
            })
            gc.collect()
            # Rest as long as the cell took, so that the slowest variant is not also the hottest one.
            time.sleep(LONGEST_PAUSE if found else min(seconds, LONGEST_PAUSE))
            if rows[-1]["accepted"]:
                break
        else:
            break
    gc.enable()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["latency", "memory"])
    parser.add_argument("--variant", required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--cells", nargs="+", required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--any-conditions", action="store_true")
    args = parser.parse_args()
    inputs = dict(np.load(args.inputs))
    if args.mode == "memory":
        start = footprint_mb()["now"]
        classify = load_classifier(args.variant, threads=args.threads)
        loaded = footprint_mb()
        for _ in range(args.warmup):
            classify(*batch_from(inputs[args.cells[0]]))
        ran = footprint_mb()
        result = {
            "before_loading_mb": start, "after_loading_mb": loaded["now"], "loading_peak_mb": loaded["peak"],
            "after_inference_mb": ran["now"], "peak_mb": ran["peak"], "torch_imported": "torch" in sys.modules,
        }
    else:
        classify = load_classifier(args.variant, threads=args.threads)
        result = {"rows": latency(
            classify, inputs, args.cells, args.warmup, args.samples, any_conditions=args.any_conditions
        )}
    print(json.dumps(result))


if __name__ == "__main__":
    main()

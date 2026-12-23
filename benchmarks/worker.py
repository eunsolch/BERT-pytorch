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

from .conditions import footprint_mb, read_conditions

LONGEST_PAUSE = 20.0  # seconds


def batch_from(ids: np.ndarray):
    return ids, np.zeros_like(ids), np.ones_like(ids)


def latency(classify, inputs, cells, warmup: int, samples: int) -> list[dict]:
    rows = []
    gc.disable()
    for name in cells:
        batch, begin = batch_from(inputs[name]), time.perf_counter_ns()
        for _ in range(warmup):
            classify(*batch)
        times = []
        for _ in range(samples):
            start = time.perf_counter_ns()
            classify(*batch)
            times.append((time.perf_counter_ns() - start) / 1e6)
        rows.append({"batch": batch[0].shape[0], "length": batch[0].shape[1], "samples_ms": times})
        gc.collect()
        # Rest as long as the cell took, so that the slowest variant is not also the hottest one.
        time.sleep(min((time.perf_counter_ns() - begin) / 1e9, LONGEST_PAUSE))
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
        result = {"rows": latency(classify, inputs, args.cells, args.warmup, args.samples)}
    print(json.dumps({**result, "conditions": read_conditions()._asdict()}))


if __name__ == "__main__":
    main()

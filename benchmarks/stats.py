"""Statistics of the raw samples. Rejected blocks are never used."""
from __future__ import annotations

import statistics

import numpy as np


def summarize(samples_ms: list[float], *, batch: int, length: int) -> dict:
    p25, median, p75, p95 = np.percentile(samples_ms, [25, 50, 75, 95])
    return {
        "median_ms": float(median), "p25_ms": float(p25), "p75_ms": float(p75), "p95_ms": float(p95),
        "min_ms": float(min(samples_ms)), "n": len(samples_ms),
        "sequences_per_second": 1000 * batch / float(median), "tokens_per_second": 1000 * batch * length / float(median),
    }


def cells(rows: list[dict]) -> dict:
    """{(variant, batch, length): statistics over all rounds}"""
    samples = {}
    for r in rows:
        if r["accepted"]:
            samples.setdefault((r["variant"], r["batch"], r["length"]), []).extend(r["samples_ms"])
    return {key: summarize(values, batch=key[1], length=key[2]) for key, values in samples.items()}


def compare(rows: list[dict], slow: str, fast: str) -> dict:
    """{(batch, length): how many times faster ``fast`` is than ``slow``}, judged round by round."""
    medians = {}
    for r in rows:
        if r["accepted"]:
            medians.setdefault((r["batch"], r["length"]), {})[r["variant"], r["round"]] = statistics.median(r["samples_ms"])
    result = {}
    for cell, found in medians.items():
        rounds = {v: {r for name, r in found if name == v} for v in (slow, fast)}
        if rounds[slow] != rounds[fast]:
            raise ValueError(f"{slow} and {fast} were not measured in the same rounds for batch and length {cell}")
        ratios = [found[slow, r] / found[fast, r] for r in sorted(rounds[slow])]
        verdict = "faster" if min(ratios) > 1 else "slower" if max(ratios) < 1 else "no clear difference"
        result[cell] = {"ratio": statistics.median(ratios), "lowest": min(ratios), "highest": max(ratios), "verdict": verdict}
    return result

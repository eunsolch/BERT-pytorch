"""How the follow-up experiment in docs/mixed_precision.md is judged.

Written and pushed before the mixed-precision file existed, and not changed afterwards.
"""
from __future__ import annotations

import math

from bert_pytorch.evaluate import compare_predictions

from . import stats
from .run import PLANS

MIXED = "onnx-int8-mixed"
MARGIN = 0.25  # percentage points below FP32 that still count as recovered
SLOWDOWN = 1.15  # largest accepted time in multiples of INT8
SAME_SPEED = (0.95, 1.05)
# Each of the 12 encoder layers multiplies with six matrices; two of the 72 return to float32.
FLOAT_SHARE = 2 * 768 * 3072 / (12 * (4 * 768**2 + 2 * 768 * 3072))


def sign_test(won: int, lost: int) -> float:
    """Exact two-sided p-value: could a fair coin split the changed answers this unevenly?"""
    n = won + lost
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(won, lost) + 1)) / 2**n)


def compare_answers(labels, fp32, int8, mixed) -> dict:
    """What happens to the answers that INT8 lost and gained, and both paired comparisons."""
    right = [(f == y, i == y, m == y) for y, f, i, m in zip(labels, fp32, int8, mixed, strict=True)]
    lost, gained = [m for f, i, m in right if f and not i], [m for f, i, m in right if i and not f]
    against_fp32 = compare_predictions(labels, fp32, mixed)
    return {
        "lost_by_int8": len(lost), "of_these_right_again": sum(lost),
        "gained_by_int8": len(gained), "of_these_still_right": sum(gained),
        "new_errors": sum(f and i and not m for f, i, m in right), "newly_right": sum(m and not f and not i for f, i, m in right),
        "net_errors_of_int8": len(lost) - len(gained), "net_errors_recovered": sum(m for *_, m in right) - sum(i for _, i, _ in right),
        "against_int8": compare_predictions(labels, int8, mixed),
        "against_fp32": {**against_fp32, "sign_test_p": sign_test(against_fp32["wrong_to_right"], against_fp32["right_to_wrong"])},
    }


def judge_accuracy(answers: dict) -> dict:
    def lowest(change):  # without any change there is no interval, and the difference is exactly 0
        return (change["interval_95_points"] or [0.0])[0]

    improved = lowest(answers["against_int8"]) > 0
    close = lowest(answers["against_fp32"]) > -MARGIN
    change = answers["against_fp32"]
    return {
        "verdict": "recovered" if improved and close else "partly recovered" if improved else "not recovered",
        "worse_than_fp32": change["accuracy_change_points"] < 0 and change["sign_test_p"] < 0.05,
    }


def judge_speed(rows: list[dict]) -> dict:
    """Every setting on its own, from the ratios of the medians in each round."""
    onnx, int8, pytorch = (stats.compare(rows, *pair) for pair in (("onnx-fp32", MIXED), (MIXED, "onnx-int8"), ("pytorch", MIXED)))
    settings = {}
    for cell in PLANS["mixed"].cells:
        same = SAME_SPEED[0] <= pytorch[cell]["ratio"] <= SAME_SPEED[1]
        settings[f"{cell[0]}x{cell[1]}"] = {
            "times_int8": int8[cell]["ratio"], "faster_than_onnx_fp32": onnx[cell]["verdict"] == "faster",
            "kept": onnx[cell]["verdict"] == "faster" and int8[cell]["ratio"] <= SLOWDOWN,
            "pytorch_over_mixed": pytorch[cell]["ratio"], "lowest": pytorch[cell]["lowest"], "highest": pytorch[cell]["highest"],
            "against_pytorch": "about the same speed" if same else pytorch[cell]["verdict"],
        }
    return {"kept": all(s["kept"] for s in settings.values()), "settings": settings}


def overall(accuracy: dict, speed: dict) -> str:
    """Never quoted without the comparison with PyTorch."""
    return "yes" if accuracy["verdict"] == "recovered" and speed["kept"] else "no"


def expected(published_rows: list[dict]) -> dict:
    """Prediction from the published run: the share of the work that returns to float32 takes as long as it does there."""
    cells = stats.cells(published_rows)
    found = {}
    for batch, length in PLANS["mixed"].cells:
        pytorch, fp32, int8 = (cells[v, batch, length]["median_ms"] for v in ("pytorch", "onnx-fp32", "onnx-int8"))
        mixed = int8 + FLOAT_SHARE * (fp32 - int8)
        found[f"{batch}x{length}"] = {"times_int8": mixed / int8, "pytorch_over_mixed": pytorch / mixed}
    return found

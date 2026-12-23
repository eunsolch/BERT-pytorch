"""The decision rules of docs/mixed_precision.md, on invented data. They were fixed before the first measurement."""
import json

import pytest

from benchmarks import mixed_rules as rules
from benchmarks import run

FP32, INT8, MIXED = "onnx-fp32", "onnx-int8", "onnx-int8-mixed"


def predictions(*groups):
    """Groups of (number of texts, FP32 right?, INT8 right?, mixed right?). The right answer is always 1."""
    rows = [(f, i, m) for number, f, i, m in groups for _ in range(number)]
    return [1] * len(rows), *([int(r[k]) for r in rows] for k in range(3))


def judged(*groups):
    return rules.judge_accuracy(rules.compare_answers(*predictions(*groups)))


def test_the_sign_test_is_exact():
    assert rules.sign_test(0, 0) == 1 and rules.sign_test(5, 5) == 1
    assert rules.sign_test(0, 4) == pytest.approx(0.125) and rules.sign_test(7, 1) == pytest.approx(0.0703, abs=1e-4)
    assert rules.sign_test(3, 13) == pytest.approx(0.0213, abs=1e-4) == rules.sign_test(13, 3)


def test_answers_are_followed_text_by_text():
    found = rules.compare_answers(*predictions(
        (7000, 1, 1, 1), (100, 1, 0, 1), (19, 1, 0, 0), (40, 0, 1, 1), (16, 0, 1, 0), (6, 1, 1, 0), (3, 0, 0, 1), (416, 0, 0, 0)))
    assert (found["lost_by_int8"], found["of_these_right_again"]) == (119, 100)
    assert (found["gained_by_int8"], found["of_these_still_right"]) == (56, 40)
    assert (found["new_errors"], found["newly_right"]) == (6, 3)
    assert found["net_errors_of_int8"] == 63 and found["net_errors_recovered"] == 100 - 16 - 6 + 3
    assert found["against_int8"]["changed"] == 125 and found["against_fp32"]["right_to_wrong"] == 25
    assert found["against_fp32"]["sign_test_p"] == rules.sign_test(43, 25)


def test_recovered_needs_more_than_an_improvement():
    same = (7000, 1, 1, 1)
    assert judged(same, (119, 1, 0, 1), (56, 0, 1, 0), (425, 0, 0, 0)) == {"verdict": "recovered", "worse_than_fp32": False}
    # A third of the loss comes back: better than INT8 for certain, but far from FP32.
    assert judged(same, (75, 1, 0, 1), (100, 1, 0, 0), (10, 0, 1, 0), (415, 0, 0, 0))["verdict"] == "partly recovered"
    assert judged(same, (30, 1, 0, 1), (89, 1, 0, 0), (30, 0, 1, 0), (451, 0, 0, 0))["verdict"] == "not recovered"
    assert judged(same, (600, 1, 1, 1))["verdict"] == "not recovered"  # nothing changed at all


def test_a_small_remaining_loss_is_still_reported():
    found = judged((7200, 1, 1, 1), (150, 1, 0, 1), (13, 1, 0, 0), (3, 0, 0, 1), (234, 0, 0, 0))
    assert found == {"verdict": "recovered", "worse_than_fp32": True}


def rounds(**medians):
    """Six settings and eight rounds; a value is the time of a variant, or a function of round and setting."""
    names = {"pytorch": "pytorch", "fp32": FP32, "int8": INT8, "mixed": MIXED}
    return [
        {"variant": names[v], "round": r, "batch": b, "length": n, "accepted": True, "samples_ms": [t(r, (b, n)) if callable(t) else t] * 3}
        for v, t in medians.items() for r in range(8) for b, n in run.PLANS["mixed"].cells
    ]


def test_speed_is_kept_only_if_every_setting_passes():
    assert rules.judge_speed(rounds(pytorch=11, fp32=27, int8=10, mixed=11))["kept"]
    assert not rules.judge_speed(rounds(pytorch=11, fp32=27, int8=10, mixed=11.6))["kept"]
    slow_once = rounds(pytorch=11, fp32=27, int8=10, mixed=lambda r, c: 12 if c == (8, 256) else 11)
    assert not rules.judge_speed(slow_once)["kept"]
    one_bad_round = rounds(pytorch=11, fp32=27, int8=10, mixed=lambda r, c: 28 if (r, c) == (3, (1, 64)) else 11)
    found = rules.judge_speed(one_bad_round)  # the median forgives one round, "in every round" does not
    assert not found["kept"] and found["settings"]["1x64"]["times_int8"] == pytest.approx(1.1)


def test_a_small_difference_from_pytorch_is_called_the_same():
    found = rules.judge_speed(rounds(pytorch=lambda r, c: {1: 20, 8: 11.3}[c[0]], fp32=27, int8=10, mixed=11))["settings"]
    assert found["1x64"]["against_pytorch"] == "faster" and found["8x256"]["against_pytorch"] == "about the same speed"
    slower = rules.judge_speed(rounds(pytorch=10, fp32=27, int8=10, mixed=11))["settings"]
    assert slower["8x64"]["against_pytorch"] == "slower"


@pytest.mark.parametrize("accuracy,kept,answer", [
    ("recovered", True, "yes"), ("recovered", False, "no"), ("partly recovered", True, "no"), ("not recovered", True, "no")])
def test_the_overall_answer_needs_both(accuracy, kept, answer):
    assert rules.overall({"verdict": accuracy}, {"kept": kept}) == answer


def test_the_expectations_follow_from_the_published_run():
    rows = [json.loads(line) for line in (run.ROOT / "docs/results/m2/latency.jsonl").read_text(encoding="utf-8").splitlines()]
    found = rules.expected(rows)
    assert list(found) == [f"{b}x{n}" for b, n in run.PLANS["mixed"].cells]
    text = (run.ROOT / "docs/mixed_precision.md").read_text(encoding="utf-8")
    for setting, e in found.items():
        batch, length = setting.split("x")
        assert f"| {batch} | {length} | {100 * (e['times_int8'] - 1):.0f}% | {e['pytorch_over_mixed']:.2f}x |" in text, setting

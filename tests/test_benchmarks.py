"""The benchmark's bookkeeping. No timing is checked."""
import itertools
import json
import sys

import numpy as np
import pytest

from benchmarks import conditions, run, stats
from benchmarks.conditions import Conditions, environment, problems

GOOD = Conditions(mains=True, low_power=False, thermal=0, performance_share=0.99)


def test_six_rounds_use_all_six_orders():
    orders = [run.order_of(r) for r in range(6)]
    assert sorted(orders) == sorted(itertools.permutations(run.VARIANTS))
    for position in range(3):  # every variant is equally often first, second and third
        assert sorted(o[position] for o in orders) == sorted([*run.VARIANTS] * 2)


def test_cells_are_shuffled_per_round_and_equal_for_all_variants():
    assert len(run.CELLS) == 12 and run.cells_of(0) != run.cells_of(1)
    assert run.cells_of(3) == run.cells_of(3) and sorted(run.cells_of(3)) == sorted(run.CELLS)


@pytest.mark.parametrize(
    "change,expected",
    [
        (dict(), []),
        (dict(mains=False), ["not on mains power"]),
        (dict(low_power=True), ["low-power mode"]),
        (dict(thermal=2), ["thermal state 2"]),
        (dict(performance_share=0.5), ["50% of the CPU time on performance cores"]),
        (dict(mains=None, low_power=None, thermal=None, performance_share=None), ["conditions could not be read"]),
    ],
)
def test_blocks_are_judged_by_conditions_only(change, expected):
    assert problems(GOOD._replace(**change)) == expected


def test_statistics():
    s = stats.summarize([1.0, 2.0, 3.0, 4.0, 100.0], batch=4, length=32)
    assert (s["median_ms"], s["p25_ms"], s["p75_ms"], s["n"]) == (3.0, 2.0, 4.0, 5)
    assert s["p95_ms"] == pytest.approx(80.8)
    assert s["sequences_per_second"] == pytest.approx(4 / 0.003) and s["tokens_per_second"] == pytest.approx(128 / 0.003)


def rows(variant, medians):
    return [
        {"variant": variant, "round": r, "batch": 1, "length": 32, "samples_ms": [m * 0.9, m, m * 1.1], "accepted": True}
        for r, m in enumerate(medians)
    ]


def test_faster_needs_every_round():
    slow = rows("a", [10, 10, 10, 10, 10, 10])
    assert stats.compare(slow + rows("b", [5, 5, 5, 5, 5, 5]), "a", "b")[1, 32] == {
        "ratio": 2.0, "lowest": 2.0, "highest": 2.0, "verdict": "faster",
    }
    assert stats.compare(slow + rows("b", [5, 5, 5, 5, 5, 11]), "a", "b")[1, 32]["verdict"] == "no clear difference"
    assert stats.compare(slow + rows("b", [20] * 6), "a", "b")[1, 32]["verdict"] == "slower"


def test_an_incomplete_comparison_is_refused():
    with pytest.raises(ValueError, match="round"):
        stats.compare(rows("a", [10] * 6) + rows("b", [5] * 5), "a", "b")


def test_rejected_blocks_are_kept_but_not_used():
    data = rows("a", [10] * 6)
    data.append({**data[0], "samples_ms": [999.0], "accepted": False})
    assert stats.cells(data)["a", 1, 32]["n"] == 18


def test_inputs_have_the_exact_length_and_no_padding():
    encoded = [[101, 5, 6, 102], [101, 7, 102], [101, 8, 9, 10, 11, 102]]
    batch = run.fill(encoded, batch=3, length=16, cls=101, sep=102)
    assert batch.shape == (3, 16) and (batch[:, 0] == 101).all() and (batch[:, -1] == 102).all()
    assert not np.isin(batch[:, 1:-1], [0, 101, 102]).any() and len(np.unique(batch, axis=0)) == 3


def test_environment_record_holds_no_personal_data():
    import getpass
    import platform

    text = json.dumps(environment())
    assert getpass.getuser() not in text and platform.node() not in text and "/Users/" not in text
    assert {"processor", "memory_gb", "python", "packages"} <= set(environment())


def test_facts_that_a_machine_does_not_report_are_left_out(monkeypatch):
    """A virtual Mac has no performance and efficiency cores."""
    known = {"machdep.cpu.brand_string": "Apple M1 (Virtual)", "hw.memsize": "7516192768"}
    monkeypatch.setattr(conditions, "_output", lambda *command: known.get(command[-1], ""))
    monkeypatch.setattr(conditions.sys, "platform", "darwin")
    facts = environment()
    assert facts["processor"] == "Apple M1 (Virtual)" and facts["memory_gb"] == 7
    assert "efficiency_cores" not in facts and "model" not in facts


@pytest.mark.skipif(sys.platform != "darwin", reason="reads macOS counters")
def test_macos_counters():
    from benchmarks.conditions import footprint_mb, read_conditions

    block = np.ones((2000, 2000))
    before = footprint_mb()
    kept = [block + i for i in range(5)]  # 160 MB
    after = footprint_mb()
    assert 120 < after["now"] - before["now"] < 250 and after["peak"] >= after["now"] - 1 and len(kept) == 5
    share = read_conditions().performance_share
    assert share is not None and 0 <= share <= 1


def test_batches_cover_every_text_once():
    from benchmarks.extras import STRATEGIES, batches

    texts = [([0] * n, []) for n in (9, 3, 7, 3, 8, 1, 2, 6, 5, 4, 30)]
    for strategy in STRATEGIES:
        groups = batches(texts, strategy)
        assert sorted(i for g in groups for i in g) == list(range(11)) and [len(g) for g in groups] == [8, 3]
    assert max(len(texts[i][0]) for i in batches(texts, "sorted by length")[0]) == 7


def test_a_cell_is_followed_by_a_pause_as_long_as_it_took(monkeypatch):
    """Otherwise the slowest variant heats a Mac without a fan the most, and is slowed down by it."""
    from benchmarks import worker

    clock, slept = [0], []
    monkeypatch.setattr(worker.time, "perf_counter_ns", lambda: clock[0])
    monkeypatch.setattr(worker.time, "sleep", slept.append)

    def classify(ids, segments, mask):
        clock[0] += ids.shape[0] * 10**9  # one second per row

    inputs = {"1x4": np.zeros((1, 4), int), "8x4": np.zeros((8, 4), int)}
    rows = worker.latency(classify, inputs, ["1x4", "8x4"], warmup=2, samples=3)
    assert [r["samples_ms"] for r in rows] == [[1000.0] * 3, [8000.0] * 3]
    assert slept == [5.0, worker.LONGEST_PAUSE]

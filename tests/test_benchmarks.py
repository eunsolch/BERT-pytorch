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


def test_the_second_plan_is_balanced():
    plan = run.PLANS["mixed"]
    assert plan.variants == (*run.VARIANTS, "onnx-int8-mixed") and len(plan.orders) == 8
    assert plan.cells == [(b, n) for b in (1, 8) for n in (64, 128, 256)]
    followed = [pair for order in plan.orders for pair in itertools.pairwise(order)]
    for variant in plan.variants:
        assert all([o[position] for o in plan.orders].count(variant) == 2 for position in range(4))
        assert all(followed.count((variant, other)) == 2 for other in plan.variants if other != variant)
    one_run = [variant for order in plan.orders for variant in order]
    assert all(a != b for a, b in itertools.pairwise(one_run))


def test_the_first_plan_is_what_it_was():
    """Compared with the published run, so that adding a plan cannot change the old one."""
    plan = run.PLANS["original"]
    assert plan.variants == run.VARIANTS and plan.cells == run.CELLS and len(plan.orders) == run.ROUNDS == 6
    lines = (run.ROOT / "docs/results/m2/latency.jsonl").read_text(encoding="utf-8").splitlines()
    measured = [json.loads(line) for line in lines]
    for number, order in enumerate(plan.orders):
        rows = [r for r in measured if r["round"] == number]
        assert list(dict.fromkeys(r["variant"] for r in rows)) == list(order)
        for variant in order:
            assert [(r["batch"], r["length"]) for r in rows if r["variant"] == variant] == run.cells_of(number, plan.cells)


def test_memory_needs_only_the_files_of_its_own_plan(monkeypatch, tmp_path):
    from benchmarks import memory

    monkeypatch.setenv("BERT_ARTIFACTS", str(tmp_path))
    for name in ("fp32.onnx", "int8.onnx", "int8_linear.onnx"):
        (tmp_path / name).write_bytes(b"x" * 7)
    assert memory.onnx_sizes("original") == {"onnx-fp32": 7, "onnx-int8": 7, "onnx-int8-linear": 7}
    with pytest.raises(FileNotFoundError, match="int8_mixed.onnx"):  # before anything is measured
        memory.onnx_sizes("mixed")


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


class Machine:
    """A pretend computer: a clock, a thermal state and a share of performance cores."""

    def __init__(self, monkeypatch, thermal=(), shares=()):
        from benchmarks import worker

        self.now, self.slept, self.thermal, self.shares = 0, [], list(thermal), list(shares)
        monkeypatch.setattr(worker.time, "perf_counter_ns", lambda: self.now)
        monkeypatch.setattr(worker.time, "sleep", self.slept.append)
        monkeypatch.setattr(worker, "cpu_times", lambda: (0, 0))
        monkeypatch.setattr(worker, "read_conditions", self.read)
        self.run = worker.latency

    def read(self, since=None):
        return GOOD._replace(
            thermal=self.thermal.pop(0) if self.thermal else 0, performance_share=self.shares.pop(0) if self.shares else 0.99
        )

    def classify(self, ids, segments, mask):
        self.now += ids.shape[0] * 10**9  # one second per row


def test_a_cell_is_followed_by_a_pause_as_long_as_it_took(monkeypatch):
    """Otherwise the slowest variant heats a Mac without a fan the most, and is slowed down by it."""
    m = Machine(monkeypatch)
    inputs = {"1x4": np.zeros((1, 4), int), "8x4": np.zeros((8, 4), int)}
    rows = m.run(m.classify, inputs, ["1x4", "8x4"], warmup=2, samples=3)
    assert [r["samples_ms"] for r in rows] == [[1000.0] * 3, [8000.0] * 3] and all(r["accepted"] for r in rows)
    assert m.slept == [5.0, 20.0]


@pytest.mark.parametrize("bad", [dict(thermal=[2]), dict(shares=[0.6])])
def test_a_disturbed_cell_is_repeated_and_both_attempts_are_kept(monkeypatch, bad):
    """Judged right after the timing, before the pause in which the machine recovers."""
    m = Machine(monkeypatch, **bad)
    rows = m.run(m.classify, {"1x4": np.zeros((1, 4), int)}, ["1x4"], warmup=1, samples=2)
    assert [(r["accepted"], r["attempt"]) for r in rows] == [(False, 1), (True, 2)] and rows[0]["problems"]


def test_a_cell_that_stays_disturbed_ends_the_block(monkeypatch):
    m = Machine(monkeypatch, thermal=[3] * 9)
    rows = m.run(m.classify, {"1x4": np.zeros((1, 4), int), "2x4": np.zeros((2, 4), int)}, ["1x4", "2x4"], warmup=1, samples=2)
    assert len(rows) == 4 and not any(r["accepted"] for r in rows)


def test_an_unfinished_block_is_not_used():
    rows = [{"batch": 1, "length": 4, "accepted": True, "problems": []}, {"batch": 2, "length": 4, "accepted": False, "problems": ["x"]}]
    kept = run.close_block(rows, expected=2)
    assert [r["accepted"] for r in kept] == [False, False] and kept[0]["problems"] == ["block not finished"]
    good = [{"batch": b, "length": 4, "accepted": True, "problems": []} for b in (1, 2)]
    assert run.close_block(good, expected=2) == good


def test_no_block_starts_on_a_warm_machine(monkeypatch):
    monkeypatch.setattr(run.time, "sleep", lambda s: None)
    monkeypatch.setattr(run, "read_conditions", lambda: GOOD._replace(thermal=1))
    with pytest.raises(SystemExit, match="did not cool down"):
        run.rest(1)
    monkeypatch.setattr(run, "read_conditions", lambda: GOOD._replace(mains=False))
    with pytest.raises(SystemExit, match="mains"):
        run.rest(1)
    monkeypatch.setattr(run, "read_conditions", lambda: GOOD)
    assert run.rest(1) == GOOD


def test_batches_cover_every_text_once():
    from benchmarks.extras import STRATEGIES, batches

    texts = [([0] * n, []) for n in (9, 3, 7, 3, 8, 1, 2, 6, 5, 4, 30)]
    for strategy in STRATEGIES:
        groups = batches(texts, strategy)
        assert sorted(i for g in groups for i in g) == list(range(11)) and [len(g) for g in groups] == [8, 3]
    assert max(len(texts[i][0]) for i in batches(texts, "sorted by length")[0]) == 7


def test_tables_replace_only_their_own_block(monkeypatch):
    """Empty blocks used to swallow everything up to the end of the next table."""
    from benchmarks import report

    monkeypatch.setattr(report, "TABLES", {"one": lambda d: "| 1 |", "two": lambda d: "| 2 |"})
    page = "a\n<!-- one -->\n<!-- end -->\nkept\n<!-- two -->\n<!-- end -->\nb\n"
    filled = "a\n<!-- one -->\n| 1 |\n<!-- end -->\nkept\n<!-- two -->\n| 2 |\n<!-- end -->\nb\n"
    assert report.fill_tables(page, {}) == filled and report.fill_tables(filled, {}) == filled
    with pytest.raises(ValueError, match="unknown table 'three'"):
        report.fill_tables("<!-- three -->\n<!-- end -->", {})

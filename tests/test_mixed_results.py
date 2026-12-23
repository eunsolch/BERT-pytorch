"""The follow-up with two layers in FP32: complete, judged by the rules set beforehand, and quoted correctly."""
import csv
import hashlib
import json
import re
import statistics
from pathlib import Path

import pytest

from benchmarks import mixed_rules as rules
from benchmarks import report, run, stats
from benchmarks.conditions import Conditions, problems
from bert_pytorch import models

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FOLLOW_UP = ROOT / "docs/results", ROOT / "docs/results/mixed"
PLAN, MIXED = run.PLANS["mixed"], rules.MIXED
# As published before the follow-up. It adds files and changes none of these.
PUBLISHED = {
    "ag_news/changes.json": "66784c5e3349d4ec7c3554ddc0fabee9daa014050c0929a65da0c574f7a082ff",
    "ag_news/onnx-fp32.json": "73afd8660d008f0de089437d6baa40d75f51750c5db625ea7c4af2e022a5b677",
    "ag_news/onnx-fp32_predictions.csv": "0088c3ddfb86c815c0b94d6985add8bcb1ad5ce492148c82d9e273f51ac4fd55",
    "ag_news/onnx-int8-linear.json": "4fdd6d5c0634acf3cb858ce3f489d9ec42e379cf6fa9889b02029b2d6ba5d452",
    "ag_news/onnx-int8-linear_predictions.csv": "c342a7a3df180f96b9dff01c6e82d778f731b631c5c1c00d88127d39541fdd76",
    "ag_news/onnx-int8.json": "4ff0fd4b9726341bfeffc2fec15a1cd6dbb66c2257fc989d511972168907d68b",
    "ag_news/onnx-int8_predictions.csv": "3efd262630715c94b6ba3632a1ed7d35e27300df1df429999a05bc107941e757",
    "ag_news/pytorch.json": "1283cc14866008fa124b01ec4c845063e5443b043048030e2577679742517aef",
    "ag_news/pytorch_predictions.csv": "3871b9e12cde1afd4d53ea7e8a5b98d7428ab2989e4bc06658e37e97d462be65",
    "correctness/checkpoint_parity.json": "b75a88e82077050ac4ca802d353303a809a5037c4f12c0c6ee22661305739e4e",
    "m2/confusion.png": "17c14e27c76cf2d0df768e453c4e1f40f45eba97daca7390c8f9d96de4d0a20e",
    "m2/environment.json": "27a5fbd04f8be1a00ebaa98bc1d07a31a9842af341b2fab7b66c9494f461bf10",
    "m2/figures.json": "2a6d69cb0d02bd2e1fda330a78bb6962fed50fbb11b4befcaf43a40d38fe1939",
    "m2/latency.csv": "c2a52ae08b4ed4cbfcfb9fc62e4c0600e8e7b6ebae7fea35d29ed8778040a8af",
    "m2/latency.jsonl": "cd657e8294576820f33a56487c6a1c311c14d65466302c5e24aa8cdd9f716338",
    "m2/latency.png": "5d57fd40e9cd9f3ae836d2c07d3dfba753662d6d2774ccf8cad49bdb5735c279",
    "m2/memory.json": "d4bf2276d1ee0d70f0e03e224756fb78e8204f498d7ff42d83fa2e4e09e51e88",
    "m2/padding.json": "0051679817de34cc561bac29f44de684c1fba6e19b301f861f40840868ac0a1a",
    "m2/reference.json": "5d15ec3ab70f444c3f3fa3f70d123cac299613ab2c7d015e5a7374dccc0efe7f",
    "m2/size_memory_accuracy.png": "db5e5685554e3a8801d66cfeba5bbb7b9f03d0e782c17bab82bee8e51e3887c6",
    "m2/throughput.png": "6db6b332253eb8ee41b6801c0b80bf706feab4d7ffa32306247757d6ef41f25f",
    "m2/tokenization.json": "84f6db8f975a17c7087353e49f53ca31f3e1c5ae77d6f0533f5a22ae586e9799",
    "onnx/int8_error.json": "bceaf7b36889736fdc9db290dd0ad3fa7d0cb0c7cd849808d60bc3738d59518c",
    "onnx/operators.json": "5730de3fcd305439a90694c04cb683c50a7c757451474dbbe6ac15a135c3b783",
}


def sha256(content: bytes | str) -> str:
    return hashlib.sha256(content.encode() if isinstance(content, str) else content).hexdigest()


@pytest.fixture(scope="module")
def data():
    return report.load()


@pytest.fixture(scope="module")
def mixed(data):
    return data["mixed"]


def test_the_published_results_are_untouched(data):
    found = {str(p.relative_to(RESULTS)): sha256(p.read_bytes()) for p in RESULTS.rglob("*")
             if p.is_file() and p.name != ".DS_Store" and not p.is_relative_to(FOLLOW_UP)}
    del found["README.md"]
    assert found == PUBLISHED
    tables = "\n\n".join(make(data) for make in report.TABLES.values())
    assert sha256(tables) == "6aedf9880ddc19da4d4858edf1b5ae02b7afb2d65f8cb187ac3f0c3bf1ad7975"


def test_the_rules_are_those_pushed_before_the_file_existed():
    """Commit e247c58 holds both, and the first measurement is from a later commit."""
    text = (ROOT / "docs/mixed_precision.md").read_text(encoding="utf-8")
    protocol = text[text.index("## Protocol") : text.index("## Results")].strip()
    assert sha256(protocol) == "b2c943dddc406a7f2b4201498cc41489b5d50bc8d0c79b153c6703313f56cc48"
    code = (ROOT / "benchmarks/mixed_rules.py").read_bytes()
    assert sha256(code) == "c9b469a1b648c8dc61c4db8857f3a4da8f620e2b0ff53e66cc3e8128abd7e018"


def test_one_session_followed_the_plan(mixed):
    settings = mixed["environment"]["settings"]
    assert settings["plan"] == "mixed" and settings["conditions_checked"] and "local changes" not in settings["commit"]
    cells = stats.cells(mixed["latency"])
    assert set(cells) == {(v, *c) for v in PLAN.variants for c in PLAN.cells} and {c["n"] for c in cells.values()} == {80}
    accepted = [r for r in mixed["latency"] if r["accepted"]]
    for r in accepted:
        now, before = Conditions(**r["conditions"]), Conditions(**r["conditions_before"])
        assert not r["problems"] and not problems(now) and before.thermal == 0 and before.mains and not before.low_power
    assert all(r["problems"] for r in mixed["latency"] if not r["accepted"])
    for number, order in enumerate(PLAN.orders):
        mine = [r for r in accepted if r["round"] == number]
        assert tuple(v for _, v in sorted({(r["position"], r["variant"]) for r in mine})) == order
        assert len({r["block"] for r in mine}) == 4  # one process per variant
    assert len(mixed["memory"]["runs"]) == 4 * 2 * 3


def test_every_measurement_used_the_same_files_and_versions(data, mixed):
    hashes = mixed["environment"]["model_files_sha256"]
    assert hashes == mixed["memory"]["model_files_sha256"] and set(hashes) == set(PLAN.variants)
    assert {v: hashes[v] for v in report.MAIN} == data["environment"]["model_files_sha256"]
    assert mixed["accuracy"][MIXED]["model_file_sha256"] == mixed["operators"]["sha256"] == hashes[MIXED]
    assert mixed["operators"]["against_int8"]["sha256"] == hashes["onnx-int8"] and mixed["operators"]["against_fp32"]["sha256"] == hashes["onnx-fp32"]
    assert mixed["environment"]["environment"] == mixed["memory"]["environment"]
    assert mixed["environment"]["environment"]["packages"] == data["environment"]["environment"]["packages"]
    same = ("dataset", "checkpoint", "versions", "max_length", "batch_size", "threads", "tokens")
    assert all(mixed["accuracy"][MIXED][k] == data["accuracy"]["onnx-int8"][k] for k in same)


def test_only_the_two_layers_run_in_float(mixed):
    facts = mixed["operators"]
    layers = facts["linear_layers"]
    kept = {name for name, layer in layers.items() if layer["weight_type"] == "float32"}
    assert len(layers) == 74 and kept == set(models.FLOAT_LAYERS)
    for name, layer in layers.items():
        if name in kept:
            assert layer["kernel"] == "MatMul" and layer["input_types"] == ["float"]
        else:
            assert layer["weight_type"] == "int8" and layer["kernel"] in {"DynamicQuantizeMatMul", "MatMulIntegerToFloat"}
    assert facts["quantized_embeddings"] == 3 and facts["float_products_with_constant_weight"] == 2
    assert facts["against_int8"]["different"] == [] == facts["against_fp32"]["different"]
    assert facts["against_int8"]["only_in_first"] == sorted(layers[name]["weight"] for name in kept)
    assert facts["against_fp32"]["float_weights_are_identical"]


def test_the_accuracy_adds_up(mixed):
    m, predictions = mixed["accuracy"][MIXED]["metrics"], mixed["predictions"][MIXED]
    matrix, answers = m["confusion"], mixed["answers"]
    assert m["total"] == len(predictions) == 7600 and [sum(row) for row in matrix] == [1900] * 4
    assert [sum(row[j] for row in matrix) for j in range(4)] == [predictions.count(j) for j in range(4)]
    assert m["correct"] == sum(matrix[i][i] for i in range(4)) and m["accuracy"] == m["correct"] / 7600
    f1 = [2 * matrix[i][i] / (1900 + sum(row[i] for row in matrix)) for i in range(4)]
    assert m["macro_f1"] == pytest.approx(sum(f1) / 4) and [c["f1"] for c in m["per_class"].values()] == pytest.approx(f1)
    right = {v: mixed["accuracy"][v]["metrics"]["correct"] for v in PLAN.variants}
    for name, other in (("against_int8", "onnx-int8"), ("against_fp32", "onnx-fp32")):
        change = answers[name]
        assert change["changed"] == sum(a != b for a, b in zip(mixed["predictions"][other], predictions))
        assert change["wrong_to_right"] - change["right_to_wrong"] == right[MIXED] - right[other]
    assert answers["lost_by_int8"] - answers["gained_by_int8"] == answers["net_errors_of_int8"] == right["onnx-fp32"] - right["onnx-int8"]
    assert answers["net_errors_recovered"] == right[MIXED] - right["onnx-int8"]
    assert answers["net_errors_recovered"] == (
        answers["of_these_right_again"] - (answers["gained_by_int8"] - answers["of_these_still_right"]) - answers["new_errors"] + answers["newly_right"])


def test_calm_rounds_are_those_in_which_pytorch_was_as_fast_as_before():
    cells, variants = PLAN.cells, PLAN.variants

    def session(rounds, slow=()):
        return [{"variant": v, "round": r, "batch": b, "length": n, "accepted": True, "samples_ms": [100 * (1 + dict(slow).get((v, r, b, n), 0))] * 3}
                for v in variants for r in range(rounds) for b, n in cells]

    slow = {("pytorch", 1, 8, 256): 0.03, ("pytorch", 2, 1, 64): 0.01, ("onnx-int8", 3, 1, 64): 0.5}
    assert report.calm_rounds({"latency": session(4, slow), "main_latency": session(6)}) == [0, 2, 3]


def test_every_reason_for_a_rejection_is_listed():
    def row(*reasons):
        return {"variant": "onnx-int8", "accepted": not reasons, "problems": list(reasons)}

    share = "{}% of the CPU time on performance cores".format
    rows = [row(), row(share(75)), row(share(88), "not on mains power"), row("not on mains power")]
    text = report.mixed_rejected_table({"latency": rows}).splitlines()[4]
    assert text == ("| ONNX Runtime INT8 | 1 | 3 | 75 to 88% of the CPU time on performance cores, at least 90% needed (2); "
                    "not on mains power (2) |")


def test_the_table_of_answers_also_fits_a_failed_experiment(mixed):
    slow = [{**r, "samples_ms": [3 * x for x in r["samples_ms"]]} if r["variant"] == MIXED else r for r in mixed["latency"]]
    unchanged = {**mixed["answers"]["against_int8"], "changed": 0, "accuracy_change_points": 0.0, "interval_95_points": None}
    text = report.mixed_answer_table({**mixed, "latency": slow, "answers": {**mixed["answers"], "against_int8": unchanged}})
    assert "| Does accuracy improve over INT8? | no answer changed | no |" in text and "**no**, in 0 of 6 settings" in text
    assert "| Overall | Accuracy not recovered, speed not kept | **no** |" in text and "slower in 6 of 6 settings" in text


@pytest.mark.parametrize("factor,expected", [(1.0, ["2, 3, 5, 7 and 8"]), (1.05, ["In all rounds"]), (0.6, [])])
def test_the_note_on_pytorch_fits_the_data(mixed, factor, expected):
    rows = [{**r, "samples_ms": [factor * x for x in r["samples_ms"]]} if r["variant"] == "pytorch" else r for r in mixed["latency"]]
    note = report.slow_rounds_note({**mixed, "latency": rows})
    assert all(text in note for text in expected) and bool(note) == bool(expected)


def test_the_figures_and_the_csv_were_made_from_these_results(mixed):
    record = json.loads((FOLLOW_UP / "m2/figures.json").read_text(encoding="utf-8"))
    assert record["drawn_from"] == report.mixed_source_hashes()
    assert record["figures"] == ["tradeoff.png", "speed.png"]
    assert all((FOLLOW_UP / "m2" / name).stat().st_size > 20_000 for name in record["figures"])
    cells = stats.cells(mixed["latency"])
    with (FOLLOW_UP / "m2/latency.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(cells) == 24
    for r in rows:
        for name, value in cells[r["variant"], int(r["batch"]), int(r["length"])].items():
            assert float(r[name]) == pytest.approx(value, abs=1e-4), name


def test_every_number_and_verdict_in_the_text(data, mixed):
    """Every sentence about the follow-up is rebuilt here from the raw results."""
    page, readme = (" ".join((ROOT / name).read_text(encoding="utf-8").split()) for name in ("docs/mixed_precision.md", "README.md"))
    accuracy, speed = rules.judge_accuracy(mixed["answers"]), rules.judge_speed(mixed["latency"])
    assert accuracy == {"verdict": "recovered", "worse_than_fp32": False} and speed["kept"] and rules.overall(accuracy, speed) == "yes"
    settings, a = speed["settings"], mixed["answers"]
    assert all(s["against_pytorch"] == "faster" and s["lowest"] > 1 for s in settings.values()) and len(settings) == 6
    correct = {v: mixed["accuracy"][v]["metrics"]["correct"] for v in PLAN.variants}
    files, fp32, gained = mixed["memory"]["file_bytes"], a["against_fp32"], a["gained_by_int8"]
    slower = [f"{100 * (s['times_int8'] - 1):.0f}" for s in settings.values()]
    onnx = [r["ratio"] for r in stats.compare(mixed["latency"], "onnx-fp32", MIXED).values()]
    assert (min(slower), max(slower)) == ("8", "9")
    # The warning about PyTorch: slower than before in all but three rounds, unlike INT8
    new, old = stats.cells(mixed["latency"]), stats.cells(data["latency"])
    change = {v: [100 * (new[v, *c]["median_ms"] / old[v, *c]["median_ms"] - 1) for c in PLAN.cells] for v in ("pytorch", "onnx-int8")}
    calm = report.calm_rounds(mixed)
    quiet = stats.compare([r for r in mixed["latency"] if r["round"] in calm], "pytorch", MIXED)
    assert calm == [0, 3, 5] and rules.SAME_SPEED[0] <= quiet[8, 256]["ratio"] < quiet[8, 128]["ratio"] <= rules.SAME_SPEED[1]
    # Verdicts of INT8 against PyTorch that differ between the sessions
    before, now = (stats.compare(rows, "pytorch", "onnx-int8") for rows in (data["latency"], mixed["latency"]))
    assert {c for c in PLAN.cells if before[c]["verdict"] != now[c]["verdict"]} == {(1, 256), (8, 64)}
    assert before[1, 256]["verdict"] == before[8, 64]["verdict"] == "no clear difference" and {r["verdict"] for r in now.values()} == {"faster"}
    for slow, fast in (("onnx-fp32", "onnx-int8"), ("pytorch", "onnx-fp32")):  # the others agree
        first, second = (stats.compare(rows, slow, fast) for rows in (data["latency"], mixed["latency"]))
        assert all(first[c]["verdict"] == second[c]["verdict"] for c in PLAN.cells)
    # With the rejected first attempts instead of the repeats, only the verdicts for one text of 256 tokens change.
    first = [{**r, "accepted": r["attempt"] == 1} for r in mixed["latency"]]
    unrepeated = rules.judge_speed(first)
    assert unrepeated["kept"] and {r["verdict"] for r in stats.compare(first, "onnx-fp32", "onnx-int8").values()} == {"faster"}
    assert {k for k, s in unrepeated["settings"].items() if s["against_pytorch"] != "faster"} == {"1x256"}
    int8_first = stats.compare(first, "pytorch", "onnx-int8")
    assert {c for c, r in int8_first.items() if r["verdict"] != "faster"} == {(1, 256)}
    assert unrepeated["settings"]["1x256"]["against_pytorch"] == int8_first[1, 256]["verdict"] == "no clear difference"
    assert {r["variant"] for r in mixed["latency"] if not r["accepted"]} == {MIXED, "onnx-int8"}
    share = {}
    for name, rows in (("new", mixed["latency"]), ("main", data["latency"])):
        for r in rows:
            if r["variant"] == "pytorch" and r["accepted"]:
                share[name, r["round"]] = min(share.get((name, r["round"]), 100), 100 * r["conditions"]["performance_share"])
    low = [share["new", r] for r in (4, 6, 7)]
    assert min(share["new", 1], share["new", 2]) > 99
    # How much of the lead beyond the expectation disappears in the calm rounds
    gone = {}
    for name, e in rules.expected(data["latency"]).items():
        cell, more = tuple(map(int, name.split("x"))), settings[name]["pytorch_over_mixed"] - e["pytorch_over_mixed"]
        gone[name] = (settings[name]["pytorch_over_mixed"] - quiet[cell]["ratio"]) / more
    assert 0.45 < gone.pop("8x256") < 0.55 and min(gone.values()) > 0.7
    moves = [(x, y) for x, y in zip(mixed["predictions"]["onnx-fp32"], mixed["predictions"][MIXED]) if x != y]
    int8_moves = [(x, y) for x, y in zip(mixed["predictions"]["onnx-fp32"], mixed["predictions"]["onnx-int8"]) if x != y]
    margin = {v: statistics.median(mixed["margins"][v]) for v in PLAN.variants}
    assert 0.45 < margin["onnx-int8"] / margin["onnx-fp32"] < 0.55 and margin[MIXED] / margin["onnx-fp32"] > 0.99
    answers = f"{correct[MIXED]:,} right answers, "
    interval = [f"{x:+.2f}" for x in fp32["interval_95_points"]]
    lead = f"the lead is {quiet[8, 128]['ratio']:.2f} and {quiet[8, 256]['ratio']:.2f}, which"
    for sentence in (
        answers + f"against {correct['onnx-fp32']:,} with FP32 and {correct['onnx-int8']:,} with INT8. By the rules below this is \"{accuracy['verdict']}\"",
        f"{files[MIXED] / 1e6:.1f} MB instead of {files['onnx-int8'] / 1e6:.1f}, which is still {files['onnx-fp32'] / files[MIXED]:.1f} times smaller than FP32. "
        f"It is {min(slower)} to {max(slower)}% slower than INT8, and the process needs {report.memory_after(mixed, MIXED, '1x128'):.0f} MB "
        f"instead of {report.memory_after(mixed, 'onnx-int8', '1x128'):.0f}",
        f"All {mixed['operators']['against_int8']['identical']} constants",
        f"and {a['net_errors_recovered']} of the net {a['net_errors_of_int8']} errors disappear. Of the {a['lost_by_int8']} answers that INT8 lost, "
        f"{a['lost_by_int8'] - a['of_these_right_again']} stay wrong. Of the {gained} that INT8 had gained, {gained - a['of_these_still_right']} are lost again",
        f"{fp32['changed']} predictions differ: {fp32['right_to_wrong']} right answers are lost, {fp32['wrong_to_right']} are gained, and {fp32['wrong_to_other_wrong']} are wrong",
        f"(p = {fp32['sign_test_p']:.2f})", f"a loss of up to {interval[0][1:]} points",
        f"{sum(y == 0 for _, y in int8_moves)} of its {len(int8_moves)} changed predictions went there, and {'one' if sum(x == 0 for x, _ in int8_moves) == 1 else '?'} left. "
        f"With the new file {sum(y == 0 for _, y in moves)} of {len(moves)} go there and {sum(x == 0 for x, _ in moves)} leave",
        f"Its median was {min(change['pytorch']):.0f} to {max(change['pytorch']) + 0.5:.0f}% higher than in the main session, "
        f"while that of INT8 changed by at most {max(map(abs, change['onnx-int8'])):.1f}%",
        f"These are rounds 1, 4 and 6, in which PyTorch was at most {100 * report.CALM:.0f}% slower",
        f"for eight texts of 128 and 256 tokens is {quiet[8, 128]['ratio']:.2f} and {quiet[8, 256]['ratio']:.2f}, which the rules",
        f"one text of 64 or 128 tokens: {settings['1x64']['pytorch_over_mixed']:.1f} and {settings['1x128']['pytorch_over_mixed']:.1f} times",
        f"{sum(not r['accepted'] for r in mixed['latency'])} of {len(mixed['latency'])} measurements ran too much on the slower cores",
        f"against the new file (ratio {unrepeated['settings']['1x256']['lowest']:.2f}) and one against INT8 ({int8_first[1, 256]['lowest']:.2f})",
        f"fell to {min(low):.0f} to {max(low):.0f}% in some settings, against at least {min(v for (name, _), v in share.items() if name == 'main'):.1f}%",
    ):
        assert sentence in page, sentence
    for sentence in (
        f"gives {answers}FP32 {correct['onnx-fp32']:,} and INT8 {correct['onnx-int8']:,}. It has {files[MIXED] / 1e6:.0f} MB and is {min(slower)} to {max(slower)}% slower than INT8. "
        f"Against PyTorch it is {settings['1x64']['pytorch_over_mixed']:.1f} times faster for one text of 64 tokens",
        f"reaches {correct[MIXED] / 7600:.2%} on this test set, against {correct['onnx-fp32'] / 7600:.2%} for FP32",
        f"INT8 makes {a['net_errors_of_int8']} more errors than FP32, and this file makes {'one' if correct['onnx-fp32'] - correct[MIXED] == 1 else '?'} more, "
        f"with a 95% interval from {interval[0]} to {interval[1]} points",
        f"{fp32['changed']} predictions differ, {fp32['right_to_wrong']} right answers are lost and {fp32['wrong_to_right']} are gained",
        f"{files['onnx-fp32'] / files[MIXED]:.1f} times smaller instead of {files['onnx-fp32'] / files['onnx-int8']:.1f}, "
        f"and the model runs {min(onnx):.1f} to {max(onnx):.1f} times faster. It is {min(slower)} to {max(slower)}% slower than INT8",
        f"{settings['1x64']['pytorch_over_mixed']:.1f} times for one text of 64 tokens and {settings['1x128']['pytorch_over_mixed']:.1f} times for 128",
        f"the measured lead is {settings['8x128']['pytorch_over_mixed']:.2f} and {settings['8x256']['pytorch_over_mixed']:.2f}", lead,
    ):
        assert sentence in readme, sentence


@pytest.mark.parametrize("page", ["README.md", "docs/mixed_precision.md", "docs/results/README.md"])
def test_every_page_with_the_result_calls_it_exploratory(page):
    assert "xploratory" in (ROOT / page).read_text(encoding="utf-8")


def test_the_report_works_without_the_follow_up(tmp_path):
    pytest.importorskip("matplotlib", reason='needs the "bench" extra')
    for path in PUBLISHED:
        if not path.endswith((".png", "figures.json", "latency.csv")):
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / path).write_bytes((RESULTS / path).read_bytes())
    report.main(["--results", str(tmp_path)])
    page = (tmp_path / "tables.md").read_text(encoding="utf-8")
    assert all(f"## {name}\n" in page for name in report.TABLES) and "mixed" not in page and not (tmp_path / "mixed").exists()


@pytest.mark.parametrize("missing", ["ag_news", "m2/memory.json", "ag_news/changes.json"])
def test_an_unfinished_follow_up_is_left_out(tmp_path, capsys, missing):
    for path in RESULTS.rglob("*"):
        name = path.relative_to(RESULTS)
        if path.suffix in {".json", ".jsonl", ".csv"} and not str(name).startswith(f"mixed/{missing}"):
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_bytes(path.read_bytes())
    assert report.load(tmp_path)["mixed"] is None
    assert f"mixed/{missing}" in capsys.readouterr().out
    report.write_changes([0] * 7600, tmp_path)  # must not stop either


def test_the_follow_up_is_part_of_an_own_report(tmp_path):
    pytest.importorskip("matplotlib", reason='needs the "bench" extra')
    for path in RESULTS.rglob("*"):
        if path.is_file() and path.suffix in {".json", ".jsonl"} or path.name.endswith("_predictions.csv"):
            (tmp_path / path.relative_to(RESULTS)).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / path.relative_to(RESULTS)).write_bytes(path.read_bytes())
    report.main(["--results", str(tmp_path)])
    page = (tmp_path / "tables.md").read_text(encoding="utf-8")
    assert all(f"## {name}\n" in page for name in report.MIXED_TABLES)
    assert all((tmp_path / "mixed/m2" / name).exists() for name in ("tradeoff.png", "speed.png", "latency.csv"))


def test_no_dataset_text_is_published():
    for path in (FOLLOW_UP / "ag_news").iterdir():
        content = path.read_text(encoding="utf-8")
        if path.suffix == ".csv":
            assert re.fullmatch(r"row,prediction,margin\n(\d+,[0-3],\d+\.\d+\n)+", content)
        else:
            strings = json.dumps(json.loads(content)).split('"')[1::2]
            assert not [t for t in strings if len(t) > 64 or " " in t.strip() and len(t.split()) > 6], path.name

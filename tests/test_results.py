"""The published results are complete, consistent with the pages that quote them, and anonymous."""
import csv
import json
import re
import statistics
from pathlib import Path

import pytest

from benchmarks import report, run, stats
from benchmarks.conditions import Conditions, problems
from bert_pytorch.data.ag_news import LABELS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"
PRIVATE = re.compile(r"/Users/|/home/|/private/|[\w.+-]+@[\w-]+\.\w{2,}|\b\w+\.(local|lan)\b|hf_[A-Za-z0-9]{20}")


@pytest.fixture(scope="module")
def data():
    return report.load()


def test_every_cell_has_sixty_accepted_samples(data):
    cells = stats.cells(data["latency"])
    assert set(cells) == {(v, *c) for v in run.VARIANTS for c in run.CELLS}
    assert {c["n"] for c in cells.values()} == {run.ROUNDS * run.SAMPLES}


def test_the_protocol_was_followed(data):
    settings = data["environment"]["settings"]
    assert settings["conditions_checked"] and "local changes" not in settings["commit"]
    accepted = [r for r in data["latency"] if r["accepted"]]
    for r in accepted:
        now, before = Conditions(**r["conditions"]), Conditions(**r["conditions_before"])
        assert not r["problems"] and not problems(now) and before.thermal == 0 and before.mains and not before.low_power
    assert all(r["problems"] for r in data["latency"] if not r["accepted"])
    for number in range(run.ROUNDS):
        position = {r["position"]: r["variant"] for r in accepted if r["round"] == number}
        assert tuple(position[i] for i in range(3)) == run.order_of(number)
        blocks = {(r["variant"], r["block"]) for r in accepted if r["round"] == number}
        assert len(blocks) == 3  # one process per variant


def test_speed_accuracy_and_memory_belong_to_the_same_files(data):
    hashes = data["environment"]["model_files_sha256"]
    assert hashes == data["memory"]["model_files_sha256"]
    for name in run.VARIANTS:
        assert data["accuracy"][name]["model_file_sha256"] == hashes[name]
    operators = json.loads((RESULTS / "onnx/operators.json").read_text(encoding="utf-8"))
    for name, facts in operators.items():
        assert facts["sha256"] == data["accuracy"][name]["model_file_sha256"]
    assert data["int8_error"]["model_file_sha256"] == hashes["onnx-int8"]


def test_side_experiments_ran_undisturbed_on_the_same_software(data):
    for name in ("tokenization", "padding", "reference"):
        record = json.loads((RESULTS / f"m2/{name}.json").read_text(encoding="utf-8"))
        assert record["environment"] == data["environment"]["environment"] and "local changes" not in record["commit"]
        results = record["result"] if isinstance(record["result"], list) else [record["result"]]
        assert not [p for r in results for c in r["conditions"] for p in problems(Conditions(**c))]


def test_metrics_follow_from_the_confusion_matrix_and_predictions(data):
    for name in report.NAMES:
        m, predictions = data["accuracy"][name]["metrics"], data["predictions"][name]
        matrix = m["confusion"]
        assert m["total"] == len(predictions) == 7600 and [sum(row) for row in matrix] == [1900] * 4
        assert [sum(row[j] for row in matrix) for j in range(4)] == [predictions.count(j) for j in range(4)]
        assert m["correct"] == sum(matrix[i][i] for i in range(4)) and m["accuracy"] == m["correct"] / 7600
        f1 = []
        for i, label in enumerate(LABELS):
            hits, predicted = matrix[i][i], sum(row[i] for row in matrix)
            precision, recall = hits / predicted, hits / 1900
            f1.append(2 * precision * recall / (precision + recall))
            assert m["per_class"][label]["f1"] == pytest.approx(f1[-1])
        assert m["macro_f1"] == pytest.approx(sum(f1) / 4)


def test_changed_predictions_are_counted_correctly(data):
    base = data["predictions"]["pytorch"]
    for name, change in data["changes"].items():
        other = data["predictions"][name]
        assert change["changed"] == sum(a != b for a, b in zip(base, other))
        gained = data["accuracy"][name]["metrics"]["correct"] - data["accuracy"]["pytorch"]["metrics"]["correct"]
        assert change["wrong_to_right"] - change["right_to_wrong"] == gained


PAGES = {
    "README.md": {"overview", "latency", "mixed_overview"},
    "docs/results/README.md": {"accuracy", "classes", "margins", "int8_error", "int8_layers", "latency", "ratios", "rejected", "memory", "padding"},
    "docs/correctness.md": {"parity"},
    "docs/mixed_precision.md": set(report.MIXED_TABLES),
}


@pytest.mark.parametrize("page", PAGES)
def test_tables_in_the_documentation_match_the_raw_results(data, page):
    text = (ROOT / page).read_text(encoding="utf-8")
    blocks = re.findall(r"<!-- (\w+) -->\n(.*?)<!-- end -->", text, flags=re.S)
    assert {name for name, _ in blocks} == PAGES[page] and all(body.startswith("| ") for _, body in blocks)
    assert report.fill_tables(text, data) == text


def test_numbers_in_the_text_of_the_readme(data):
    """Every sentence with a measured number is rebuilt here from the raw results."""
    cells = stats.cells(data["latency"])
    quantized, deployed, exported = (
        stats.compare(data["latency"], *pair)
        for pair in (("onnx-fp32", "onnx-int8"), ("pytorch", "onnx-int8"), ("pytorch", "onnx-fp32"))
    )

    def speed(variant):
        return [c["tokens_per_second"] for key, c in cells.items() if key[0] == variant]

    def correct(name):
        return data["accuracy"][name]["metrics"]["correct"]

    change = data["changes"]["onnx-int8"]
    low, high = change["interval_95_points"]
    files, runs = data["memory"]["file_bytes"], report.memory_after
    gains = [r["ratio"] for r in quantized.values()]
    world = [data["accuracy"][v]["metrics"]["per_class"]["World"]["precision"] for v in ("pytorch", "onnx-int8")]
    ours, theirs = "this project", "transformers 5.27.1, sdpa"
    small, large = (c["median_ms"] for c in data["reference"]["cells"])
    int8_padding = data["padding"][-1]["strategies"]
    changed = [s["predictions_changed_against_single_texts"] for s in int8_padding.values()]
    facts = json.loads((RESULTS / "onnx/operators.json").read_text(encoding="utf-8"))["onnx-int8"]
    integer = sum(o["time_share"] for name, o in facts["executed"].items() if name in ("DynamicQuantizeMatMul", "MatMulIntegerToFloat"))
    slowed = [
        statistics.median(r["samples_ms"]) / cells["onnx-int8", r["batch"], r["length"]]["median_ms"] - 1
        for r in data["latency"] if r["variant"] == "onnx-int8" and r["round"] == 3
    ]
    margin = [statistics.median(data["margins"][v]) for v in ("pytorch", "onnx-int8")]
    error = data["int8_error"]
    moved, layers = error["mean_absolute_difference_from_fp32"], error["inputs_of_the_second_feed_forward_layer"]
    two = [layers[name] for name in sorted(error["the_two_layers"], key=list(layers).index)]
    profile = json.loads((RESULTS / "onnx/operators.json").read_text(encoding="utf-8"))["onnx-fp32"]["executed"]
    moves = [(a, b) for a, b in zip(data["predictions"]["pytorch"], data["predictions"]["onnx-int8"]) if a != b]
    studied = range(0, 7600, 152)
    late = next(r for r in data["latency"] if (r["variant"], r["round"], r["batch"], r["length"]) == ("onnx-int8", 4, 8, 64))
    parity = [report.parity_table(data).splitlines()[i].split(" | ") for i in (3, 5, 6, 7)]  # hidden, class, MLM, NSP
    assert sum(x > 1.1 * min(late["samples_ms"]) for x in late["samples_ms"]) == 4
    assert round(100 * late["conditions"]["performance_share"]) == 91
    assert len(studied) == error["texts"] and not [i for i in studied if data["predictions"]["pytorch"][i] != data["predictions"]["onnx-int8"][i]]
    assert max(small[ours] / small[theirs], large[ours] / large[theirs]) < 1.04
    assert f"about {data['tokenization']['median'] / 1000:.2f} ms per text" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert [list(layers).index(name) + 1 for name in error["the_two_layers"]] == [10, 11] and 0.45 < margin[1] / margin[0] < 0.55
    assert all(3.5 < r["median_of_99.9_percentile"] < 4 for r in two)
    zeros = [r["median_share_rounded_to_zero"] for r in layers.values()]
    assert [round(100 * r["median_share_rounded_to_zero"]) for r in two] == [93, 93]
    assert error["this_calculation_against_onnx_runtime"]["same_class"] == error["texts"] == 50
    assert all(r["verdict"] == "faster" for r in quantized.values()) and len(quantized) == 12
    assert facts["operators"]["MatMulInteger"] == 74 and facts["operators"]["MatMul"] == 24 and facts["quantized_embeddings"] == 3
    assert facts["float_products_with_constant_weight"] == 0
    assert max(slowed[2:]) < 0.02 < min(slowed[:2])  # only the first two stand out
    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    for sentence in (
        f"INT8 is {min(gains):.1f} to {max(gains):.1f} times faster** in all 12 combinations",
        f"{deployed[1, 32]['ratio']:.1f} times for one text of 32 tokens, only {deployed[8, 256]['ratio']:.1f} times for eight texts of 256",
        f"in every round in {sum(r['verdict'] == 'faster' for r in deployed.values())} of the 12 combinations",
        f"slower than PyTorch in {sum(r['verdict'] == 'slower' for r in exported.values())} of 12 combinations, by up to {1 / min(r['ratio'] for r in exported.values()):.1f} times",
        f"file is {files['pytorch'] / files['onnx-int8']:.1f} times smaller.** The process needs {runs(data, 'pytorch', '1x128') / runs(data, 'onnx-int8', '1x128'):.1f} times less memory than PyTorch "
        f"after one text of 128 tokens, and {runs(data, 'pytorch', '8x128') / runs(data, 'onnx-int8', '8x128'):.1f} times less after a batch of eight",
        f"matrix products take {100 * (profile['MatMul']['time_share'] + profile['FusedMatMul']['time_share']):.0f}%",
        f"about {large[theirs] / cells['onnx-int8', 8, 128]['median_ms']:.2f} instead of {deployed[8, 128]['ratio']:.2f}",
        f"{sum(b == 0 for _, b in moves)} of the {len(moves)} move to *World*, and only {'one' if sum(a == 0 for a, _ in moves) == 1 else '?'} leaves it",
        f"average size of an FP32 score is {error['mean_absolute_logit']:.1f}",
        f"Largest difference {max(parity[0][1:3], key=float)}, limit {parity[0][-1].rstrip(' |')}",
        f"Largest difference {max(parity[1][1:3], key=float)}, limit {parity[1][-1].rstrip(' |')}",
        f"Largest differences {max(parity[2][3:5], key=float)} and {max(parity[3][3:5], key=float)}, limits {parity[2][-1].rstrip(' |')} and {parity[3][-1].rstrip(' |')}",
        f"{correct('pytorch') - correct('onnx-int8')} more wrong answers in 7,600:** {-change['accuracy_change_points']:.2f} percentage points, with a 95% interval from {-high:.2f} to {-low:.2f}",
        f"{100 * integer:.0f}% of the time",
        f"processes {round(min(speed('onnx-int8')), -2):,.0f} to {round(max(speed('onnx-int8')) / 50) * 50:,.0f} tokens per second",
        f"PyTorch goes from {min(speed('pytorch')):,.0f} with one short text to {round(max(speed('pytorch')) / 50) * 50:,.0f}",
        f"{small[ours]:.1f} ms against {small[theirs]:.1f} ms for one text of 64 tokens, and {large[ours]:.0f} ms against {large[theirs]:.0f} ms for eight of 128",
        f"handled {int8_padding['fixed 128']['texts_per_second']:.0f} texts per second",
        f"gave {int8_padding['longest in batch']['texts_per_second']:.0f}, and sorting by length first gave {int8_padding['sorted by length']['texts_per_second']:.0f}",
        f"changes {change['changed']} of 7,600 predictions: {change['right_to_wrong']} right answers become wrong, {change['wrong_to_right']} wrong ones become right, and {change['wrong_to_other_wrong']} stay wrong",
        f"precision falls from {world[0]:.3f} to {world[1]:.3f}",
        f"made {correct('onnx-int8') - correct('onnx-int8-linear')} more errors and its file is {100 * (files['onnx-int8-linear'] / files['onnx-int8'] - 1):.0f}% larger",
        f"were {round(100 * min(slowed[:2]))} to {round(100 * max(slowed[:2]))}% slower",
        f"falls from {margin[0]:.2f} to {margin[1]:.2f}",
        f"| Everything | {moved['this calculation, everything in 8 bits']:.3f} |",
        f"| Only the weights of the linear layers | {moved['only the weights of linear layers']:.3f} |",
        f"| Only the inputs of two linear layers | {moved['only the inputs of two layers']:.3f} |",
        f"| Everything except the inputs of these two | {moved['everything except the inputs of these two']:.3f} |",
        f"up to {two[0]['largest']:.0f} and {two[1]['largest']:.0f}",
        f"In the first eight encoder layers it is {100 * min(zeros[:8]):.0f} to {100 * max(zeros[:8]):.0f}%",
        f"{min(changed)} to {max(changed)} of {data['padding'][-1]['texts']} predictions differed",
        f"this project counted {correct('pytorch'):,}",
    ):
        assert sentence in text, sentence


def test_numbers_in_the_text_of_the_results_page(data):
    text = " ".join((RESULTS / "README.md").read_text(encoding="utf-8").split())
    error = data["int8_error"]
    assert f"average size of an FP32 score is {error['mean_absolute_logit']:.1f}." in text
    assert f"differ by {error['this_calculation_against_onnx_runtime']['mean_absolute_difference']:.2f} on average" in text
    assert f"takes {data['tokenization']['median'] / 1000:.3f} ms" in text
    assert f"{data['padding'][0]['texts']} AG News texts in batches of {data['padding'][0]['batch']}" in text


def test_the_csv_matches_the_raw_samples(data):
    cells = stats.cells(data["latency"])
    with (RESULTS / "m2/latency.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(cells)
    for r in rows:
        for name, value in cells[r["variant"], int(r["batch"]), int(r["length"])].items():
            assert float(r[name]) == pytest.approx(value, abs=1e-4), name


def test_the_figures_were_drawn_from_these_results():
    record = json.loads((RESULTS / "m2/figures.json").read_text(encoding="utf-8"))
    assert record["drawn_from"] == report.source_hashes()
    assert len(record["figures"]) == 4 and all((RESULTS / "m2" / name).stat().st_size > 20_000 for name in record["figures"])


def test_results_from_another_machine_get_their_own_report(tmp_path, capsys):
    pytest.importorskip("matplotlib", reason='needs the "bench" extra')
    before = {p: p.read_bytes() for p in [*RESULTS.rglob("*"), ROOT / "README.md", ROOT / "docs/correctness.md"] if p.is_file()}
    for path in before:
        if path.is_relative_to(RESULTS) and path.suffix in {".json", ".jsonl"} or path.name.endswith("_predictions.csv"):
            target = tmp_path / path.relative_to(RESULTS)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(before[path])
    report.main(["--results", str(tmp_path)])
    page = (tmp_path / "tables.md").read_text(encoding="utf-8")
    assert all(f"## {name}\n" in page for name in report.TABLES) and "94.78%" in page
    assert (tmp_path / "m2/latency.png").exists() and (tmp_path / "m2/latency.csv").exists()
    assert {p: p.read_bytes() for p in before} == before  # the published files are left alone


def test_nothing_private_is_published():
    for path in [*RESULTS.rglob("*"), ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        if path.suffix in {".json", ".jsonl", ".csv", ".md"}:
            assert not PRIVATE.search(path.read_text(encoding="utf-8")), path.name


def test_no_dataset_text_is_published():
    for path in (RESULTS / "ag_news").iterdir():
        content = path.read_text(encoding="utf-8")
        if path.suffix == ".csv":
            assert re.fullmatch(r"row,prediction,margin\n(\d+,[0-3],\d+\.\d+\n)+", content)
        else:
            strings = json.dumps(json.loads(content)).split('"')[1::2]
            assert not [t for t in strings if len(t) > 64 or " " in t.strip() and len(t.split()) > 6], path.name

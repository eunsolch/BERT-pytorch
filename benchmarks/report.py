"""Tables and figures from the raw results. Nothing here contains a measured number.

    python -m benchmarks.report            # rewrites the figures, the CSV and the tables in README.md
    python -m benchmarks.report --results artifacts/my-mac --changes    # own measurements: tables.md and figures in that folder
    python -m benchmarks.report --check    # fails if README.md does not match the raw results

``--changes`` compares the predictions of the variants again and is needed after a new evaluation. It reads AG News.
The follow-up in docs/mixed_precision.md has its own tables and figures. They are made as soon as all files in the folder ``mixed`` exist.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from bert_pytorch.evaluate import compare_predictions

from . import mixed_rules, stats
from .run import PLANS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"
NAMES = {
    "pytorch": "PyTorch FP32", "onnx-fp32": "ONNX Runtime FP32", "onnx-int8": "ONNX Runtime INT8",
    "onnx-int8-linear": "ONNX Runtime INT8, float embeddings",
}
MAIN = list(NAMES)[:3]
# Checked for colour-blind readers. Two of them are light, so every line and bar is also labelled.
COLOURS = {"pytorch": "#257de0", "onnx-fp32": "#f47230", "onnx-int8": "#00b894", "onnx-int8-linear": "#00b894"}
MARKERS = {"pytorch": "o", "onnx-fp32": "s", "onnx-int8": "^"}
# The follow-up in docs/mixed_precision.md: a fourth model and a session of its own.
MIXED = mixed_rules.MIXED
FOUR = {**{v: NAMES[v] for v in MAIN}, MIXED: "INT8 with two FP32 layers"}
FOUR_COLOURS = {**{v: COLOURS[v] for v in MAIN}, MIXED: "#8e2f8f"}
FOUR_MARKERS = {**MARKERS, MIXED: "D"}
MIXED_FILES = (
    f"ag_news/{MIXED}.json", f"ag_news/{MIXED}_predictions.csv", "ag_news/changes.json", "onnx/operators.json",
    "m2/latency.jsonl", "m2/environment.json", "m2/memory.json",
)
CALM = 0.02  # largest slowdown of PyTorch against its median in the main session in a calm round
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


# --- Raw results ----------------------------------------------------------------------------


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load(results: Path = RESULTS) -> dict:
    def read(path):
        return json.loads((results / path).read_text(encoding="utf-8"))

    def column(name, key, kind):
        with (results / f"ag_news/{name}_predictions.csv").open(encoding="utf-8") as f:
            return [kind(r[key]) for r in csv.DictReader(f)]

    data = {
        "latency": read_lines(results / "m2/latency.jsonl"),
        "memory": read("m2/memory.json"),
        **{name: read(f"m2/{name}.json")["result"] for name in ("tokenization", "padding", "reference")},
        "environment": read("m2/environment.json"),
        "accuracy": {name: read(f"ag_news/{name}.json") for name in NAMES},
        "predictions": {name: column(name, "prediction", int) for name in NAMES},
        "margins": {name: column(name, "margin", float) for name in NAMES},
        "int8_error": read("onnx/int8_error.json"),
        "changes": read("ag_news/changes.json"),
        "parity": read("correctness/checkpoint_parity.json"),
    }
    missing = [f"mixed/{name}" for name in MIXED_FILES if not (results / "mixed" / name).exists()]
    if missing and (results / "mixed").exists():
        print(f"the follow-up is left out, missing: {', '.join(missing)}")
    return {**data, "mixed": None if missing else load_mixed(results / "mixed", data)}


def load_mixed(folder: Path, original: dict) -> dict:
    """The follow-up. Its speed and memory come from its own session, also for the three original models."""
    def read(path):
        return json.loads((folder / path).read_text(encoding="utf-8"))

    with (folder / f"ag_news/{MIXED}_predictions.csv").open(encoding="utf-8") as f:
        answers = list(csv.DictReader(f))
    own = {
        "accuracy": read(f"ag_news/{MIXED}.json"), "predictions": [int(r["prediction"]) for r in answers],
        "margins": [float(r["margin"]) for r in answers],
    }
    return {
        **{key: {**{v: original[key][v] for v in MAIN}, MIXED: value} for key, value in own.items()},
        "latency": read_lines(folder / "m2/latency.jsonl"), "memory": read("m2/memory.json"), "environment": read("m2/environment.json"),
        "operators": read("onnx/operators.json")[MIXED], "answers": read("ag_news/changes.json"), "main_latency": original["latency"],
    }


def memory_after(data: dict, variant: str, cell: str) -> float:
    return statistics.median(r["after_inference_mb"] for r in data["memory"]["runs"] if (r["variant"], r["cell"]) == (variant, cell))


# --- Tables ---------------------------------------------------------------------------------


def table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(r) + " |" for r in (header, ["---"] * len(header), *rows)])


def judged(entry: dict) -> str:
    return f"{entry['ratio']:.2f}x" + ("" if entry["verdict"] == "faster" else f" ({entry['verdict']})")


def latency_table(data: dict) -> str:
    cells = stats.cells(data["latency"])
    against_onnx = stats.compare(data["latency"], "onnx-fp32", "onnx-int8")
    against_torch = stats.compare(data["latency"], "pytorch", "onnx-int8")
    rows = [
        [str(b), str(n), *(f"{cells[v, b, n]['median_ms']:.1f} / {cells[v, b, n]['p95_ms']:.1f}" for v in MAIN),
         judged(against_onnx[b, n]), judged(against_torch[b, n])]
        for b, n in sorted(against_onnx)
    ]
    return table(["Batch", "Tokens", *(NAMES[v] for v in MAIN), "INT8 against ONNX FP32", "INT8 against PyTorch"], rows)


def overview_table(data: dict) -> str:
    cells = stats.cells(data["latency"])
    rows = []
    for v in MAIN:
        m = data["accuracy"][v]["metrics"]
        rows.append([
            NAMES[v], f"{cells[v, 1, 64]['median_ms']:.1f} ms", f"{cells[v, 8, 128]['sequences_per_second']:.0f}",
            f"{data['memory']['file_bytes'][v] / 1e6:.0f} MB", f"{memory_after(data, v, '1x128'):.0f} MB",
            f"{m['accuracy']:.2%}", f"{m['macro_f1']:.4f}",
        ])
    return table(["Variant", "One text of 64 tokens", "Texts per second, batch 8 of 128 tokens", "Model file", "Process memory", "Accuracy", "Macro F1"], rows)


def accuracy_table(data: dict) -> str:
    rows = []
    for v in NAMES:
        m = data["accuracy"][v]["metrics"]
        change = data["changes"].get(v)
        points = "" if change is None else "0" if change["interval_95_points"] is None else (
            f"{change['accuracy_change_points']:+.2f} ({change['interval_95_points'][0]:+.2f} to {change['interval_95_points'][1]:+.2f})"
        )
        rows.append([
            NAMES[v], f"{data['memory']['file_bytes'][v] / 1e6:.1f} MB", f"{m['correct']} of {m['total']}", f"{m['accuracy']:.2%}",
            *(f"{m[k]:.4f}" for k in ("macro_precision", "macro_recall", "macro_f1")),
            points, f"{change['changed']} ({change['right_to_wrong']} lost, {change['wrong_to_right']} gained)" if change else "",
        ])
    return table(["Variant", "File", "Correct", "Accuracy", "Macro precision", "Macro recall", "Macro F1", "Change in points (95% interval)", "Predictions changed"], rows)


def classes_table(data: dict) -> str:
    a, b = (data["accuracy"][v]["metrics"]["per_class"] for v in ("pytorch", "onnx-int8"))
    rows = [[c, *(f"{x[c][k]:.4f}" for k in ("precision", "recall", "f1") for x in (a, b))] for c in a]
    return table(["Class", "Precision FP32", "INT8", "Recall FP32", "INT8", "F1 FP32", "INT8"], rows)


def memory_table(data: dict, names: dict | None = None) -> str:
    names = names or {v: NAMES[v] for v in MAIN}
    runs = data["memory"]["runs"]

    def median(v, cell, key):
        return f"{statistics.median(r[key] for r in runs if (r['variant'], r['cell']) == (v, cell)):.0f} MB"

    rows = [[
        names[v], f"{data['memory']['file_bytes'][v] / 1e6:.0f} MB", median(v, "1x128", "after_loading_mb"),
        median(v, "1x128", "after_inference_mb"), median(v, "8x128", "after_inference_mb"), median(v, "1x128", "loading_peak_mb"),
    ] for v in names]
    return table(["Variant", "Model file", "After loading", "After one text of 128 tokens", "After eight", "Peak while loading"], rows)


def padding_table(data: dict) -> str:
    strategies = list(data["padding"][0]["strategies"])
    share = data["padding"][0]["strategies"]
    rows = [[
        s, f"{share[s]['padding_share']:.0%}", *(f"{d['strategies'][s]['texts_per_second']:.0f}" for d in data["padding"]),
        str(data["padding"][-1]["strategies"][s]["predictions_changed_against_single_texts"]),
    ] for s in strategies]
    return table(["Padding", "Share of padding", *(f"{NAMES[d['variant']]}, texts/s" for d in data["padding"]), "INT8 predictions that differ from single texts"], rows)


def margins_table(data: dict, names: dict = NAMES) -> str:
    """The margin is the distance between the two highest scores: how sure the model is."""
    rows = []
    for v in names:
        m = sorted(data["margins"][v])
        rows.append([names[v], *(f"{m[int(q * len(m))]:.2f}" for q in (0.05, 0.25, 0.5, 0.75)), f"{sum(x < 1 for x in m) / len(m):.1%}"])
    return table(["Variant", "5% of texts below", "25% below", "Median", "75% below", "Texts with a margin under 1"], rows)


def int8_error_table(data: dict) -> str:
    return table(["What is rounded to 8 bits", "Mean change of the scores"], [
        [name[0].upper() + name[1:], f"{value:.3f}"] for name, value in data["int8_error"]["mean_absolute_difference_from_fp32"].items()
    ])


def int8_layers_table(data: dict) -> str:
    rows = [
        [str(int(name.split(".")[2]) + 1), f"{r['largest']:.0f}", f"{r['median_of_99.9_percentile']:.1f}", f"{r['median_step']:.2f}",
         f"{r['median_share_rounded_to_zero']:.0%}", f"{r['difference_if_only_these_are_rounded']:.3f}"]
        for name, r in data["int8_error"]["inputs_of_the_second_feed_forward_layer"].items()
    ]
    return table(["Encoder layer", "Largest input", "99.9% of inputs below", "One INT8 step", "Inputs rounded to 0", "Mean change of the scores if only this input is rounded"], rows)


def parity_table(data: dict) -> str:
    names = {"ag_news_bert": "BERT-base", "bert_tiny": "BERT-Tiny"}
    stages = {"embeddings": "Embeddings", "hidden": "Any encoder layer", "pooled": "Pooled output", "class": "Class logits",
              "mlm": "MLM logits", "nsp": "NSP logits"}
    rows = []
    for stage, label in stages.items():
        row = [label]
        for run in data["parity"].values():
            found = [c["max_abs"] for s, cases in run["float32"].items() if s.split()[0] == stage for c in cases.values()]
            row.append(f"{max(found):.1e}" if found and max(found) else "0" if found else "no such head")
        rows.append([*row, f"{next(iter(data['parity'].values()))['limits_float32'][stage]:.0e}"])
    header = [f"{names[k.split(', ')[0]]}, {k.split(', ')[1]}" for k in data["parity"]]
    return table(["Stage", *header, "Limit"], rows)


def ratios_table(data: dict) -> str:
    """The lowest and highest ratio over the six rounds, on which the verdict rests."""
    pairs = {"INT8 against ONNX FP32": ("onnx-fp32", "onnx-int8"), "INT8 against PyTorch": ("pytorch", "onnx-int8"),
             "ONNX FP32 against PyTorch": ("pytorch", "onnx-fp32")}
    found = {name: stats.compare(data["latency"], *pair) for name, pair in pairs.items()}
    rows = [
        [str(b), str(n), *(f"{f[b, n]['lowest']:.2f} to {f[b, n]['highest']:.2f}, {f[b, n]['verdict']}" for f in found.values())]
        for b, n in sorted(next(iter(found.values())))
    ]
    return table(["Batch", "Tokens", *found], rows)


def rejected_table(data: dict) -> str:
    rows = []
    for v in MAIN:
        mine = [r for r in data["latency"] if r["variant"] == v]
        reasons = Counter(p for r in mine if not r["accepted"] for p in r["problems"])
        rows.append([NAMES[v], str(sum(r["accepted"] for r in mine)), str(sum(not r["accepted"] for r in mine)),
                     "; ".join(f"{reason} ({n})" for reason, n in reasons.most_common()) or "none"])
    return table(["Variant", "Measurements used", "Rejected", "Reasons"], rows)


TABLES = {
    "overview": overview_table, "latency": latency_table, "accuracy": accuracy_table, "classes": classes_table,
    "memory": memory_table, "padding": padding_table, "parity": parity_table,
    "margins": margins_table, "int8_error": int8_error_table, "int8_layers": int8_layers_table,
    "ratios": ratios_table, "rejected": rejected_table,
}


# --- Tables of the follow-up. They take load()["mixed"]. ---


def points(change: dict) -> str:
    if change["interval_95_points"] is None:
        return "no answer changed"
    low, high = change["interval_95_points"]
    return f"{change['accuracy_change_points']:+.2f} points ({low:+.2f} to {high:+.2f})"


def calm_rounds(mixed: dict) -> list[int]:
    """Rounds in which PyTorch was about as fast in every setting as in the main session."""
    main, medians = stats.cells(mixed["main_latency"]), {}
    for r in mixed["latency"]:
        if r["accepted"] and r["variant"] == "pytorch":
            before = main["pytorch", r["batch"], r["length"]]["median_ms"]
            medians.setdefault(r["round"], []).append(statistics.median(r["samples_ms"]) / before - 1)
    return sorted(number for number, slower in medians.items() if max(slower) <= CALM)


def slow_rounds_note(mixed: dict) -> str:
    slow = [str(number + 1) for number in range(len(PLANS["mixed"].orders)) if number not in calm_rounds(mixed)]
    if not slow:
        return ""
    which = "all rounds" if len(slow) == len(PLANS["mixed"].orders) else f"rounds {', '.join(slow[:-1])} and {slow[-1]}" if len(slow) > 1 else f"round {slow[0]}"
    return f"In {which}, PyTorch was more than {CALM:.0%} slower in some settings than in the main session."


def mixed_answer_table(mixed: dict) -> str:
    accuracy, speed = mixed_rules.judge_accuracy(mixed["answers"]), mixed_rules.judge_speed(mixed["latency"])
    int8, fp32, settings = mixed["answers"]["against_int8"], mixed["answers"]["against_fp32"], speed["settings"].values()
    onnx = [r["ratio"] for r in stats.compare(mixed["latency"], "onnx-fp32", MIXED).values()]
    against_torch = Counter(s["against_pytorch"] for s in settings)
    return table(["Question", "Measured", "Answer by the rules"], [
        ["Does accuracy improve over INT8?", points(int8), "no" if accuracy["verdict"] == "not recovered" else "yes"],
        ["Is it recovered?", f"{points(fp32)} against FP32; the interval must stay above -{mixed_rules.MARGIN}", f"**{accuracy['verdict']}**"],
        ["Is it still worse than FP32?", f"{fp32['right_to_wrong']} answers lost, {fp32['wrong_to_right']} gained, p = {fp32['sign_test_p']:.2f}",
         "yes" if accuracy["worse_than_fp32"] else "not shown"],
        ["Is speed kept?", f"{min(onnx):.1f} to {max(onnx):.1f} times faster than ONNX FP32; {min(s['times_int8'] for s in settings):.2f} to "
         f"{max(s['times_int8'] for s in settings):.2f} times the time of INT8, at most {mixed_rules.SLOWDOWN} allowed", f"**{'yes' if speed['kept'] else 'no'}**, in {sum(s['kept'] for s in settings)} of 6 settings"],
        ["Overall", f"Accuracy {accuracy['verdict']}, speed {'kept' if speed['kept'] else 'not kept'}", f"**{mixed_rules.overall(accuracy, speed)}**"],
        ["Against PyTorch", f"PyTorch time / mixed time: {min(s['pytorch_over_mixed'] for s in settings):.2f} to {max(s['pytorch_over_mixed'] for s in settings):.2f}",
         "; ".join(f"{verdict} in {n} of 6 settings" for verdict, n in against_torch.most_common())],
    ])


def mixed_overview_table(mixed: dict) -> str:
    cells, rows = stats.cells(mixed["latency"]), []
    for v, name in FOUR.items():
        m = mixed["accuracy"][v]["metrics"]
        rows.append([
            name, f"{m['correct']:,}", f"{m['accuracy']:.2%}", f"{m['macro_f1']:.4f}", f"{mixed['memory']['file_bytes'][v] / 1e6:.0f} MB",
            f"{memory_after(mixed, v, '1x128'):.0f} MB", f"{cells[v, 1, 64]['median_ms']:.1f} ms", f"{cells[v, 8, 128]['median_ms']:.0f} ms",
        ])
    return table(["Model", "Right answers of 7,600", "Accuracy", "Macro F1", "Model file", "Process memory", "One text of 64 tokens", "Eight texts of 128 tokens"], rows)


def mixed_answers_table(mixed: dict) -> str:
    a, int8 = mixed["answers"], mixed["accuracy"]["onnx-int8"]["metrics"]
    return table(["Group of texts", "Number", "With two FP32 layers"], [
        ["FP32 right, INT8 wrong", str(a["lost_by_int8"]), f"{a['of_these_right_again']} right again"],
        ["FP32 wrong, INT8 right", str(a["gained_by_int8"]), f"{a['of_these_still_right']} still right"],
        ["Both right", f"{int8['correct'] - a['gained_by_int8']:,}", f"{a['new_errors']} new errors"],
        ["Both wrong", str(int8["total"] - int8["correct"] - a["lost_by_int8"]), f"{a['newly_right']} newly right"],
        ["**Net difference between FP32 and INT8**", f"**{a['net_errors_of_int8']}**", f"**{a['net_errors_recovered']} recovered**"],
    ])


def mixed_classes_table(mixed: dict) -> str:
    models = ("pytorch", "onnx-int8", MIXED)
    per_class = [mixed["accuracy"][v]["metrics"]["per_class"] for v in models]
    header = [f"{key} {name}" if i == 0 else name for key in ("Precision", "Recall", "F1") for i, name in enumerate(("FP32", "INT8", "mixed"))]
    return table(["Class", *header], [[c, *(f"{x[c][k]:.4f}" for k in ("precision", "recall", "f1") for x in per_class)] for c in per_class[0]])


def mixed_latency_table(mixed: dict) -> str:
    cells = stats.cells(mixed["latency"])
    return table(["Batch", "Tokens", *FOUR.values()], [
        [str(b), str(n), *(f"{cells[v, b, n]['median_ms']:.1f} / {cells[v, b, n]['p95_ms']:.1f}" for v in FOUR)] for b, n in PLANS["mixed"].cells])


def mixed_ratios_table(mixed: dict) -> str:
    pairs = {"Mixed time / INT8 time": (MIXED, "onnx-int8"), "ONNX FP32 time / mixed time": ("onnx-fp32", MIXED), "PyTorch time / mixed time": ("pytorch", MIXED)}
    found = [stats.compare(mixed["latency"], *pair) for pair in pairs.values()]
    return table(["Batch", "Tokens", *pairs], [
        [str(b), str(n), *(f"{f[b, n]['ratio']:.2f} ({f[b, n]['lowest']:.2f} to {f[b, n]['highest']:.2f})" for f in found)] for b, n in PLANS["mixed"].cells])


def mixed_expected_table(mixed: dict) -> str:
    before, found = mixed_rules.expected(mixed["main_latency"]), mixed_rules.judge_speed(mixed["latency"])["settings"]
    return table(["Batch", "Tokens", "Slower than INT8: expected", "measured", "PyTorch time / mixed time: expected", "measured"], [
        [*cell.split("x"), f"{100 * (e['times_int8'] - 1):.0f}%", f"{100 * (found[cell]['times_int8'] - 1):.0f}%",
         f"{e['pytorch_over_mixed']:.2f}x", f"{found[cell]['pytorch_over_mixed']:.2f}x"] for cell, e in before.items()])


def mixed_sessions_table(mixed: dict) -> str:
    """The same models in both sessions, and what is left of the lead over PyTorch in the calm rounds."""
    new, old = stats.cells(mixed["latency"]), stats.cells(mixed["main_latency"])
    calm = set(calm_rounds(mixed))
    quiet = stats.compare([r for r in mixed["latency"] if r["round"] in calm], "pytorch", MIXED) if calm else {}
    every = stats.compare(mixed["latency"], "pytorch", MIXED)
    return table(["Batch", "Tokens", *(f"{FOUR[v]}, time against the main session" for v in MAIN), "PyTorch time / mixed time, all rounds", "calm rounds only"], [
        [str(b), str(n), *(f"{100 * (new[v, b, n]['median_ms'] / old[v, b, n]['median_ms'] - 1):+.1f}%".replace("-0.0", "+0.0") for v in MAIN), f"{every[b, n]['ratio']:.2f}x",
         f"{quiet[b, n]['ratio']:.2f}x" if quiet else "none"] for b, n in PLANS["mixed"].cells])


def mixed_rejected_table(mixed: dict) -> str:
    """Like the table above, with the shares of CPU time on performance cores as one range."""
    share, rows = re.compile(r"(\d+)% of the CPU time on performance cores"), []
    for v, name in FOUR.items():
        mine = [r for r in mixed["latency"] if r["variant"] == v]
        reasons = [p for r in mine if not r["accepted"] for p in r["problems"]]
        shares = [int(m[1]) for m in map(share.fullmatch, reasons) if m]
        texts = [f"{min(shares)} to {max(shares)}% of the CPU time on performance cores, at least 90% needed ({len(shares)})"] if shares else []
        texts += [f"{reason} ({n})" for reason, n in Counter(r for r in reasons if not share.fullmatch(r)).items()]
        rows.append([name, str(sum(r["accepted"] for r in mine)), str(sum(not r["accepted"] for r in mine)), "; ".join(texts) or "none"])
    return table(["Model", "Measurements used", "Rejected and repeated", "Reasons"], rows)


MIXED_TABLES = {
    "mixed_answer": mixed_answer_table, "mixed_overview": mixed_overview_table, "mixed_answers": mixed_answers_table,
    "mixed_classes": mixed_classes_table, "mixed_margins": lambda mixed: margins_table(mixed, FOUR), "mixed_latency": mixed_latency_table,
    "mixed_ratios": mixed_ratios_table, "mixed_expected": mixed_expected_table, "mixed_sessions": mixed_sessions_table,
    "mixed_memory": lambda mixed: memory_table(mixed, FOUR), "mixed_rejected": mixed_rejected_table,
}


def fill_tables(text: str, data: dict) -> str:
    """Replace what stands between ``<!-- name -->`` and ``<!-- end -->``."""
    def replace(match):
        if match[1] not in {**TABLES, **MIXED_TABLES}:
            raise ValueError(f"unknown table {match[1]!r}")
        content = TABLES[match[1]](data) if match[1] in TABLES else MIXED_TABLES[match[1]](data["mixed"])
        return f"<!-- {match[1]} -->\n{content}\n<!-- end -->"

    return re.sub(r"<!-- (?!end -->)(\w+) -->\n.*?<!-- end -->", replace, text, flags=re.S)


# --- Figures --------------------------------------------------------------------------------


def _style(ax, *, grid="y"):
    ax.grid(True, axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(GRID)


def _save(fig, title, note, path):
    fig.suptitle(title, fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.supxlabel(note, fontsize=7.5, color=MUTED, x=0.01, ha="left")
    fig.savefig(path, dpi=160)


def draw(data: dict, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env, cells = data["environment"]["environment"], stats.cells(data["latency"])
    machine = f"{env['processor']}, {env['memory_gb']} GB, {data['environment']['settings']['threads']} threads"
    note = f"BERT-base, AG News classifier. {machine}. PyTorch {env['packages']['torch']}, ONNX Runtime {env['packages']['onnxruntime']}."
    lengths, sizes = sorted({k[2] for k in cells}), sorted({k[1] for k in cells})
    written = []

    def new(columns, width, height):
        return plt.subplots(1, columns, figsize=(width, height), layout="constrained", facecolor="white", squeeze=False)

    fig, axes = new(len(sizes), 10.4, 3.9)
    for ax, batch in zip(axes[0], sizes):
        _style(ax)
        ends = []
        for v in MAIN:
            c = [cells[v, batch, n] for n in lengths]
            y = [x["median_ms"] for x in c]
            errors = [[x["median_ms"] - x["p25_ms"] for x in c], [x["p75_ms"] - x["median_ms"] for x in c]]
            ax.errorbar(lengths, y, yerr=errors, color=COLOURS[v], marker=MARKERS[v], markersize=6, linewidth=2, capsize=2,
                        elinewidth=1, markeredgecolor="white", markeredgewidth=0.8, label=NAMES[v])
            ends.append((y[-1], v))
        top = max(ends)[0]
        ax.set_ylim(0, top * 1.12)
        previous = None
        for value, _ in sorted(ends):  # keep the labels apart
            at = value if previous is None else max(value, previous + 0.075 * top)
            ax.annotate(f"{value:.0f}", (lengths[-1], value), xytext=(9, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=INK) if at == value else ax.text(lengths[-1] * 1.07, at, f"{value:.0f}", va="center", fontsize=8.5, color=INK)
            previous = at
        ax.set_xscale("log", base=2)
        ax.set_xlim(lengths[0] / 1.15, lengths[-1] * 1.4)
        ax.set_xticks(lengths, [str(n) for n in lengths])
        ax.minorticks_off()
        ax.set_title(f"Batch size {batch}", fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("Tokens per sequence", fontsize=8.5, color=MUTED)
    axes[0][0].set_ylabel("Median latency (ms)", fontsize=8.5, color=MUTED)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside upper right", ncols=3, frameon=False, fontsize=9, labelcolor=INK)
    _save(fig, "Latency by sequence length", note + " Bars: middle half of 60 samples.", out / "latency.png")
    written.append(out / "latency.png")

    fig, axes = new(1, 7.6, 3.6)
    ax = axes[0][0]
    _style(ax)
    for i, v in enumerate(MAIN):
        values = [cells[v, b, 128]["sequences_per_second"] for b in sizes]
        bars = ax.bar([x + (i - 1) * 0.27 for x in range(len(sizes))], values, 0.25, color=COLOURS[v], label=NAMES[v])
        ax.bar_label(bars, [f"{x:.0f}" for x in values], fontsize=8.5, color=INK, padding=2)
    ax.set_xticks(range(len(sizes)), [f"Batch size {b}" for b in sizes])
    ax.set_ylabel("Sequences per second", fontsize=8.5, color=MUTED)
    ax.margins(y=0.12)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper right", ncols=3, frameon=False, fontsize=9, labelcolor=INK)
    _save(fig, "Throughput, 128 tokens", note, out / "throughput.png")
    written.append(out / "throughput.png")

    fig, axes = new(3, 10.4, 3.1)
    for ax, title, values, unit in (
        (axes[0][0], "Model file", [data["memory"]["file_bytes"][v] / 1e6 for v in MAIN], "MB"),
        (axes[0][1], "Process memory after one text", [memory_after(data, v, "1x128") for v in MAIN], "MB"),
    ):
        _style(ax, grid="x")
        bars = ax.barh(range(3), values, 0.6, color=[COLOURS[v] for v in MAIN])
        ax.bar_label(bars, [f"{x:.0f} {unit}" for x in values], fontsize=8.5, color=INK, padding=3)
        ax.set_yticks(range(3), [NAMES[v] for v in MAIN] if ax is axes[0][0] else [""] * 3)  # same order in every panel
        ax.invert_yaxis()
        ax.margins(x=0.2)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    ax = axes[0][2]
    _style(ax, grid="x")
    for i, v in enumerate(MAIN):
        m = data["accuracy"][v]["metrics"]
        p = m["accuracy"]
        half = 1.96 * (p * (1 - p) / m["total"]) ** 0.5
        ax.errorbar(100 * p, i - 0.13, xerr=100 * half, color=COLOURS[v], marker="o", markersize=7, capsize=3, elinewidth=1.5)
        ax.plot(100 * m["macro_f1"], i + 0.17, color=COLOURS[v], marker="D", markersize=6, markerfacecolor="white", linestyle="none")
        ax.annotate(f"{100 * p:.2f}%", (100 * p, i - 0.13), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(3), [""] * 3)
    ax.set_ylim(2.55, -0.6)
    ax.set_title("Accuracy and macro F1, %", fontsize=9.5, color=INK, loc="left")
    _save(fig, "What INT8 saves and what it costs", note + " ● accuracy on 7,600 texts with 95% interval, ◇ macro F1.", out / "size_memory_accuracy.png")
    written.append(out / "size_memory_accuracy.png")

    fig, axes = new(2, 8.8, 4.1)
    for ax, v in zip(axes[0], ("pytorch", "onnx-int8")):
        m = data["accuracy"][v]["metrics"]
        classes, matrix = list(m["per_class"]), m["confusion"]
        largest_error = max(x for i, row in enumerate(matrix) for j, x in enumerate(row) if i != j)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):  # the errors are what differs, so they get the shading
                shade = plt.cm.Blues(0.08 + 0.55 * value / largest_error) if i != j else "#f3f3f3"
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, color=shade))
                ax.text(j, i, str(value), ha="center", va="center", fontsize=10, color=INK, fontweight="bold" if i == j else None)
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(3.5, -0.5)
        ax.set_aspect("equal")
        ax.set_xticks(range(4), classes)
        ax.set_yticks(range(4), classes)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("Predicted", fontsize=8.5, color=MUTED)
        ax.set_title(f"{NAMES[v]}: {m['correct']} of {m['total']} correct", fontsize=9.5, color=INK, loc="left")
    axes[0][0].set_ylabel("True class", fontsize=8.5, color=MUTED)
    _save(fig, "Confusion matrices, AG News test set", "Errors are shaded by their number; correct answers are on the grey diagonal.", out / "confusion.png")
    written.append(out / "confusion.png")
    plt.close("all")
    return written


def draw_mixed(mixed: dict, out: Path) -> list[Path]:
    """The follow-up: what the two layers bring and cost, and the speed against PyTorch with its spread."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names, cells, main = list(FOUR), stats.cells(mixed["latency"]), stats.cells(mixed["main_latency"])
    environment = mixed["environment"]["environment"]
    note = f"Exploratory: the two layers were chosen after results on this test set. {environment['processor']}, {environment['memory_gb']} GB, 4 threads."

    fig, axes = plt.subplots(1, 4, figsize=(11.6, 3.3), layout="constrained", facecolor="white")
    ax = axes[0]
    _style(ax, grid="x")
    for i, v in enumerate(names):
        m = mixed["accuracy"][v]["metrics"]
        p = m["accuracy"]
        half = 1.96 * (p * (1 - p) / m["total"]) ** 0.5
        ax.errorbar(100 * p, i - 0.1, xerr=100 * half, color=FOUR_COLOURS[v], marker="o", markersize=7, capsize=3, elinewidth=1.5)
        ax.plot(100 * m["macro_f1"], i + 0.2, color=FOUR_COLOURS[v], marker="D", markersize=5.5, markerfacecolor="white", linestyle="none")
        ax.annotate(f"{100 * p:.2f}%", (100 * p, i - 0.1), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(4), [FOUR[v] for v in names])
    ax.set_ylim(3.55, -0.6)
    ax.set_title("Accuracy and macro F1, %", fontsize=9.5, color=INK, loc="left")
    for ax, title, values, unit in (
        (axes[1], "Model file", [mixed["memory"]["file_bytes"][v] / 1e6 for v in names], "MB"),
        (axes[2], "Process memory after one text", [memory_after(mixed, v, "1x128") for v in names], "MB"),
        (axes[3], "Eight texts of 128 tokens", [cells[v, 8, 128]["median_ms"] for v in names], "ms"),
    ):
        _style(ax, grid="x")
        bars = ax.barh(range(4), values, 0.6, color=[FOUR_COLOURS[v] for v in names])
        ax.bar_label(bars, [f"{x:.0f} {unit}" for x in values], fontsize=8.5, color=INK, padding=3)
        ax.set_yticks(range(4), [""] * 4)  # same order in every panel
        ax.set_ylim(3.55, -0.6)
        ax.margins(x=0.3)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    now, before = (c["pytorch", 8, 128]["median_ms"] for c in (cells, main))
    note += " ● accuracy on 7,600 texts with 95% interval, ◇ macro F1.\nTimes: median of 80 samples."
    if now > (1 + CALM) * before:
        note += f" PyTorch was slower here than in the main session ({now:.0f} against {before:.0f} ms)."
    _save(fig, "What two layers in FP32 bring and cost", note, out / "tradeoff.png")

    fig, ax = plt.subplots(figsize=(8.6, 4.7), layout="constrained", facecolor="white")
    _style(ax, grid="x")
    settings, shown, seen = PLANS["mixed"].cells, ("onnx-int8", MIXED, "onnx-fp32"), []
    for i, v in enumerate(shown):
        found = stats.compare(mixed["latency"], "pytorch", v)
        for row, cell in enumerate(settings):
            r, at = found[cell], row + (i - 1) * 0.25
            seen += [r["lowest"], r["highest"]]
            ax.errorbar(r["ratio"], at, xerr=[[r["ratio"] - r["lowest"]], [r["highest"] - r["ratio"]]], color=FOUR_COLOURS[v], marker=FOUR_MARKERS[v],
                        markersize=6.5, capsize=2.5, elinewidth=1.4, markeredgecolor="white", markeredgewidth=0.7, label=FOUR[v] if row == 0 else None, linestyle="none")
            ax.annotate(f"{r['ratio']:.2f}", (r["highest"], at), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.axvline(1, color=INK, linewidth=1)
    ax.set_yticks(range(len(settings)), [f"{'One text' if b == 1 else 'Eight texts'}, {n} tokens" for b, n in settings])
    ax.set_ylim(len(settings) - 0.4, -0.6)
    ax.set_xlim(min(0.2, 0.9 * min(seen)), max(2.6, 1.1 * max(seen)))
    ax.set_xlabel("PyTorch time divided by the time of the model. Right of the line: faster than PyTorch", fontsize=8.5, color=MUTED)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper right", ncols=3, frameon=False, fontsize=9, labelcolor=INK)
    _save(fig, "Speed against PyTorch FP32", f"Median of eight rounds; bars: lowest to highest round.\n{slow_rounds_note(mixed)}".rstrip(), out / "speed.png")
    plt.close("all")
    return [out / "tradeoff.png", out / "speed.png"]


def write_csv(data: dict, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = None
        for (variant, batch, length), s in sorted(stats.cells(data["latency"]).items()):
            row = {"variant": variant, "batch": batch, "length": length, **{k: round(x, 4) for k, x in s.items()}}
            writer = writer or csv.DictWriter(f, row)
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)


def source_hashes(results: Path = RESULTS) -> dict[str, str]:
    """The raw files that the figures are drawn from. Stored next to them, so that a test can tell if they are old."""
    files = ["m2/latency.jsonl", "m2/memory.json", "m2/environment.json", *(f"ag_news/{name}.json" for name in NAMES)]
    return {f: hashlib.sha256((results / f).read_bytes()).hexdigest() for f in files}


def mixed_source_hashes(results: Path = RESULTS) -> dict[str, str]:
    files = [*(f"mixed/m2/{name}" for name in ("latency.jsonl", "memory.json", "environment.json")), f"mixed/ag_news/{MIXED}.json",
             "m2/latency.jsonl", *(f"ag_news/{name}.json" for name in MAIN)]
    return {f: hashlib.sha256((results / f).read_bytes()).hexdigest() for f in files}


def write_mixed(data: dict, results: Path) -> list[Path]:
    folder = results / "mixed/m2"
    write_csv(data["mixed"], folder / "latency.csv")
    drawn = draw_mixed(data["mixed"], folder)
    record = {"figures": [p.name for p in drawn], "drawn_from": mixed_source_hashes(results)}
    (folder / "figures.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return drawn


def write_changes(labels: list[int], results: Path = RESULTS) -> None:
    """Paired comparison of the predictions. Needs the labels, which are not stored here."""
    found = {}
    for name in NAMES:
        with (results / f"ag_news/{name}_predictions.csv").open(encoding="utf-8") as f:
            found[name] = [int(r["prediction"]) for r in csv.DictReader(f)]
    changes = {name: compare_predictions(labels, found["pytorch"], found[name]) for name in list(NAMES)[1:]}
    (results / "ag_news/changes.json").write_text(json.dumps(changes, indent=2) + "\n", encoding="utf-8")
    own = results / f"mixed/ag_news/{MIXED}_predictions.csv"
    if own.exists():
        with own.open(encoding="utf-8") as f:
            predictions = [int(r["prediction"]) for r in csv.DictReader(f)]
        answers = mixed_rules.compare_answers(labels, found["onnx-fp32"], found["onnx-int8"], predictions)
        (results / "mixed/ag_news/changes.json").write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--changes", action="store_true")
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    if args.changes:
        from bert_pytorch.data.ag_news import load_test

        write_changes(load_test()[1], args.results)
    pages = [ROOT / "README.md", ROOT / "docs/results/README.md", ROOT / "docs/correctness.md", ROOT / "docs/mixed_precision.md"]
    data = load(args.results)
    if args.results.resolve() != RESULTS:
        made = [(name, make(data)) for name, make in TABLES.items()]
        if data["mixed"]:
            made += [(name, make(data["mixed"])) for name, make in MIXED_TABLES.items()]
            write_mixed(data, args.results)
        page = "\n".join(f"## {name}\n\n{content}\n" for name, content in made)
        (args.results / "tables.md").write_text(page, encoding="utf-8")
        write_csv(data, args.results / "m2/latency.csv")
        draw(data, args.results / "m2")
        print(f"wrote {args.results}/tables.md and the figures")
        return
    for page in pages:
        current = page.read_text(encoding="utf-8")
        expected = fill_tables(current, data)
        if args.check and current != expected:
            raise SystemExit(f"{page.relative_to(ROOT)} does not match the raw results; run: python -m benchmarks.report")
        page.write_text(expected, encoding="utf-8")
    if not args.check:
        write_csv(data, RESULTS / "m2/latency.csv")
        drawn = draw(data, RESULTS / "m2")
        record = {"figures": [p.name for p in drawn], "drawn_from": source_hashes()}
        (RESULTS / "m2/figures.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        for path in [*drawn, *write_mixed(data, RESULTS)]:
            print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

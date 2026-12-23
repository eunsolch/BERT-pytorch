"""The README's examples run as printed, and the published accuracy follows from the dataset's own labels.

Needs AG News, the checkpoint, and the files made by ``python -m bert_pytorch.models``.
"""
import json
import re
import shutil
from pathlib import Path

import pytest

from benchmarks import report
from bert_pytorch.data.ag_news import load_test
from bert_pytorch.models import artifact

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), flags=re.S)


@pytest.mark.skipif(not all(artifact(name).exists() for name in ("onnx-fp32", "onnx-int8")), reason="run python -m bert_pytorch.models first")
@pytest.mark.parametrize("number", range(len(EXAMPLES)))
def test_readme_examples_print_what_they_say(number, capsys):
    exec(compile(EXAMPLES[number], f"README example {number + 1}", "exec"), {})
    promised = re.findall(r"^# (.+)$", EXAMPLES[number], flags=re.M)
    assert promised and capsys.readouterr().out.splitlines() == promised


def test_published_accuracy_follows_from_the_labels(tmp_path):
    labels, published = load_test()[1], report.RESULTS / "ag_news"
    shutil.copytree(published, tmp_path / "ag_news")
    (tmp_path / "ag_news/changes.json").unlink()
    report.write_changes(labels, tmp_path)
    assert json.loads((tmp_path / "ag_news/changes.json").read_text()) == json.loads((published / "changes.json").read_text())
    data = report.load()
    for name in report.NAMES:
        confusion = [[0] * 4 for _ in range(4)]
        for label, prediction in zip(labels, data["predictions"][name]):
            confusion[label][prediction] += 1
        assert confusion == data["accuracy"][name]["metrics"]["confusion"], name

"""Real pretrained weights against Hugging Face's BERT. Downloads about 460 MB once.

    pytest tests/external

The largest differences are written to ``$BERT_PARITY_REPORT`` if that is set.
"""
import json
import os

import pytest
import torch
import transformers

from bert_pytorch import hub
from bert_pytorch.interop import load_checkpoint
from bert_pytorch.model import BertForPreTraining, BertForSequenceClassification
from tests.inputs import make_batch, pad_right
from tests.test_parity import stages
from tests.tolerances import CHECKPOINT_FLOAT32, CHECKPOINT_FLOAT64

CASES = {
    "ag_news_bert": (hub.AG_NEWS_BERT, BertForSequenceClassification, transformers.BertForSequenceClassification),
    "bert_tiny": (hub.BERT_TINY, BertForPreTraining, transformers.BertForPreTraining),
}


def batches(config):
    return {
        "3 x 40, padded to 48": pad_right(*make_batch(config, 3, 40), 48),
        "1 x 1": make_batch(config, 1, 1),
        "2 x 512": make_batch(config, 2, 512),
    }


def limit(stage):
    return CHECKPOINT_FLOAT32[stage.split()[0]]


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@pytest.mark.parametrize("name", CASES)
def test_real_weights_give_the_reference_outputs(name, attention, monkeypatch):
    source, ours_cls, theirs_cls = CASES[name]
    folder = hub.fetch(source)
    ours = load_checkpoint(ours_cls, folder)
    theirs = theirs_cls.from_pretrained(folder, attn_implementation=attention, use_kernels=False).eval()
    monkeypatch.setitem(stages.__globals__["HF_CONFIG"], "num_hidden_layers", ours.config.num_hidden_layers)
    assert sum(p.numel() for p in ours.parameters()) == sum(p.numel() for p in theirs.parameters())

    report, exceeded = {}, []
    for case, batch in batches(ours.config).items():
        for stage, (a, b) in stages(ours, theirs, batch).items():
            absolute = (a - b).abs().max().item()
            relative = ((a - b).norm() / b.norm()).item()
            report.setdefault(stage, {})[case] = {"max_abs": absolute, "relative": relative, "largest_value": b.abs().max().item()}
            if absolute > limit(stage):
                exceeded.append((case, stage, absolute))
    in_float64 = {}
    if exceeded:  # rounding, or a real difference?
        ours, theirs = ours.double(), theirs.double()
        for case in {case for case, _, _ in exceeded}:
            for stage, (a, b) in stages(ours, theirs, batches(ours.config)[case]).items():
                in_float64[f"{case}: {stage}"] = (a - b).abs().max().item()

    if path := os.environ.get("BERT_PARITY_REPORT"):
        found = json.loads(open(path).read()) if os.path.exists(path) else {}
        found[f"{name}, {attention}"] = {
            "checkpoint": source.repo, "revision": source.revision, "sha256": source.files["model.safetensors"],
            "reference": f"transformers {transformers.__version__}, {attention} attention", "torch": torch.__version__,
            "config": ours.config.to_dict(), "limits_float32": CHECKPOINT_FLOAT32, "limit_float64": CHECKPOINT_FLOAT64,
            "float32": report, "exceeded_float32": exceeded, "float64": in_float64,
        }
        with open(path, "w") as f:
            f.write(json.dumps(found, indent=2) + "\n")
    assert all(d <= CHECKPOINT_FLOAT64 for d in in_float64.values()), in_float64

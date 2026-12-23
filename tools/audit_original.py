"""Run the original code of this repository and print what docs/audit.md says about it.

    python tools/audit_original.py

It reads commit 5d7865a from Git history (a full clone is needed), executes the original
``model.py``, ``config.py`` and dataset class in memory, and downloads nothing.
"""
from __future__ import annotations

import ast
import builtins
import subprocess
from pathlib import Path

import torch
from torch import nn

COMMIT = "5d7865aa90d47ddb7c137efb5e2b64028ba9e005"
ROOT = Path(__file__).resolve().parents[1]


def source(name: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), "show", f"{COMMIT}:{name}"], check=True, capture_output=True, text=True).stdout


class WordTokenizer:
    """Behaves like BertTokenizer where it matters: it adds [CLS] and [SEP], and max_length includes them."""

    cls_token_id, sep_token_id, pad_token_id, mask_token_id, vocab_size = 1, 2, 0, 3, 1000

    def __call__(self, text, truncation, max_length, return_attention_mask):
        words = [10 + sum(map(ord, w)) % 900 for w in text.split()]
        return {"input_ids": [1, *words[: max_length - 2], 2]}


def undefined_names(code: str) -> list[str]:
    tree, known = ast.parse(code), set(dir(builtins))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            known |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            known.add(node.name)
        elif isinstance(node, ast.arg):
            known.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            known.add(node.id)
    return sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - known)


def main() -> None:
    old: dict = {}
    exec(source("model.py"), old)
    exec(source("configs/config.py"), old)
    config = old["BERTConfig"]()
    config.vocab_size, config.d_model, config.num_attention_heads, config.num_hidden_layers = 1000, 64, 4, 2
    config.intermediate_size = 128
    torch.manual_seed(0)
    model = old["PreTrainedModel"](config).eval()
    ids = torch.randint(5, 1000, (1, 10))
    zeros = torch.zeros(1, 6, dtype=torch.long)

    def report(topic, value):
        print(f"{topic:<48}{value}")

    with torch.no_grad():
        plain = model.bert(ids, torch.zeros_like(ids))[0]
        padded = model.bert(torch.cat([ids, zeros], 1), torch.zeros(1, 16, dtype=torch.long))[0][:, :10]
    report("padding changes real tokens by up to", f"{(plain - padded).abs().max():.3f} (values up to {plain.abs().max():.2f})")
    report("encoder activation", {type(m).__name__ for m in model.bert.encoder.modules() if "LU" in type(m).__name__})
    report("LayerNorm eps", {m.eps for m in model.modules() if isinstance(m, nn.LayerNorm)})
    ffn = old["FeedForward"](768, 12, 3072, 0.1)
    report("linear start values at width 768, std", f"{ffn.linear1.weight.std():.4f} and {ffn.linear2.weight.std():.4f}, BERT uses 0.02")
    report("vocabulary-sized biases in the MLM head", [n for n, p in model.mlm.named_parameters() if p.shape == (1000,)])

    given = ids.clone()
    returned, _ = old["mask_tokens"](given, 3, 1000, 1.0)
    report("mask_tokens changes its argument", returned is given and not torch.equal(given, ids))
    if torch.backends.mps.is_available():
        special = torch.zeros_like(ids, dtype=torch.bool).to("mps")
        for name, mask in (("without a special-token mask", None), ("with a special-token mask", special)):
            try:
                old["mask_tokens"](ids.clone().to("mps"), 3, 1000, 0.15, mask)
                report(f"mask_tokens on the Apple GPU, {name}", "works")
            except RuntimeError as exc:
                report(f"mask_tokens on the Apple GPU, {name}", f"fails: {str(exc)[:60]}")
    none_selected = torch.full((16,), -100)
    report("MLM loss when no token is selected", nn.CrossEntropyLoss(ignore_index=-100)(torch.randn(16, 1000), none_selected).item())

    data = {"torch": torch, "mask_tokens": old["mask_tokens"], "load_dataset": lambda *a, **k: {"text": ["word " * 400]}}
    code = source("pretraining_dataset.py").replace("from datasets import load_dataset\n", "")
    exec(code, data)
    dataset = data["WikiTextDataset"](WordTokenizer(), seq_len=128, mlm_prob=0.99)
    stored = dataset.examples[0]
    report("tokens for seq_len=128, first and last two", f"{len(stored)}, {stored[:2]} and {stored[-2:]} (1 is [CLS], 2 is [SEP])")
    items = [dataset[0] for _ in range(2000)]
    rate = sum((labels != -100).sum().item() for _, _, labels, _ in items) / (2000 * 124)
    report("share of tokens selected with mlm_prob=0.99", f"{rate:.3f}")
    report("NSP labels of one unchanged item, 2000 reads", f"{sum(i[3] for i in items)} times 1, segments used: {sorted(set(items[0][1].tolist()))}")

    for name in ("pretraining_dataset.py", "train.py", "fine_tuning.py", "mlm_pred.py", "nsp_pred.py"):
        report(f"undefined names in {name}", ", ".join(undefined_names(source(name))))


if __name__ == "__main__":
    main()

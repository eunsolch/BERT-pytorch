"""Where does the INT8 error come from?

    python -m benchmarks.int8_error --out artifacts/my-mac/onnx

Repeats the arithmetic of the INT8 file in PyTorch, independently of ONNX Runtime: every value
is rounded to 8 bits and turned back into float32. Unlike in the real file, the rounding can be
switched on for single parts. Labels are not used.
The follow-up in docs/mixed_precision.md takes its two layers from this study.
"""
from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from torch import nn


def to_int8(x: torch.Tensor) -> torch.Tensor:
    """Weights of linear layers: signed, one step size per matrix, zero at 0."""
    step = x.abs().max().clamp(min=1e-30) / 127
    return torch.round(x / step) * step


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    """Inputs and embedding tables: unsigned with an offset. The range always includes 0."""
    low, high = x.min().clamp(max=0), x.max().clamp(min=0)
    step = ((high - low) / 255).clamp(min=1e-30)
    zero = torch.round(-low / step)
    return (torch.clamp(torch.round(x / step) + zero, 0, 255) - zero) * step


def linear_layers(model: nn.Module) -> list[str]:
    return [name for name, m in model.named_modules() if isinstance(m, nn.Linear)]


def rounded(
    model: nn.Module, *, weights: bool = True, inputs: Iterable[str] | None = None, embeddings: bool = True, keep_float: Iterable[str] = (),
) -> nn.Module:
    """A copy of ``model`` with parts rounded to 8 bits. ``inputs`` names linear layers; None means all.

    Layers in ``keep_float`` keep both their weights and their inputs.
    """
    known, keep_float = linear_layers(model), set(keep_float)
    inputs = known if inputs is None else list(inputs)
    if unknown := {*inputs, *keep_float} - set(known):
        raise ValueError(f"no linear layer called {sorted(unknown)}")
    model = copy.deepcopy(model)
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name not in keep_float:
            if weights:
                module.weight.data = to_int8(module.weight.data)
            if name in inputs:
                module.register_forward_pre_hook(lambda _, args: (to_uint8(args[0]),))
        elif isinstance(module, nn.Embedding) and embeddings:
            module.weight.data = to_uint8(module.weight.data)
    return model


def input_ranges(model: nn.Module, names: list[str], batches) -> dict[str, dict[str, float]]:
    """How far the inputs of each layer reach, and where almost all of them lie."""
    seen, hooks = {name: [] for name in names}, []
    for name, module in model.named_modules():
        if name in seen:
            def note(_, args, values=seen[name]):
                x = args[0]
                lost = ((to_uint8(x) == 0) & (x != 0)).float().mean()
                values.append((x.min().item(), x.max().item(), x.abs().quantile(0.999).item(), lost.item()))
            hooks.append(module.register_forward_pre_hook(note))
    logits(model, batches)
    for hook in hooks:
        hook.remove()
    ranges = {}
    for name, values in seen.items():
        low, high, usual, lost = np.array(values).T
        ranges[name] = {
            "largest": high.max(), "median_step": np.median((high.clip(min=0) - low.clip(max=0)) / 255),
            "median_of_99.9_percentile": np.median(usual), "median_share_rounded_to_zero": np.median(lost),
        }
    return {name: {k: round(float(v), 4) for k, v in r.items()} for name, r in ranges.items()}


def logits(model: nn.Module, batches) -> np.ndarray:
    with torch.inference_mode():
        return np.concatenate([model(*map(torch.from_numpy, b)).numpy() for b in batches])


def study(step: int = 152) -> dict:
    from bert_pytorch import hub
    from bert_pytorch.interop import load_checkpoint
    from bert_pytorch.model import BertForSequenceClassification
    from bert_pytorch.models import file_hash, load_classifier
    from bert_pytorch.text import collate

    from .extras import encoded_texts

    rows, encoded = encoded_texts(step)
    batches = [collate([row]) for row in encoded]
    model = load_checkpoint(BertForSequenceClassification, hub.fetch(hub.AG_NEWS_BERT))
    exact = logits(model, batches)
    classify = load_classifier("onnx-int8", threads=4)
    runtime = np.concatenate([classify(*b) for b in batches])

    def distance(a, b=exact):
        return round(float(np.abs(a - b).mean()), 4)

    def only(**parts):
        return distance(logits(rounded(model, **{"weights": False, "inputs": (), "embeddings": False, **parts}), batches))

    everything, names = logits(rounded(model), batches), linear_layers(model)
    second = [n for n in names if n.endswith("ffn.linear2")]
    single = {n: only(inputs=[n]) for n in second}
    worst = sorted(single, key=single.get, reverse=True)[:2]
    return {
        "texts": len(rows), "rows": f"every {step}th test text, without its label", "model_file_sha256": file_hash("onnx-int8"),
        "mean_absolute_logit": round(float(np.abs(exact).mean()), 4),
        "mean_absolute_difference_from_fp32": {
            "ONNX Runtime INT8": distance(runtime),
            "this calculation, everything in 8 bits": distance(everything),
            "only the weights of linear layers": only(weights=True),
            "only the embeddings": only(embeddings=True),
            "only the inputs of linear layers": only(inputs=names),
            "only the inputs of two layers": only(inputs=worst),
            "everything except the inputs of these two": distance(logits(rounded(model, inputs=set(names) - set(worst)), batches)),
        },
        "the_two_layers": worst,
        "this_calculation_against_onnx_runtime": {
            "mean_absolute_difference": distance(everything, runtime),
            "same_class": int((everything.argmax(1) == runtime.argmax(1)).sum()),
        },
        "inputs_of_the_second_feed_forward_layer": {
            n: {**r, "difference_if_only_these_are_rounded": single[n]} for n, r in input_ranges(model, second, batches).items()
        },
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    result = study()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "int8_error.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

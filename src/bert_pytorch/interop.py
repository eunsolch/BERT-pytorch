"""Load Hugging Face BERT weights into this implementation.

The two implementations name their parameters differently but store the same matrices, so
loading is a renaming. Nothing is guessed: a key that is missing, unknown or has another shape
is an error, and the model is left as it was.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .config import BertConfig

EMBEDDINGS = {
    "token_embedding": "word_embeddings",
    "segment_embedding": "token_type_embeddings",
    "position_embedding": "position_embeddings",
    "layer_norm": "LayerNorm",
}
LAYER = {
    "attn.w_q": "attention.self.query",
    "attn.w_k": "attention.self.key",
    "attn.w_v": "attention.self.value",
    "attn.w_o": "attention.output.dense",
    "layer_norm1": "attention.output.LayerNorm",
    "ffn.linear1": "intermediate.dense",
    "ffn.linear2": "output.dense",
    "layer_norm2": "output.LayerNorm",
}
HEADS = {
    "mlm.dense": "cls.predictions.transform.dense",
    "mlm.layer_norm": "cls.predictions.transform.LayerNorm",
    "mlm.bias": "cls.predictions.bias",
    "nsp": "cls.seq_relationship",
    "classifier": "classifier",
}


def _their_name(name: str) -> str:
    """Our parameter name in Hugging Face's spelling."""
    if name.startswith("bert."):
        return "bert." + _their_name(name.removeprefix("bert."))
    if name in HEADS:
        return HEADS[name]
    module, kind = name.rsplit(".", 1)
    if module in HEADS:
        return f"{HEADS[module]}.{kind}"
    part, _, rest = module.partition(".")
    if part == "embeddings":
        return f"embeddings.{EMBEDDINGS[rest]}.{kind}"
    if part == "layers":
        number, _, inner = rest.partition(".")
        return f"encoder.layer.{number}.{LAYER[inner]}.{kind}"
    return name  # pooler.dense.* is the same in both


def hugging_face_names(model: torch.nn.Module) -> dict[str, str]:
    """{our name: their name} for every parameter of ``model``."""
    return {name: _their_name(name) for name in model.state_dict()}


def _normalise(state: dict) -> dict:
    """Undo differences between Hugging Face versions. Each one is checked, not assumed."""
    renamed = {}
    for key, value in state.items():
        if key.endswith("position_ids"):  # a constant 0, 1, 2, ... that old versions saved
            if not torch.equal(value.flatten().long(), torch.arange(value.numel())):
                raise ValueError(f"{key} is not 0, 1, 2, ..., which this model assumes")
            continue
        if key.endswith("LayerNorm.gamma"):
            key = key.removesuffix("gamma") + "weight"
        elif key.endswith("LayerNorm.beta"):
            key = key.removesuffix("beta") + "bias"
        if key in renamed:
            raise ValueError(f"{key} is there twice, under its old and its new name")
        renamed[key] = value
    for copy, original in (
        ("cls.predictions.decoder.weight", "bert.embeddings.word_embeddings.weight"),
        ("cls.predictions.decoder.bias", "cls.predictions.bias"),
    ):
        if copy in renamed:
            duplicate = renamed.pop(copy)
            if not torch.equal(renamed.setdefault(original, duplicate), duplicate):
                raise ValueError(f"{copy} differs from {original}: the weights are not tied, which this model requires")
    return renamed


def load_hugging_face_weights(model: torch.nn.Module, state: dict, *, drop_heads: bool = False) -> list[str]:
    """Copy ``state`` into ``model``. Returns the keys that were left out on request.

    ``drop_heads`` allows loading an encoder from a checkpoint that also has task heads.
    """
    state, names = _normalise(state), hugging_face_names(model)
    dropped = []
    if drop_heads:
        dropped = sorted(k for k in state if k.startswith(("cls.", "classifier.")))
        state = {k.removeprefix("bert."): v for k, v in state.items() if k not in dropped}
    missing = sorted(set(names.values()) - set(state))
    unexpected = sorted(set(state) - set(names.values()))
    if missing or unexpected:
        raise ValueError(f"the checkpoint does not fit: missing {missing or 'nothing'}, unexpected {unexpected or 'nothing'}")
    own = model.state_dict()
    for mine, theirs in names.items():
        if own[mine].shape != state[theirs].shape:
            raise ValueError(f"{theirs} has shape {tuple(state[theirs].shape)}, but the model needs {tuple(own[mine].shape)}")
    with torch.no_grad():
        for mine, theirs in names.items():
            own[mine].copy_(state[theirs])
    return dropped


def load_checkpoint(cls, folder: str | Path, **options) -> torch.nn.Module:
    """Build ``cls`` from a folder with ``config.json`` and ``model.safetensors``, ready for inference."""
    from safetensors.torch import load_file

    folder = Path(folder)
    config = BertConfig.from_hugging_face(json.loads((folder / "config.json").read_text(encoding="utf-8")))
    model = cls(config)
    load_hugging_face_weights(model, load_file(folder / "model.safetensors"), **options)
    return model.eval()

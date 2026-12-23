"""A tiny corpus with its own vocabulary, so that training can be tested without downloads."""
from __future__ import annotations

import random
import re
from importlib import resources
from typing import NamedTuple

import torch

from .nsp import build_pairs, encode_pair, read_documents, split_documents

SPECIAL = ["[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]"]
PAD, CLS, SEP, MASK, UNKNOWN = range(5)


class ToyData(NamedTuple):
    train: dict[str, torch.Tensor]
    validation: dict[str, torch.Tensor]
    test: dict[str, torch.Tensor]
    vocab_size: int
    pad_id: int = PAD
    cls_id: int = CLS
    sep_id: int = SEP
    mask_id: int = MASK


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+|[.,]", text.lower())


def toy_pretraining_data(seed: int, length: int = 32) -> ToyData:
    """Sentence pairs from the corpus. Documents, not pairs, are divided between the three parts."""
    text = resources.files(__package__).joinpath("tiny_corpus.txt").read_text(encoding="utf-8")
    documents = read_documents(text.splitlines(), words)
    parts = split_documents(documents, (0.5, 0.25, 0.25), seed)
    vocabulary = SPECIAL + sorted({w for d in parts[0] for s in d for w in s})  # from the training part only
    index = {w: i for i, w in enumerate(vocabulary)}

    def tensors(documents, repeats, part):
        rng, rows = random.Random(f"{seed}-{part}"), []
        numbered = [[[index.get(w, UNKNOWN) for w in s] for s in d] for d in documents]
        for _ in range(repeats):  # the same documents, cut differently
            for pair in build_pairs(numbered, length - 3, rng):
                rows.append((*encode_pair(pair.first, pair.second, length, cls=CLS, sep=SEP, pad=PAD), pair.label))
        ids, segments, mask, labels = (torch.tensor(column) for column in zip(*rows))
        special = (ids == PAD) | (ids == CLS) | (ids == SEP)
        return {
            "input_ids": ids, "token_type_ids": segments, "attention_mask": mask, "special_tokens_mask": special,
            "nsp_labels": labels,
        }

    return ToyData(tensors(parts[0], 4, "train"), tensors(parts[1], 2, "validation"), tensors(parts[2], 2, "test"), len(vocabulary))

"""Text to token ids, using the tokenizer file that belongs to a checkpoint."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class TextEncoder:
    """Turns a text, or a pair of texts, into token ids and segment ids with [CLS] and [SEP]."""

    def __init__(self, path: str | Path):
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError('text input needs the "data" extra: pip install -e ".[data]"') from exc
        self._tokenizer = Tokenizer.from_file(str(path))
        self._tokenizer.no_padding()  # the file may carry settings from training; they are set here instead

    def __call__(self, text: str | tuple[str, str], *, max_length: int) -> tuple[list[int], list[int]]:
        self._tokenizer.enable_truncation(max_length)
        encoded = self._tokenizer.encode(*text) if isinstance(text, tuple) else self._tokenizer.encode(text)
        return encoded.ids, encoded.type_ids


def collate(rows: list[tuple[list[int], list[int]]], length: int | None = None, pad_id: int = 0):
    """Pad to the longest row, or to ``length``. Returns token ids, segment ids and attention mask."""
    longest = max(len(ids) for ids, _ in rows)
    if length is not None and longest > length:
        raise ValueError(f"a row has {longest} tokens, longer than {length}")
    shape = (len(rows), length or longest)
    ids, segments, mask = np.full(shape, pad_id, np.int64), np.zeros(shape, np.int64), np.zeros(shape, np.int64)
    for i, (tokens, types) in enumerate(rows):
        ids[i, : len(tokens)], segments[i, : len(tokens)], mask[i, : len(tokens)] = tokens, types, 1
    return ids, segments, mask

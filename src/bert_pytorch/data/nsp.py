"""Next sentence prediction: sentence pairs from real documents.

This follows the procedure of Google's ``create_pretraining_data.py``: sentences of one document
are collected into a chunk, the chunk is cut into A and B at a random sentence, and in half of the
cases B is replaced by text from another document. A chunk with a single sentence has no true
continuation, so it always gets a random B. The share of random pairs is therefore above one half,
and much higher for corpora with one-sentence documents. Unlike the original, the shorter target
length is drawn for each chunk and not once per document.
"""
from __future__ import annotations

import random
import re
from collections.abc import Callable, Iterable
from typing import NamedTuple

IS_NEXT, RANDOM = 0, 1  # the label convention of the original code and of Hugging Face

Sentence = list  # of tokens
Document = list  # of sentences


class Pair(NamedTuple):
    first: list
    second: list
    label: int


def read_documents(lines: Iterable[str], tokenize: Callable[[str], list]) -> list[Document]:
    """One sentence per line, documents separated by blank lines."""
    documents, current = [], []
    for line in [*lines, ""]:
        if line.strip():
            if tokens := tokenize(line.strip()):  # a line of symbols may give none
                current.append(tokens)
        elif current:
            documents.append(current)
            current = []
    return documents


def documents_from_wikitext(rows: Iterable[str], tokenize: Callable[[str], list]) -> list[Document]:
    """WikiText rows: `` = Title = `` starts an article; deeper headings and blank rows are dropped."""
    documents = []
    for row in rows:
        text = row.strip()
        if re.fullmatch(r"= [^=](?:.*[^=])? =", text):
            documents.append([])
        elif text and not text.startswith("= =") and documents:
            # WikiText puts spaces around punctuation, so a sentence ends at " . ", " ! " or " ? ".
            sentences = re.split(r"(?<= [.!?]) ", text)
            documents[-1] += [tokens for s in sentences if (tokens := tokenize(s.strip()))]
    return [d for d in documents if d]


def split_documents(documents: list[Document], shares: tuple[float, ...], seed: int) -> list[list[Document]]:
    """Whole documents go to training, validation and test, so no text is shared between them."""
    if abs(sum(shares) - 1) > 1e-9:
        raise ValueError(f"shares must sum to 1, got {shares}")
    order = random.Random(seed).sample(range(len(documents)), len(documents))
    ends = [round(sum(shares[: i + 1]) * len(documents)) for i in range(len(shares))]
    return [[documents[i] for i in order[start:end]] for start, end in zip([0, *ends], ends)]


def build_pairs(
    documents: list[Document], max_tokens: int, rng: random.Random, *, short_probability: float = 0.1
) -> list[Pair]:
    """Pairs of at most ``max_tokens`` tokens together, not counting special tokens.

    ``short_probability`` is the share of chunks that aim at a shorter length, so that the model
    also sees short inputs.
    """
    if len(documents) < 2:
        raise ValueError("random pairs need at least two documents")
    if max_tokens < 2:
        raise ValueError(f"max_tokens must be at least 2, got {max_tokens}")
    return [pair for i in range(len(documents)) for pair in _pairs_of(documents, i, max_tokens, rng, short_probability)]


def _pairs_of(documents, index, max_tokens, rng, short_probability):
    document, pairs = documents[index], []

    def target():
        return rng.randint(2, max_tokens) if rng.random() < short_probability else max_tokens

    chunk, size, goal, i = [], 0, target(), 0
    while i < len(document):
        chunk.append(document[i])
        size += len(document[i])
        if i == len(document) - 1 or size >= goal:
            cut = rng.randint(1, len(chunk) - 1) if len(chunk) > 1 else 1
            first = [token for sentence in chunk[:cut] for token in sentence]
            if len(chunk) == 1 or rng.random() < 0.5:
                second = _text_from_another_document(documents, index, goal - len(first), rng)
                label = RANDOM
                i -= len(chunk) - cut  # the sentences after the cut were not used; start the next chunk there
            else:
                second = [token for sentence in chunk[cut:] for token in sentence]
                label = IS_NEXT
            _shorten(first, second, max_tokens, rng)
            pairs.append(Pair(first, second, label))
            chunk, size, goal = [], 0, target()
        i += 1
    return pairs


def _text_from_another_document(documents, index, wanted, rng):
    other = documents[(index + rng.randint(1, len(documents) - 1)) % len(documents)]
    tokens = []
    for sentence in other[rng.randrange(len(other)):]:
        tokens += sentence
        if len(tokens) >= wanted:
            break
    return tokens


def _shorten(first, second, max_tokens, rng):
    """Remove tokens from the longer segment, at a random end, so that no position is favoured."""
    while len(first) + len(second) > max_tokens:
        longer = first if len(first) > len(second) else second
        longer.pop(0 if rng.random() < 0.5 else -1)


def encode_pair(first, second, length, *, cls, sep, pad) -> tuple[list[int], list[int], list[int]]:
    """``[CLS] first [SEP] second [SEP]`` with padding: token ids, segment ids and attention mask."""
    ids = [cls, *first, sep, *second, sep]
    if len(ids) > length:
        raise ValueError(f"segments of {len(first)} and {len(second)} tokens do not fit into {length} positions")
    segments = [0] * (len(first) + 2) + [1] * (len(second) + 1)
    padding = length - len(ids)
    return ids + [pad] * padding, segments + [0] * padding, [1] * len(ids) + [0] * padding

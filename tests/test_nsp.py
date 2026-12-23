"""Next sentence prediction: real neighbours, real strangers, and never across a document boundary."""
import random

import pytest

from bert_pytorch.data.nsp import (
    IS_NEXT,
    RANDOM,
    build_pairs,
    documents_from_wikitext,
    encode_pair,
    read_documents,
    split_documents,
)

MAX_TOKENS = 61


def corpus(documents=12, sentences=20, words=6):
    """Every token is unique and says where it comes from: document * 10,000 + position."""
    out = []
    for d in range(1, documents + 1):
        position, document = 0, []
        for s in range(sentences):
            size = words + (s % 5)
            document.append([d * 10_000 + position + i for i in range(size)])
            position += size
        out.append(document)
    return out


def origin(tokens):
    documents = {t // 10_000 for t in tokens}
    assert len(documents) == 1, "one segment mixes documents"
    return documents.pop()


def pairs(seed=0, docs=None, **options):
    return build_pairs(docs or corpus(), MAX_TOKENS, random.Random(seed), **options)


def test_positive_pairs_are_consecutive_text_of_one_document():
    found = [p for p in pairs() if p.label == IS_NEXT]
    assert len(found) > 20
    for p in found:
        assert origin(p.first) == origin(p.second)
        assert p.first == list(range(p.first[0], p.first[-1] + 1)) and p.second == list(range(p.second[0], p.second[-1] + 1))
        assert p.second[0] > p.first[-1]
    untouched = [p for p in found if len(p.first) + len(p.second) < MAX_TOKENS]
    assert untouched and all(p.second[0] == p.first[-1] + 1 for p in untouched)


def test_negative_pairs_come_from_two_documents():
    found = [p for p in pairs() if p.label == RANDOM]
    assert len(found) > 20 and all(origin(p.first) != origin(p.second) for p in found)


def test_labels_are_balanced_when_documents_have_enough_sentences():
    labels = [p.label for seed in range(20) for p in pairs(seed)]
    assert 0.45 < sum(labels) / len(labels) < 0.6


def test_documents_with_one_sentence_can_only_give_random_pairs():
    """As in the original BERT code: without a second segment there is no true next one."""
    docs = [[[d * 10_000 + i for i in range(8)]] for d in range(1, 9)]
    assert {p.label for p in pairs(docs=docs)} == {RANDOM}


def test_length_is_respected_and_no_segment_is_empty():
    for p in pairs():
        assert p.first and p.second and len(p.first) + len(p.second) <= MAX_TOKENS


def test_most_text_is_used():
    docs = corpus()
    seen = {t for seed in range(5) for p in pairs(seed) for t in p.first + p.second}
    assert len(seen) > 0.9 * sum(len(s) for d in docs for s in d)


def test_same_seed_same_pairs():
    assert pairs(3) == pairs(3) and pairs(3) != pairs(4)


def test_one_document_is_not_enough():
    with pytest.raises(ValueError, match="at least two documents"):
        pairs(docs=corpus(1))


def test_encoding():
    ids, segments, mask = encode_pair([11, 12, 13], [21, 22], 10, cls=1, sep=2, pad=0)
    assert ids == [1, 11, 12, 13, 2, 21, 22, 2, 0, 0]
    assert segments == [0, 0, 0, 0, 0, 1, 1, 1, 0, 0]
    assert mask == [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
    assert encode_pair([11, 12, 13], [21, 22], 8, cls=1, sep=2, pad=0)[0] == [1, 11, 12, 13, 2, 21, 22, 2]
    with pytest.raises(ValueError, match="do not fit"):
        encode_pair([11, 12, 13], [21, 22], 7, cls=1, sep=2, pad=0)


def test_reading_plain_text():
    text = ["First one.", "Second one.", "", "", "Other document.", "", " "]
    assert read_documents(text, str.split) == [[["First", "one."], ["Second", "one."]], [["Other", "document."]]]


def test_lines_without_tokens_are_dropped():
    def letters(text):
        return [w for w in text.split() if w.isalpha()]

    assert read_documents(["Hello there", "***", "", "123", "", "More text"], letters) == [[["Hello", "there"]], [["More", "text"]]]
    assert documents_from_wikitext([" = A title = ", " One two . 1 2 . "], letters) == [[["One", "two"]]]


def test_short_targets_give_shorter_pairs():
    def mean_length(share):
        found = [p for seed in range(10) for p in pairs(seed, short_probability=share)]
        return sum(len(p.first) + len(p.second) for p in found) / len(found)

    assert mean_length(1.0) < 0.75 * mean_length(0.0)


def test_splitting_never_shares_a_document():
    docs = corpus(20)
    parts = split_documents(docs, (0.6, 0.2, 0.2), seed=0)
    assert [len(p) for p in parts] == [12, 4, 4]
    assert sorted(d[0][0] for p in parts for d in p) == sorted(d[0][0] for d in docs)
    assert parts == split_documents(docs, (0.6, 0.2, 0.2), seed=0) != split_documents(docs, (0.6, 0.2, 0.2), seed=1)
    with pytest.raises(ValueError, match="sum to 1"):
        split_documents(docs, (0.6, 0.2), seed=0)


def test_wikitext_articles_become_documents_of_sentences():
    rows = [
        "", " = Robert <unk> = \n", "", " He was an actor . He lived in London . \n", " = = Career = = \n",
        " In 2002 he had a role . \n", "", " = Another article = \n", " It rained ! Was it cold ? \n",
        " = M = \n", " A film . \n",
    ]
    assert documents_from_wikitext(rows, str.split) == [
        [["He", "was", "an", "actor", "."], ["He", "lived", "in", "London", "."], ["In", "2002", "he", "had", "a", "role", "."]],
        [["It", "rained", "!"], ["Was", "it", "cold", "?"]],
        [["A", "film", "."]],
    ]

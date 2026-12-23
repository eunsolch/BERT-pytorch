"""Text to model inputs, with a small tokenizer built here."""
import numpy as np
import pytest

tokenizers = pytest.importorskip("tokenizers", reason='needs the "data" extra')

from bert_pytorch.text import TextEncoder, collate  # noqa: E402


@pytest.fixture
def encoder(tmp_path):
    vocabulary = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "a", "b", "c", "d"])}
    t = tokenizers.Tokenizer(tokenizers.models.WordPiece(vocabulary, unk_token="[UNK]"))
    t.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    t.post_processor = tokenizers.processors.BertProcessing(("[SEP]", 3), ("[CLS]", 2))
    t.enable_truncation(4)  # as in the real checkpoint, whose file carries its own limit
    t.enable_padding(length=6)
    t.save(str(tmp_path / "tokenizer.json"))
    return TextEncoder(tmp_path / "tokenizer.json")


def test_settings_stored_in_the_tokenizer_file_are_not_inherited(encoder):
    ids, _ = encoder("a b c d a b", max_length=128)
    assert ids == [2, 4, 5, 6, 7, 4, 5, 3]


def test_truncation_keeps_the_special_tokens(encoder):
    assert encoder("a b c d a b", max_length=5)[0] == [2, 4, 5, 6, 3]


def test_sentence_pairs_get_two_segments(encoder):
    assert encoder(("a b", "c"), max_length=128) == ([2, 4, 5, 3, 6, 3], [0, 0, 0, 0, 1, 1])


def test_collate_pads_to_the_longest_or_to_a_given_length(encoder):
    rows = [encoder(t, max_length=128) for t in ("a", "a b c")]
    ids, segments, mask = collate(rows)
    assert ids.tolist() == [[2, 4, 3, 0, 0], [2, 4, 5, 6, 3]] and mask.tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
    assert ids.dtype == segments.dtype == mask.dtype == np.int64
    assert collate(rows, length=8)[0].shape == (2, 8)
    with pytest.raises(ValueError, match="longer than 4"):
        collate(rows, length=4)

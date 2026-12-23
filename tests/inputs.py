"""Small inputs shared by the tests."""
import json

import torch


def make_batch(config, batch, length, seed=0):
    """Token ids, segment ids and a mask without padding. Id 0 is kept for [PAD]."""
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, config.vocab_size, (batch, length), generator=generator)
    segments = (torch.arange(length) >= (length + 1) // 2).long().repeat(batch, 1)
    return ids, segments, torch.ones_like(ids)


def pad_right(ids, segments, mask, total):
    extra = total - ids.shape[1]
    return tuple(torch.nn.functional.pad(t, (0, extra)) for t in (ids, segments, mask))


def save_tokenizer(path):
    """A tokenizer file with the parts of the real one, but it knows only the words a, b, c and d.

    It is written as JSON, because users get a finished file too: only the project's own calls depend on the library.
    """
    def special(token, segment):
        return {"SpecialToken": {"id": token, "type_id": segment}}

    def text(which, segment):
        return {"Sequence": {"id": which, "type_id": segment}}

    single = [special("[CLS]", 0), text("A", 0), special("[SEP]", 0)]
    path.write_text(json.dumps({
        "version": "1.0",
        "truncation": {"direction": "Right", "max_length": 4, "strategy": "LongestFirst", "stride": 0},  # the real file has a limit too
        "padding": {"strategy": {"Fixed": 6}, "direction": "Right", "pad_to_multiple_of": None, "pad_id": 0, "pad_type_id": 0, "pad_token": "[PAD]"},
        "added_tokens": [],
        "normalizer": {"type": "BertNormalizer", "clean_text": True, "handle_chinese_chars": True, "strip_accents": None, "lowercase": True},
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": {
            "type": "TemplateProcessing", "single": single, "pair": [*single, text("B", 1), special("[SEP]", 1)],
            "special_tokens": {token: {"id": token, "ids": [number], "tokens": [token]} for token, number in (("[CLS]", 2), ("[SEP]", 3))},
        },
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": True},
        "model": {
            "type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100,
            "vocab": {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "a", "b", "c", "d"])},
        },
    }), encoding="utf-8")

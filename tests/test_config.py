"""Configuration values are explicit, and settings that cannot work are refused early."""
import dataclasses

import pytest

from bert_pytorch.config import BertConfig


def test_base_is_the_canonical_bert_base():
    config = BertConfig.base()
    assert (config.vocab_size, config.hidden_size, config.num_hidden_layers) == (30522, 768, 12)
    assert (config.num_attention_heads, config.intermediate_size, config.max_position_embeddings) == (12, 3072, 512)
    assert config.layer_norm_eps == 1e-12 and config.initializer_range == 0.02 and config.type_vocab_size == 2


def test_configuration_cannot_be_changed_after_the_model_was_built():
    with pytest.raises(dataclasses.FrozenInstanceError):
        BertConfig.tiny().hidden_size = 1


@pytest.mark.parametrize(
    "change,message",
    [
        (dict(hidden_size=30, num_attention_heads=4), "divisible"),
        (dict(vocab_size=0), "vocab_size"),
        (dict(num_hidden_layers=-1), "num_hidden_layers"),
        (dict(hidden_size=32.0), "hidden_size"),
        (dict(hidden_dropout=1.0), "hidden_dropout"),
        (dict(attention_dropout=-0.1), "attention_dropout"),
        (dict(classifier_dropout=2.0), "classifier_dropout"),
        (dict(layer_norm_eps=0.0), "layer_norm_eps"),
        (dict(num_labels=0), "num_labels"),
        (dict(pad_token_id=128), "pad_token_id"),
    ],
)
def test_impossible_settings_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        BertConfig.tiny(**change)


HF = dict(
    model_type="bert", vocab_size=100, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
    max_position_embeddings=40, type_vocab_size=2, hidden_act="gelu", hidden_dropout_prob=0.1,
    attention_probs_dropout_prob=0.2, layer_norm_eps=1e-12, initializer_range=0.02, pad_token_id=0,
    id2label={"0": "a", "1": "b", "2": "c"},
)


def test_hugging_face_configuration_is_translated():
    config = BertConfig.from_hugging_face(HF)
    assert (config.hidden_dropout, config.attention_dropout, config.num_labels) == (0.1, 0.2, 3)


@pytest.mark.parametrize(
    "change", [dict(model_type="roberta"), dict(hidden_act="gelu_new"), dict(position_embedding_type="relative_key"), dict(is_decoder=True)]
)
def test_unsupported_architectures_are_refused(change):
    """Loading such weights would work and give wrong numbers."""
    with pytest.raises(ValueError, match="not supported"):
        BertConfig.from_hugging_face({**HF, **change})

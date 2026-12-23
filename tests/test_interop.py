"""Weights are renamed, never guessed: every key must be accounted for."""
import json

import pytest
import torch
from safetensors.torch import save_file

from bert_pytorch.config import BertConfig
from bert_pytorch.interop import hugging_face_names, load_checkpoint, load_hugging_face_weights
from bert_pytorch.model import BertForPreTraining, BertForSequenceClassification, BertModel


def hf_state(model):
    """The model's weights under Hugging Face's names."""
    return {theirs: model.state_dict()[mine].clone() for mine, theirs in hugging_face_names(model).items()}


def filled(cls, seed=0, **changes):
    torch.manual_seed(seed)
    model = cls(BertConfig.tiny(**changes))
    with torch.no_grad():
        for p in model.parameters():
            p.normal_()
    return model


@pytest.mark.parametrize("cls", [BertForPreTraining, BertForSequenceClassification, BertModel])
def test_every_parameter_is_loaded(cls):
    source, target = filled(cls), filled(cls, seed=1)
    load_hugging_face_weights(target, hf_state(source))
    for name, value in source.state_dict().items():
        assert torch.equal(target.state_dict()[name], value), name


def test_names_are_those_hugging_face_uses():
    names = set(hugging_face_names(filled(BertForPreTraining)).values())
    assert {
        "bert.embeddings.word_embeddings.weight",
        "bert.embeddings.LayerNorm.bias",
        "bert.encoder.layer.1.attention.self.query.weight",
        "bert.encoder.layer.0.attention.output.LayerNorm.weight",
        "bert.encoder.layer.0.intermediate.dense.bias",
        "bert.encoder.layer.1.output.dense.weight",
        "cls.predictions.bias",
        "cls.predictions.transform.LayerNorm.weight",
        "cls.seq_relationship.bias",
    } <= names
    assert len(names) == len(filled(BertForPreTraining).state_dict())


def test_missing_weights_are_an_error():
    state = hf_state(filled(BertModel))
    del state["encoder.layer.0.attention.self.key.bias"]
    with pytest.raises(ValueError, match=r"missing.*encoder\.layer\.0\.attention\.self\.key\.bias"):
        load_hugging_face_weights(filled(BertModel), state)


def test_unexpected_weights_are_an_error():
    state = hf_state(filled(BertModel)) | {"encoder.layer.7.output.dense.bias": torch.zeros(32)}
    with pytest.raises(ValueError, match=r"unexpected.*encoder\.layer\.7"):
        load_hugging_face_weights(filled(BertModel), state)


def test_wrong_shapes_are_an_error():
    with pytest.raises(ValueError, match="classifier.weight has shape"):
        load_hugging_face_weights(filled(BertForSequenceClassification, num_labels=4), hf_state(filled(BertForSequenceClassification)))


def test_a_failed_load_changes_nothing():
    target = filled(BertModel, seed=1)
    before = {k: v.clone() for k, v in target.state_dict().items()}
    state = hf_state(filled(BertModel))
    state.popitem()
    with pytest.raises(ValueError):
        load_hugging_face_weights(target, state)
    assert all(torch.equal(before[k], v) for k, v in target.state_dict().items())


def test_heads_are_dropped_only_when_asked():
    source = filled(BertForPreTraining)
    with pytest.raises(ValueError, match="unexpected"):
        load_hugging_face_weights(filled(BertModel), hf_state(source))
    target = filled(BertModel, seed=1)
    dropped = load_hugging_face_weights(target, hf_state(source), drop_heads=True)
    assert "cls.seq_relationship.weight" in dropped
    assert torch.equal(target.layers[1].attn.w_v.weight, source.bert.layers[1].attn.w_v.weight)


def test_old_layer_norm_names_are_understood():
    source, target = filled(BertForPreTraining), filled(BertForPreTraining, seed=1)
    old = {k.replace("LayerNorm.weight", "LayerNorm.gamma").replace("LayerNorm.bias", "LayerNorm.beta"): v for k, v in hf_state(source).items()}
    old["bert.embeddings.position_ids"] = torch.arange(64)[None]
    load_hugging_face_weights(target, old)
    assert torch.equal(target.bert.layers[0].layer_norm2.bias, source.bert.layers[0].layer_norm2.bias)


def test_unusual_positions_are_refused():
    state = hf_state(filled(BertModel)) | {"embeddings.position_ids": torch.arange(63, -1, -1)[None]}
    with pytest.raises(ValueError, match="position_ids is not"):
        load_hugging_face_weights(filled(BertModel), state)


@pytest.mark.parametrize("old_first", [True, False])
def test_a_weight_under_two_names_is_refused(old_first):
    state = hf_state(filled(BertModel))
    old = {"embeddings.LayerNorm.gamma": torch.zeros(32)}
    with pytest.raises(ValueError, match="there twice"):
        load_hugging_face_weights(filled(BertModel), {**old, **state} if old_first else {**state, **old})


def test_a_repeated_output_matrix_must_equal_the_embedding():
    source = filled(BertForPreTraining)
    state = hf_state(source)
    state["cls.predictions.decoder.weight"] = state["bert.embeddings.word_embeddings.weight"].clone()
    state["cls.predictions.decoder.bias"] = state["cls.predictions.bias"].clone()
    load_hugging_face_weights(filled(BertForPreTraining, seed=1), state)
    state["cls.predictions.decoder.weight"][3, 3] += 1
    with pytest.raises(ValueError, match="not tied"):
        load_hugging_face_weights(filled(BertForPreTraining, seed=1), state)


def test_a_checkpoint_folder_is_loaded_with_its_configuration(tmp_path):
    source = filled(BertForSequenceClassification, num_labels=3)
    save_file(hf_state(source), tmp_path / "model.safetensors")
    c = source.config
    (tmp_path / "config.json").write_text(json.dumps(dict(
        model_type="bert", hidden_act="gelu", vocab_size=c.vocab_size, hidden_size=c.hidden_size,
        num_hidden_layers=c.num_hidden_layers, num_attention_heads=c.num_attention_heads,
        intermediate_size=c.intermediate_size, max_position_embeddings=c.max_position_embeddings, type_vocab_size=2,
        hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1, layer_norm_eps=1e-12, id2label={"0": "a", "1": "b", "2": "c"},
    )))
    loaded = load_checkpoint(BertForSequenceClassification, tmp_path)
    assert not loaded.training and loaded.config.num_labels == 3
    assert torch.equal(loaded.classifier.weight, source.classifier.weight)

"""The study of the INT8 error rounds the right parts. test_onnx.py compares it with ONNX Runtime."""
import pytest
import torch

from benchmarks.int8_error import input_ranges, linear_layers, rounded, to_int8, to_uint8
from bert_pytorch.config import BertConfig
from bert_pytorch.model import BertForSequenceClassification
from tests.inputs import make_batch


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return BertForSequenceClassification(BertConfig.tiny()).eval()


def test_rounding_by_hand():
    weights = torch.tensor([-1.0, 0.004, 0.5, 1.27])  # one step is 1.27 / 127 = 0.01
    assert to_int8(weights).tolist() == pytest.approx([-1.0, 0.0, 0.5, 1.27], abs=1e-6)
    inputs = torch.tensor([-0.4, 0.0, 0.26, 50.6])  # one step is 51 / 255 = 0.2
    assert to_uint8(inputs).tolist() == pytest.approx([-0.4, 0.0, 0.2, 50.6], abs=1e-5)
    assert to_uint8(torch.tensor([2.0, 4.0])).tolist() == pytest.approx([2.0, 4.0], abs=4 / 255)  # the range includes 0
    assert not to_uint8(torch.zeros(3)).any() and not to_int8(torch.zeros(3)).any()


def test_only_what_was_asked_for_is_rounded(model):
    batch = make_batch(model.config, 1, 12)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    nothing = {"weights": False, "inputs": (), "embeddings": False}
    with torch.inference_mode():
        plain = model(*batch)
        assert torch.equal(rounded(model, **nothing)(*batch), plain)
        for part in ({"weights": True}, {"inputs": linear_layers(model)[:1]}, {"embeddings": True}):
            assert not torch.equal(rounded(model, **{**nothing, **part})(*batch), plain), part
        assert torch.equal(model(*batch), plain)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_an_unknown_layer_is_an_error(model):
    for part in ({"inputs": ["layers.99"]}, {"keep_float": ["layers.99"]}):
        with pytest.raises(ValueError, match="no linear layer"):
            rounded(model, **part)


def test_a_kept_layer_keeps_its_weights_and_inputs(model):
    everything = linear_layers(model)
    batch = make_batch(model.config, 1, 12)
    with torch.inference_mode():
        assert torch.equal(rounded(model, embeddings=False, keep_float=everything)(*batch), model(*batch))
    copy = rounded(model, keep_float=everything[:1])
    kept, changed = (dict(copy.named_modules())[name] for name in everything[:2])
    before = dict(model.named_modules())
    assert torch.equal(kept.weight, before[everything[0]].weight) and not kept._forward_pre_hooks
    assert not torch.equal(changed.weight, before[everything[1]].weight) and changed._forward_pre_hooks


def test_input_ranges_and_their_step(model):
    batch = tuple(t.numpy() for t in make_batch(model.config, 1, 12))
    ranges = input_ranges(model, ["bert.pooler.dense"], [batch])["bert.pooler.dense"]
    first = model.bert(*map(torch.from_numpy, batch)).hidden[:, 0]
    low, high = first.min().item(), first.max().item()
    assert ranges["largest"] == pytest.approx(high, abs=1e-3)
    assert ranges["median_step"] == pytest.approx((max(high, 0) - min(low, 0)) / 255, abs=1e-3)
    share = ((first != 0) & (first.abs() < ranges["median_step"] / 2)).float().mean().item()
    assert ranges["median_share_rounded_to_zero"] == pytest.approx(share, abs=0.02)
    assert not model.bert.pooler.dense._forward_pre_hooks

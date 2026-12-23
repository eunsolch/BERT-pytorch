"""Architecture and behaviour of the model, without any reference implementation."""
import math

import pytest
import torch

from bert_pytorch.config import BertConfig
from bert_pytorch.model import BertForPreTraining, BertForSequenceClassification, BertModel, SelfAttention
from tests.inputs import make_batch, pad_right


@pytest.fixture
def config():
    return BertConfig.tiny()


@pytest.fixture
def model(config):
    torch.manual_seed(0)
    return BertModel(config).eval()


def parameters(model):
    return sum(p.numel() for p in model.parameters())


def test_parameter_counts_are_those_of_bert_base():
    with torch.device("meta"):
        base = BertConfig.base(num_labels=4)
        assert parameters(BertModel(base)) == 109_482_240
        assert parameters(BertForSequenceClassification(base)) == 109_485_316
        # The original code had 30,522 more: a second bias in the MLM head.
        assert parameters(BertForPreTraining(base)) == 110_106_428


@pytest.mark.parametrize("batch,length", [(1, 1), (1, 9), (3, 17), (2, 64)])
def test_output_shapes(config, model, batch, length):
    out = model(*make_batch(config, batch, length))
    assert out.hidden.shape == (batch, length, config.hidden_size) and out.pooled.shape == (batch, config.hidden_size)
    assert out.all_hidden is None
    every = model(*make_batch(config, batch, length), return_all_hidden=True).all_hidden
    assert len(every) == config.num_hidden_layers + 1 and torch.equal(every[-1], out.hidden)


def test_head_shapes(config):
    ids, segments, mask = make_batch(config, 2, 12)
    mlm, nsp = BertForPreTraining(config).eval()(ids, segments, mask)
    assert mlm.shape == (2, 12, config.vocab_size) and nsp.shape == (2, 2)
    assert BertForSequenceClassification(config).eval()(ids, segments, mask).shape == (2, config.num_labels)


def test_masks_and_segments_are_optional(config, model):
    ids, _, _ = make_batch(config, 2, 10)
    given = model(ids, torch.zeros_like(ids), torch.ones_like(ids))
    assert torch.equal(model(ids).hidden, given.hidden)


def test_attention_ignores_padding(config):
    torch.manual_seed(0)
    attention = SelfAttention(config).eval()
    x = torch.randn(1, 6, config.hidden_size)
    changed = x.clone()
    changed[:, 4:] = 100.0
    visible = torch.tensor([[True] * 4 + [False] * 2])[:, None, None, :]
    assert torch.equal(attention(x, visible)[:, :4], attention(changed, visible)[:, :4])
    assert not torch.allclose(attention(x, None)[:, :4], attention(changed, None)[:, :4])


@pytest.mark.parametrize("total", [12, 30, 64])
def test_padding_does_not_change_real_tokens(config, model, total):
    ids, segments, mask = make_batch(config, 3, 9)
    plain = model(ids, segments, mask)
    padded = model(*pad_right(ids, segments, mask, total))
    assert (padded.hidden[:, :9] - plain.hidden).abs().max() < 1e-5
    assert (padded.pooled - plain.pooled).abs().max() < 1e-5


def test_padding_content_is_irrelevant(config, model):
    ids, segments, mask = pad_right(*make_batch(config, 2, 9), 14)
    other = ids.clone()
    other[:, 9:] = 7
    assert torch.equal(model(ids, segments, mask).hidden[:, :9], model(other, segments, mask).hidden[:, :9])


def test_attention_is_bidirectional(config, model):
    """A change at the end reaches the first token, and a change at the start reaches the last."""
    ids, _, _ = make_batch(config, 1, 10)
    before = model(ids).hidden
    for changed, seen in ((9, 0), (0, 9)):
        other = ids.clone()
        other[0, changed] = (other[0, changed] + 1) % config.vocab_size
        assert not torch.allclose(model(other).hidden[0, seen], before[0, seen])


def test_segments_and_positions_matter(config, model):
    ids, segments, _ = make_batch(config, 1, 8)
    assert not torch.allclose(model(ids, 1 - segments).hidden, model(ids, segments).hidden)
    same = torch.full((1, 8), 5)
    hidden = model(same).hidden[0]
    assert not torch.allclose(hidden[0], hidden[1])


def test_embedding_is_the_normalised_sum(config, model):
    ids, segments, _ = make_batch(config, 2, 7)
    e = model.embeddings
    total = e.token_embedding.weight[ids] + e.segment_embedding.weight[segments] + e.position_embedding.weight[:7]
    centred = total - total.mean(-1, keepdim=True)
    normalised = centred / (centred.pow(2).mean(-1, keepdim=True) + config.layer_norm_eps).sqrt()
    expected = normalised * e.layer_norm.weight + e.layer_norm.bias
    assert (e(ids, segments) - expected).abs().max() < 1e-5


def test_non_contiguous_inputs(config, model):
    ids, segments, mask = make_batch(config, 4, 12)
    expected = model(ids, segments, mask).hidden
    twisted = [t.t().contiguous().t() for t in (ids, segments, mask)]
    assert not twisted[0].is_contiguous()
    assert torch.equal(model(*twisted).hidden, expected)
    assert torch.equal(model(ids[:, ::2]).hidden, model(ids[:, ::2].contiguous()).hidden)


def test_dropout_acts_in_training_only(config):
    torch.manual_seed(0)
    model = BertForSequenceClassification(BertConfig.tiny(hidden_dropout=0.3, attention_dropout=0.3))
    batch = make_batch(config, 2, 10)
    assert not torch.equal(model(*batch), model(*batch))
    model.eval()
    assert torch.equal(model(*batch), model(*batch))


@pytest.mark.parametrize("name", ["hidden_dropout", "attention_dropout", "classifier_dropout"])
def test_each_dropout_setting_is_used(config, name):
    off = dict(hidden_dropout=0.0, attention_dropout=0.0, classifier_dropout=0.0)
    batch = make_batch(config, 2, 10)
    torch.manual_seed(0)
    model = BertForSequenceClassification(BertConfig.tiny(**{**off, name: 0.5})).train()
    assert not torch.equal(model(*batch), model(*batch))


def test_mlm_output_uses_the_token_embedding(config):
    model = BertForPreTraining(config).eval()
    names = dict(model.named_parameters())
    assert [n for n in names if n.startswith("mlm.") and names[n].shape[0] == config.vocab_size] == ["mlm.bias"]
    ids, segments, mask = make_batch(config, 1, 5)
    before = model(ids, segments, mask)[0]
    unused = next(i for i in range(5, config.vocab_size) if i not in ids)
    with torch.no_grad():
        model.bert.embeddings.token_embedding.weight[unused] += 1.0
    changed = (model(ids, segments, mask)[0] != before).any(0).any(0)
    assert changed[unused] and changed.sum() == 1


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU")
def test_weight_tying_survives_a_move_to_the_apple_gpu(config):
    model = BertForPreTraining(config).eval()
    batch = make_batch(config, 2, 9)
    expected = model(*batch)[0]
    moved = model.to("mps")
    assert parameters(moved) == parameters(BertForPreTraining(config))
    assert (moved(*(t.to("mps") for t in batch))[0].cpu() - expected).abs().max() < 1e-4


def test_initialisation_follows_bert():
    torch.manual_seed(0)
    model = BertForPreTraining(BertConfig.tiny(hidden_size=128, intermediate_size=512, vocab_size=2000))
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)) and module.weight.numel() > 5000:
            assert abs(module.weight.std().item() - 0.02) < 0.002, name
        if isinstance(module, torch.nn.Linear):
            assert module.bias.abs().max() == 0, name
        if isinstance(module, torch.nn.LayerNorm):
            assert module.eps == 1e-12, name


def test_every_parameter_gets_a_finite_gradient(config):
    torch.manual_seed(0)
    model = BertForPreTraining(config)
    ids, _, _ = make_batch(config, 2, config.max_position_embeddings)
    segments = (torch.arange(ids.shape[1]) >= 20).long().expand_as(ids)
    mlm, nsp = model(ids, segments)
    (mlm.logsumexp(-1).mean() + nsp.logsumexp(-1).mean() + mlm[..., 3].mean() - nsp[:, 0].mean()).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name


def test_padding_gets_no_gradient(config):
    model = BertModel(BertConfig.tiny(hidden_dropout=0.0, attention_dropout=0.0))
    ids, segments, mask = make_batch(config, 1, 6)
    ids[:] = 9
    ids, segments, mask = pad_right(ids, segments, mask, 10)
    model(ids, segments, mask).hidden[:, :6].sum().backward()
    assert model.embeddings.token_embedding.weight.grad[0].abs().sum() == 0  # 0 is [PAD]


# --- Inputs that cannot work ----------------------------------------------------------------


def test_a_row_without_visible_tokens_is_refused(config, model):
    ids, segments, mask = make_batch(config, 3, 8)
    mask[1] = 0
    with pytest.raises(ValueError, match="row 1 has no visible token"):
        model(ids, segments, mask)


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda i, s, m: (i[0], s, m), "two dimensions"),
        (lambda i, s, m: (i.float(), s, m), "integer"),
        (lambda i, s, m: (i, s[:, :-1], m), "token_type_ids"),
        (lambda i, s, m: (i, s, m[:1]), "attention_mask"),
        (lambda i, s, m: (i, s, m * 2), "0 and 1"),
        (lambda i, s, m: (i[:, :0], s[:, :0], m[:, :0]), "at least one token"),
        (lambda i, s, m: (i + 10**6, s, m), "vocabulary"),
        (lambda i, s, m: (i - 10**6, s, m), "vocabulary"),
        (lambda i, s, m: (i, s + 2, m), "token_type_ids"),
    ],
)
def test_wrong_inputs_are_explained(config, model, change, message):
    with pytest.raises(ValueError, match=message):
        model(*change(*make_batch(config, 2, 8)))


def test_too_long_inputs_are_explained(config, model):
    with pytest.raises(ValueError, match=f"{config.max_position_embeddings + 1} tokens"):
        model(torch.ones(1, config.max_position_embeddings + 1, dtype=torch.long))


def test_boolean_masks_are_accepted(config, model):
    ids, segments, mask = pad_right(*make_batch(config, 2, 6), 9)
    assert torch.equal(model(ids, segments, mask.bool()).hidden, model(ids, segments, mask).hidden)


def test_attention_matches_the_formula(config):
    torch.manual_seed(1)
    attention = SelfAttention(config).double().eval()
    x = torch.randn(2, 5, config.hidden_size, dtype=torch.float64)
    heads, width = config.num_attention_heads, config.hidden_size // config.num_attention_heads
    expected = torch.zeros_like(x)
    for h in range(heads):
        part = slice(h * width, (h + 1) * width)
        q, k, v = (layer(x)[..., part] for layer in (attention.w_q, attention.w_k, attention.w_v))
        expected[..., part] = torch.softmax(q @ k.mT / math.sqrt(width), -1) @ v
    assert (attention(x, None) - attention.w_o(expected)).abs().max() < 1e-12

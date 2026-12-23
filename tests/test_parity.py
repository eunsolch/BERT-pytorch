"""The same weights and inputs must give the same numbers as Hugging Face's BERT.

Offline: both models are small and get the same random weights. Real checkpoints are compared
in tests/external.
"""
import pytest
import torch

transformers = pytest.importorskip("transformers", reason="the reference implementation is not installed")

from bert_pytorch import model as ours_module  # noqa: E402
from bert_pytorch.config import BertConfig  # noqa: E402
from bert_pytorch.interop import load_hugging_face_weights  # noqa: E402
from bert_pytorch.model import BertForPreTraining, BertForSequenceClassification  # noqa: E402
from tests.inputs import make_batch, pad_right  # noqa: E402
from tests.tolerances import TINY_FLOAT32, TINY_FLOAT64  # noqa: E402

HF_CONFIG = dict(
    vocab_size=128, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
    max_position_embeddings=64, num_labels=3,
)


def reference(cls, attention="eager", seed=0):
    """A Hugging Face model whose every weight is large enough for a mistake to show.

    With BERT's own small start values, a wrong GELU changes the result by less than rounding,
    and zero biases hide a bias that was mapped to the wrong place.
    """
    generator = torch.Generator().manual_seed(seed)
    model = cls(transformers.BertConfig(**HF_CONFIG, attn_implementation=attention)).double().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            noise = torch.randn(p.shape, generator=generator, dtype=torch.float64)
            p.copy_(noise * 0.5 + (name.endswith("weight")) if "LayerNorm" in name else noise * 0.1)
    return model


def same_weights(theirs):
    config = BertConfig.from_hugging_face(theirs.config.to_dict())
    cls = BertForPreTraining if isinstance(theirs, transformers.BertForPreTraining) else BertForSequenceClassification
    model = cls(config).to(next(theirs.parameters()).dtype).eval()
    load_hugging_face_weights(model, theirs.state_dict())
    return model


def stages(ours, theirs, batch):
    """{stage: (our tensor, their tensor)} from the embeddings to the logits."""
    ids, segments, mask = batch
    with torch.no_grad():
        mine = ours.bert(ids, segments, mask, return_all_hidden=True)
        other = theirs.bert(ids, token_type_ids=segments, attention_mask=mask, output_hidden_states=True)
        found = {f"hidden {i}" if i else "embeddings": pair for i, pair in enumerate(zip(mine.all_hidden, other.hidden_states))}
        assert len(mine.all_hidden) == len(other.hidden_states) == HF_CONFIG["num_hidden_layers"] + 1
        found["pooled"] = (mine.pooled, other.pooler_output)
        out = theirs(ids, token_type_ids=segments, attention_mask=mask)
        if isinstance(ours, BertForPreTraining):
            mlm, nsp = ours(ids, segments, mask)
            found |= {"mlm logits": (mlm, out.prediction_logits), "nsp logits": (nsp, out.seq_relationship_logits)}
        else:
            found["class logits"] = (ours(ids, segments, mask), out.logits)
    return found


def differences(ours, theirs, batch):
    return {name: (a - b).abs().max().item() for name, (a, b) in stages(ours, theirs, batch).items()}


def batches():
    config = BertConfig.tiny()
    ids, segments, mask = make_batch(config, 3, 20)
    uneven = mask.clone()
    uneven[0, 5:], uneven[2, 1:] = 0, 0
    return {
        "full": (ids, segments, mask),
        "padded": pad_right(ids, segments, mask, 33),
        "uneven": (ids, segments, uneven),
        "one token": make_batch(config, 1, 1),
        "longest": make_batch(config, 2, 64),
    }


HEADS = [transformers.BertForPreTraining, transformers.BertForSequenceClassification]


@pytest.mark.parametrize("case", batches())
@pytest.mark.parametrize("cls", HEADS, ids=["pretraining", "classification"])
@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@pytest.mark.parametrize("dtype,limit", [(torch.float64, TINY_FLOAT64), (torch.float32, TINY_FLOAT32)], ids=["float64", "float32"])
def test_every_stage_matches_the_reference(cls, attention, dtype, limit, case):
    theirs = reference(cls, attention).to(dtype)
    for stage, difference in differences(same_weights(theirs), theirs, batches()[case]).items():
        assert difference <= limit, stage


def test_the_reference_is_plain_pytorch():
    """Newer versions can replace GELU with a kernel downloaded from the Hub."""
    theirs = reference(transformers.BertForPreTraining)
    assert not getattr(theirs, "use_kernels", False)
    assert not [n for n, m in theirs.named_modules() if "_kernel_repo" in vars(m)]


# --- The comparison must notice the mistakes that the original code made --------------------


def set_eps(model, monkeypatch):
    for m in model.modules():
        if isinstance(m, torch.nn.LayerNorm):
            m.eps = 1e-5


def use_relu(model, monkeypatch):
    monkeypatch.setattr(ours_module.F, "gelu", torch.nn.functional.relu)


def use_tanh_gelu(model, monkeypatch):
    exact = torch.nn.functional.gelu
    monkeypatch.setattr(ours_module.F, "gelu", lambda x: exact(x, approximate="tanh"))


def ignore_mask(model, monkeypatch):
    forward = ours_module.SelfAttention.forward
    monkeypatch.setattr(ours_module.SelfAttention, "forward", lambda self, x, visible=None: forward(self, x))


def double_mlm_bias(model, monkeypatch):
    model.mlm.bias.data *= 2


@pytest.mark.parametrize("mistake", [set_eps, use_relu, use_tanh_gelu, ignore_mask, double_mlm_bias])
def test_known_mistakes_are_detected(mistake, monkeypatch):
    theirs = reference(transformers.BertForPreTraining).float()
    ours = same_weights(theirs)
    batch = batches()["padded"]
    assert max(differences(ours, theirs, batch).values()) <= TINY_FLOAT32
    expected = {name: b for name, (_, b) in stages(ours, theirs, batch).items()}
    mistake(ours, monkeypatch)
    with torch.no_grad():
        ids, segments, mask = batch
        found = dict(zip(("mlm logits", "nsp logits"), ours(ids, segments, mask)))
    assert max((found[name] - expected[name]).abs().max().item() for name in found) > TINY_FLOAT32


@pytest.mark.parametrize("cls", HEADS, ids=["pretraining", "classification"])
def test_gradients_match_the_reference(cls):
    theirs = reference(cls)
    ours = same_weights(theirs)
    ids, segments, mask = batches()["padded"]
    a = ours(ids, segments, mask)
    b = theirs(ids, token_type_ids=segments, attention_mask=mask)
    a = a if isinstance(a, tuple) else (a,)
    b = (b.prediction_logits, b.seq_relationship_logits) if len(a) == 2 else (b.logits,)
    sum((t * torch.sin(torch.arange(t.numel(), dtype=t.dtype)).view(t.shape)).sum() for t in a).backward()
    sum((t * torch.sin(torch.arange(t.numel(), dtype=t.dtype)).view(t.shape)).sum() for t in b).backward()
    pairs = [
        (ours.bert.embeddings.token_embedding.weight, theirs.bert.embeddings.word_embeddings.weight),
        (ours.bert.layers[0].attn.w_q.weight, theirs.bert.encoder.layer[0].attention.self.query.weight),
        (ours.bert.layers[1].ffn.linear2.bias, theirs.bert.encoder.layer[1].output.dense.bias),
        (ours.bert.pooler.dense.weight, theirs.bert.pooler.dense.weight),
    ]
    for mine, other in pairs:
        # Padding rows differ on purpose: Hugging Face freezes the [PAD] embedding, we do not.
        g, h = mine.grad[1:], other.grad[1:]
        assert (g - h).abs().max() <= 1e-9 * max(1.0, h.abs().max().item())

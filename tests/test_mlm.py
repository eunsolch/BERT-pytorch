"""Masked language modelling: which tokens are selected and what happens to them."""
import pytest
import torch

from bert_pytorch.data.mlm import IGNORE, mask_tokens, mlm_loss

CLS, SEP, PAD, MASK, VOCAB = 1, 2, 0, 3, 1000


def batch(rows=400, length=128):
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(10, VOCAB, (rows, length), generator=generator)
    ids[:, 0], ids[:, 60], ids[:, 100], ids[:, 101:] = CLS, SEP, SEP, PAD
    return ids, (ids == CLS) | (ids == SEP) | (ids == PAD)


def masked(ids, special, seed=0, **options):
    generator = torch.Generator().manual_seed(seed)
    return mask_tokens(ids, special, mask_token_id=MASK, vocab_size=VOCAB, generator=generator, **options)


def test_fifteen_percent_are_selected_and_treated_80_10_10():
    ids, special = batch()
    inputs, labels = masked(ids, special)
    selected = labels != IGNORE
    n = selected.sum().item()
    assert abs(n / (~special).sum().item() - 0.15) < 0.01
    replaced = (inputs == MASK) & selected
    kept = (inputs == ids) & selected
    other = selected & ~replaced & ~kept
    assert abs(replaced.sum().item() / n - 0.8) < 0.02
    assert abs(kept.sum().item() / n - 0.1) < 0.02
    assert abs(other.sum().item() / n - 0.1) < 0.02
    assert len(inputs[other].unique()) > 200


def test_labels_hold_the_original_tokens_and_nothing_else_changes():
    ids, special = batch()
    inputs, labels = masked(ids, special)
    selected = labels != IGNORE
    assert torch.equal(labels[selected], ids[selected]) and torch.equal(inputs[~selected], ids[~selected])


def test_special_tokens_and_padding_are_never_selected():
    ids, special = batch()
    inputs, labels = masked(ids, special, probability=1.0)
    assert (labels[special] == IGNORE).all() and torch.equal(inputs[special], ids[special])
    assert (labels[~special] != IGNORE).all()


def test_the_requested_probability_is_used():
    ids, special = batch()
    for probability in (0.0, 0.3, 0.99):
        share = (masked(ids, special, probability=probability)[1] != IGNORE).sum() / (~special).sum()
        assert abs(share.item() - probability) < 0.015


def test_the_input_is_left_alone():
    ids, special = batch(4)
    before = ids.clone()
    inputs, _ = masked(ids, special, probability=1.0)
    assert torch.equal(ids, before) and not torch.equal(inputs, before)


def test_the_same_seed_gives_the_same_masks():
    ids, special = batch(8)
    assert all(torch.equal(a, b) for a, b in zip(masked(ids, special, seed=5), masked(ids, special, seed=5)))
    assert not torch.equal(masked(ids, special, seed=5)[0], masked(ids, special, seed=6)[0])


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU")
def test_masks_on_the_gpu_equal_those_on_the_cpu():
    ids, special = batch(8)
    there = masked(ids.to("mps"), special.to("mps"))
    assert there[0].device.type == "mps"
    assert all(torch.equal(a.cpu(), b) for a, b in zip(there, masked(ids, special)))


def test_wrong_probability_is_refused():
    with pytest.raises(ValueError, match="probability"):
        masked(*batch(1), probability=1.5)


def test_loss_is_the_mean_over_selected_tokens():
    logits = torch.randn(2, 5, 7, requires_grad=True)
    labels = torch.full((2, 5), IGNORE)
    labels[0, 1], labels[1, 4] = 3, 6
    expected = -(logits[0, 1].log_softmax(-1)[3] + logits[1, 4].log_softmax(-1)[6]) / 2
    assert torch.allclose(mlm_loss(logits, labels), expected)


def test_loss_without_selected_tokens_is_zero_and_harmless():
    logits = torch.randn(2, 5, 7, requires_grad=True)
    loss = mlm_loss(logits, torch.full((2, 5), IGNORE))
    loss.backward()
    assert loss.item() == 0.0 and logits.grad.abs().sum() == 0

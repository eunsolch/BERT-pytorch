"""Masked language modelling (Devlin et al., 2018, section 3.1)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE = -100  # label of tokens that are not to be predicted


def mask_tokens(input_ids, special_tokens_mask, *, mask_token_id, vocab_size, probability=0.15, generator=None):
    """Select tokens for prediction. Returns ``(inputs, labels)`` and leaves ``input_ids`` alone.

    Each token is selected with ``probability``. Of the selected tokens 80% become [MASK], 10% a
    random token and 10% stay as they are. ``special_tokens_mask`` is true for [CLS], [SEP] and
    padding, which are never selected. The random token may be any entry of the vocabulary, as
    in the original code.

    Random numbers are drawn on the generator's device, so a CPU generator gives the same masks
    for tensors on any device.
    """
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability must be from 0 to 1, got {probability}")
    where = generator.device if generator is not None else input_ids.device

    def uniform():
        return torch.rand(input_ids.shape, generator=generator, device=where).to(input_ids.device)

    selected = (uniform() < probability) & ~special_tokens_mask.bool()
    action = uniform()
    random_ids = torch.randint(vocab_size, input_ids.shape, generator=generator, device=where).to(input_ids)
    inputs = torch.where(selected & (action < 0.8), mask_token_id, input_ids)
    inputs = torch.where(selected & (action >= 0.8) & (action < 0.9), random_ids, inputs)
    return inputs, torch.where(selected, input_ids, IGNORE)


def mlm_loss(logits, labels):
    """Mean cross-entropy over the selected tokens, or 0 if there are none (PyTorch would give NaN)."""
    total = F.cross_entropy(logits.flatten(0, -2), labels.flatten(), ignore_index=IGNORE, reduction="sum")
    return total / (labels != IGNORE).sum().clamp(min=1)

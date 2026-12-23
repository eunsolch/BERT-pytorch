"""Small random inputs shared by the tests."""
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

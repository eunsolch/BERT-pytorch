"""BERT: a bidirectional Transformer encoder with its pretraining and classification heads.

Shapes: ``B`` sequences in the batch, ``L`` tokens each, ``D`` hidden size.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from .config import BertConfig


class BertOutput(NamedTuple):
    hidden: torch.Tensor  # (B, L, D), after the last layer
    pooled: torch.Tensor  # (B, D), from the first token
    all_hidden: tuple[torch.Tensor, ...] | None  # embeddings, then the output of every layer


def check_inputs(config: BertConfig, input_ids, token_type_ids=None, attention_mask=None) -> None:
    """Refuse inputs that would fail later without an explanation, or give wrong numbers."""
    if input_ids.dim() != 2:
        raise ValueError(f"input_ids needs two dimensions (batch, length), got shape {tuple(input_ids.shape)}")
    if input_ids.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"input_ids must be integers, got {input_ids.dtype}")
    length = input_ids.shape[1]
    if 0 in input_ids.shape:
        raise ValueError(f"input_ids needs at least one token, got shape {tuple(input_ids.shape)}")
    if length > config.max_position_embeddings:
        raise ValueError(f"{length} tokens are more than the {config.max_position_embeddings} positions of this model")
    for name, t in (("token_type_ids", token_type_ids), ("attention_mask", attention_mask)):
        if t is not None and t.shape != input_ids.shape:
            raise ValueError(f"{name} has shape {tuple(t.shape)}, but input_ids has {tuple(input_ids.shape)}")
    if input_ids.min() < 0 or input_ids.max() >= config.vocab_size:
        raise ValueError(f"input_ids contains ids outside the vocabulary of {config.vocab_size}")
    if token_type_ids is not None and (token_type_ids.min() < 0 or token_type_ids.max() >= config.type_vocab_size):
        raise ValueError(f"token_type_ids must be from 0 to {config.type_vocab_size - 1}")
    if attention_mask is not None:
        if attention_mask.dtype != torch.bool and not ((attention_mask == 0) | (attention_mask == 1)).all():
            raise ValueError("attention_mask may contain only 0 and 1")
        empty = (~attention_mask.bool().any(dim=1)).nonzero()
        if len(empty):
            # A softmax over no tokens has no value. Libraries return zeros, an average or NaN.
            raise ValueError(f"attention_mask row {empty[0].item()} has no visible token")


class Embeddings(nn.Module):
    """Sum of token, segment and position embeddings, then LayerNorm and dropout."""

    def __init__(self, config: BertConfig):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.segment_embedding = nn.Embedding(config.type_vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, input_ids, token_type_ids):
        positions = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.segment_embedding(token_type_ids) + self.position_embedding(positions)
        return self.dropout(self.layer_norm(x))


class SelfAttention(nn.Module):
    """Multi-head attention in which every token sees every visible token, before and after it."""

    def __init__(self, config: BertConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_size = config.hidden_size // config.num_attention_heads
        self.w_q = nn.Linear(config.hidden_size, config.hidden_size)
        self.w_k = nn.Linear(config.hidden_size, config.hidden_size)
        self.w_v = nn.Linear(config.hidden_size, config.hidden_size)
        self.w_o = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.attention_dropout)

    def forward(self, x, visible=None):
        """``visible`` is a boolean ``(B, 1, 1, L)`` mask of the tokens that may be attended to."""
        batch, length, width = x.shape

        def heads(t):  # (B, L, D) -> (B, heads, L, head size)
            return t.view(batch, length, self.num_heads, self.head_size).transpose(1, 2)

        q, k, v = heads(self.w_q(x)), heads(self.w_k(x)), heads(self.w_v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_size)
        if visible is not None:
            # -inf removes a token completely. If a whole row were hidden this would give NaN,
            # which is why check_inputs refuses such rows.
            scores = scores.masked_fill(~visible, float("-inf"))
        weights = self.dropout(scores.softmax(dim=-1))
        return self.w_o((weights @ v).transpose(1, 2).reshape(batch, length, width))


class FeedForward(nn.Module):
    def __init__(self, config: BertConfig):
        super().__init__()
        self.linear1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.linear2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x):
        return self.linear2(F.gelu(self.linear1(x)))


class EncoderLayer(nn.Module):
    """Attention and feed-forward, each followed by dropout, a residual connection and LayerNorm."""

    def __init__(self, config: BertConfig):
        super().__init__()
        self.attn = SelfAttention(config)
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.ffn = FeedForward(config)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, x, visible=None):
        x = self.layer_norm1(x + self.dropout(self.attn(x, visible)))
        return self.layer_norm2(x + self.dropout(self.ffn(x)))


class Pooler(nn.Module):
    """The state of the first token, [CLS], as a summary of the sequence."""

    def __init__(self, config: BertConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, hidden):
        return torch.tanh(self.dense(hidden[:, 0]))


def initialise(module: nn.Module, std: float) -> None:
    """Small normal weights and zero biases, as in Hugging Face's BERT.

    Google's code also redraws weights beyond two standard deviations.
    """
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=std)
    if isinstance(module, nn.Linear):
        nn.init.zeros_(module.bias)


class BertModel(nn.Module):
    """The encoder with its pooler, without a task head."""

    def __init__(self, config: BertConfig):
        super().__init__()
        self.config = config
        self.embeddings = Embeddings(config)
        self.layers = nn.ModuleList(EncoderLayer(config) for _ in range(config.num_hidden_layers))
        self.pooler = Pooler(config)
        self.apply(lambda module: initialise(module, config.initializer_range))

    def forward(self, input_ids, token_type_ids=None, attention_mask=None, *, return_all_hidden=False) -> BertOutput:
        """``attention_mask`` is 1 for real tokens and 0 for padding. Without it all tokens are real."""
        if not torch.compiler.is_exporting():  # an exported graph cannot raise; the ONNX wrapper checks instead
            check_inputs(self.config, input_ids, token_type_ids, attention_mask)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        visible = None if attention_mask is None else attention_mask.bool()[:, None, None, :]
        x = self.embeddings(input_ids, token_type_ids)
        every = [x]
        for layer in self.layers:
            x = layer(x, visible)
            every.append(x)
        return BertOutput(x, self.pooler(x), tuple(every) if return_all_hidden else None)


class MaskedLanguageModelHead(nn.Module):
    """Scores for every vocabulary entry. The output matrix is the token embedding itself."""

    def __init__(self, config: BertConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, hidden, token_embedding):
        # Taking the matrix as an argument ties the weights without a second reference to keep in step.
        return F.linear(self.layer_norm(F.gelu(self.dense(hidden))), token_embedding, self.bias)


class BertForPreTraining(nn.Module):
    """Masked language modelling and next sentence prediction. NSP label 0 means "is next"."""

    def __init__(self, config: BertConfig):
        super().__init__()
        self.config = config
        self.bert = BertModel(config)
        self.mlm = MaskedLanguageModelHead(config)
        self.nsp = nn.Linear(config.hidden_size, 2)
        for head in (self.mlm, self.nsp):
            head.apply(lambda module: initialise(module, config.initializer_range))

    def forward(self, input_ids, token_type_ids=None, attention_mask=None):
        out = self.bert(input_ids, token_type_ids, attention_mask)
        return self.mlm(out.hidden, self.bert.embeddings.token_embedding.weight), self.nsp(out.pooled)


class BertForSequenceClassification(nn.Module):
    """One label per sequence, from the pooled [CLS] state."""

    def __init__(self, config: BertConfig):
        super().__init__()
        self.config = config
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(
            config.hidden_dropout if config.classifier_dropout is None else config.classifier_dropout
        )
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        initialise(self.classifier, config.initializer_range)

    def forward(self, input_ids, token_type_ids=None, attention_mask=None):
        return self.classifier(self.dropout(self.bert(input_ids, token_type_ids, attention_mask).pooled))

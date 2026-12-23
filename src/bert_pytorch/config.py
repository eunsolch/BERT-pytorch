"""Model settings. Every value is explicit, and impossible combinations are refused."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass


@dataclass(frozen=True)
class BertConfig:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    max_position_embeddings: int
    type_vocab_size: int = 2
    hidden_dropout: float = 0.1
    attention_dropout: float = 0.1
    classifier_dropout: float | None = None  # None means the same as hidden_dropout
    layer_norm_eps: float = 1e-12
    initializer_range: float = 0.02
    pad_token_id: int = 0
    num_labels: int = 2

    def __post_init__(self):
        for name in (
            "vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size",
            "max_position_embeddings", "type_vocab_size", "num_labels",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        for name in ("hidden_dropout", "attention_dropout", "classifier_dropout"):
            value = getattr(self, name)
            if value is None and name == "classifier_dropout":
                continue
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be at least 0 and below 1, got {value!r}")
        for name in ("layer_norm_eps", "initializer_range"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)!r}")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError(
                f"hidden_size {self.hidden_size} is not divisible by num_attention_heads {self.num_attention_heads}"
            )
        if not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError(f"pad_token_id {self.pad_token_id} is outside the vocabulary of {self.vocab_size}")

    @classmethod
    def base(cls, **changes) -> BertConfig:
        """BERT-base, uncased: 12 layers, 768 wide."""
        return cls(**{**dict(
            vocab_size=30522, hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
            intermediate_size=3072, max_position_embeddings=512,
        ), **changes})

    @classmethod
    def tiny(cls, **changes) -> BertConfig:
        """Small enough for tests on any machine. It is not a useful language model."""
        return cls(**{**dict(
            vocab_size=128, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            intermediate_size=64, max_position_embeddings=64,
        ), **changes})

    @classmethod
    def from_hugging_face(cls, values: dict) -> BertConfig:
        """Translate a Hugging Face ``config.json``. Refuse what this model would compute differently."""
        required = {"model_type": "bert", "hidden_act": "gelu"}
        optional = {"position_embedding_type": "absolute", "is_decoder": False, "add_cross_attention": False}
        for name, expected in {**required, **optional}.items():
            found = values.get(name, None if name in required else expected)
            if found != expected:
                raise ValueError(f"{name}={found!r} is not supported, only {expected!r}")
        labels = values.get("id2label")
        return cls(
            vocab_size=values["vocab_size"],
            hidden_size=values["hidden_size"],
            num_hidden_layers=values["num_hidden_layers"],
            num_attention_heads=values["num_attention_heads"],
            intermediate_size=values["intermediate_size"],
            max_position_embeddings=values["max_position_embeddings"],
            type_vocab_size=values["type_vocab_size"],
            hidden_dropout=values["hidden_dropout_prob"],
            attention_dropout=values["attention_probs_dropout_prob"],
            classifier_dropout=values.get("classifier_dropout"),
            layer_norm_eps=values["layer_norm_eps"],
            initializer_range=values.get("initializer_range", 0.02),
            pad_token_id=values.get("pad_token_id", 0),
            num_labels=len(labels) if labels else values.get("num_labels", 2),
        )

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

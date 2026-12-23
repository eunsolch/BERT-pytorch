"""One training loop for pretraining and classification.

    python -m bert_pytorch.training          # a software test on a tiny corpus, offline

Losses and metrics are sums divided by what they count, tokens or sequences, and never averages
of batch averages. The order of the data, the masks and dropout depend only on the seed and the
position in the run, so an interrupted run continues exactly.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .data.mlm import IGNORE, mask_tokens

Batch = dict[str, torch.Tensor]


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int
    batch_size: int  # sequences per forward pass
    learning_rate: float
    accumulation: int = 1  # forward passes per optimiser step
    warmup: float = 0.1  # share of all steps
    schedule: str = "linear"  # after warm-up: "linear" to zero, or "constant"
    weight_decay: float = 0.01
    clip_norm: float = 1.0
    seed: int = 0
    device: str = "auto"
    precision: str = "fp32"  # or "bf16", through autocast

    def __post_init__(self):
        for name in ("epochs", "batch_size", "accumulation"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer, got {getattr(self, name)!r}")
        if not 0 <= self.warmup < 1:
            raise ValueError(f"warmup is a share of all steps, from 0 to below 1, got {self.warmup}")
        for name in ("learning_rate", "clip_norm"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.schedule not in ("linear", "constant"):
            raise ValueError(f"unknown schedule {self.schedule!r}; use 'linear' or 'constant'")
        if self.precision not in ("fp32", "bf16"):
            raise ValueError(f"precision {self.precision!r} is not supported; use 'fp32' or 'bf16' (fp16 needs loss scaling)")


def pick_device(name: str) -> torch.device:
    """``"auto"`` takes a GPU if there is one. A device that was asked for by name must exist."""
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    if name == "auto":
        return torch.device(next(kind for kind, there in available.items() if there))
    device = torch.device(name)
    if not available.get(device.type, False):
        raise ValueError(f"{name} is not available on this machine")
    return device


def learning_rate_factor(step: int, total: int, warmup: float, schedule: str) -> float:
    rising = round(warmup * total)
    if step < rising:
        return (step + 1) / rising
    return 1.0 if schedule == "constant" else max(0.0, (total - step) / max(1, total - rising + 1))


def parameter_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Biases and LayerNorm are not decayed, as in the original BERT optimiser."""
    free = [p for n, p in model.named_parameters() if n.endswith("bias") or "layer_norm" in n]
    kept = {id(p) for p in free}
    decayed = [p for p in model.parameters() if id(p) not in kept]
    return [{"params": decayed, "weight_decay": weight_decay}, {"params": free, "weight_decay": 0.0}]


# --- Tasks: what is predicted and how it is counted -----------------------------------------


class Classification:
    objectives = ("loss",)

    def prepare(self, batch: Batch, generator) -> Batch:
        return batch

    def counts(self, batch: Batch) -> dict[str, torch.Tensor]:
        return {"loss": torch.tensor(len(batch["labels"]))}

    def statistics(self, output, batch: Batch) -> dict:
        labels = batch["labels"]
        n = torch.tensor(len(labels))
        return {
            "loss": (F.cross_entropy(output, labels, reduction="sum"), n),
            "accuracy": ((output.argmax(-1) == labels).sum(), n),
        }


class PreTraining:
    """Sum of the MLM loss per predicted token and the NSP loss per pair, as in the paper."""

    objectives = ("mlm_loss", "nsp_loss")

    def __init__(self, mask_id: int, vocab_size: int, probability: float = 0.15):
        self.mask_id, self.vocab_size, self.probability = mask_id, vocab_size, probability

    def prepare(self, batch: Batch, generator) -> Batch:
        inputs, labels = mask_tokens(
            batch["input_ids"], batch["special_tokens_mask"], mask_token_id=self.mask_id, vocab_size=self.vocab_size,
            probability=self.probability, generator=generator,
        )
        return {**batch, "input_ids": inputs, "mlm_labels": labels}

    def counts(self, batch: Batch) -> dict[str, torch.Tensor]:
        return {"mlm_loss": (batch["mlm_labels"] != IGNORE).sum(), "nsp_loss": torch.tensor(len(batch["nsp_labels"]))}

    def statistics(self, output, batch: Batch) -> dict:
        (mlm, nsp), tokens, pairs = output, batch["mlm_labels"], batch["nsp_labels"]
        chosen, n = (tokens != IGNORE).sum(), torch.tensor(len(pairs))
        mlm_sum = F.cross_entropy(mlm.flatten(0, 1), tokens.flatten(), ignore_index=IGNORE, reduction="sum")
        return {
            "mlm_loss": (mlm_sum, chosen),
            "nsp_loss": (F.cross_entropy(nsp, pairs, reduction="sum"), n),
            "mlm_accuracy": ((mlm.argmax(-1) == tokens).sum(), chosen),
            "nsp_accuracy": ((nsp.argmax(-1) == pairs).sum(), n),
        }


class Totals:
    """Running sums. A mean over nothing is reported as 0."""

    def __init__(self):
        self.sums: dict[str, list[float]] = {}

    def add(self, statistics: dict) -> None:
        for name, (value, count) in statistics.items():
            entry = self.sums.setdefault(name, [0.0, 0])
            entry[0] += float(value.detach())
            entry[1] += int(count)

    def means(self, objectives) -> dict[str, float]:
        means = {name: value / count if count else 0.0 for name, (value, count) in self.sums.items()}
        return {"loss": sum(means[name] for name in objectives), **means}


def _seeded(*numbers: int) -> torch.Generator:
    """A generator for one place in the run. The numbers are mixed so that places do not overlap."""
    seed = 0
    for n in numbers:
        seed = (seed * 1_000_003 + n + 1) % (2**63 - 1)
    return torch.Generator().manual_seed(seed)


def _rows(data: Batch, index) -> Batch:
    return {name: column[index] for name, column in data.items()}


def _inputs(batch: Batch):
    return batch["input_ids"], batch["token_type_ids"], batch["attention_mask"]


@torch.no_grad()
def evaluate(model: nn.Module, task, data: Batch, *, batch_size: int, seed: int) -> dict[str, float]:
    """Metrics on ``data``. Masks are drawn once for the whole set, so every call sees the same ones."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    data, totals = task.prepare(data, _seeded(seed, 1)), Totals()
    for start in range(0, len(data["input_ids"]), batch_size):
        batch = {k: v.to(device) for k, v in _rows(data, slice(start, start + batch_size)).items()}
        totals.add(task.statistics(model(*_inputs(batch)), batch))
    model.train(was_training)
    return totals.means(task.objectives)


class Trainer:
    """Trains ``model`` on ``train`` and measures ``validation`` after every epoch.

    ``train`` and ``validation`` are dictionaries of tensors with one row per sequence.
    """

    def __init__(self, model: nn.Module, task, train: Batch, validation: Batch, config: TrainingConfig):
        self.device = pick_device(config.device)
        if config.precision == "bf16" and not (
            self.device.type == "cpu" or (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        ):
            raise ValueError(f"bf16 training is not supported on {self.device.type} here; use precision='fp32'")
        self.model, self.task, self.train, self.validation, self.config = model.to(self.device), task, train, validation, config
        self.rows_per_step = config.batch_size * config.accumulation
        self.steps_per_epoch = -(-len(train["input_ids"]) // self.rows_per_step)
        total = self.steps_per_epoch * config.epochs
        self.optimizer = torch.optim.AdamW(parameter_groups(model, config.weight_decay), lr=config.learning_rate, eps=1e-6)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: learning_rate_factor(step, total, config.warmup, config.schedule)
        )
        self.epoch, self.history = 0, []

    def fit(self, *, until_epoch: int | None = None, best_path: str | Path | None = None) -> list[dict]:
        """Run the remaining epochs. The epoch with the lowest validation loss is saved to ``best_path``."""
        last = self.config.epochs if until_epoch is None else until_epoch
        if last > self.config.epochs:
            raise ValueError(f"until_epoch is {last}, but the schedule was planned for {self.config.epochs} epochs")
        while self.epoch < last:
            trained = self._train_epoch()
            validated = evaluate(
                self.model, self.task, self.validation, batch_size=self.config.batch_size, seed=self.config.seed
            )
            self.epoch += 1
            self.history.append({"epoch": self.epoch, "train": trained, "validation": validated})
            if best_path and validated["loss"] == min(e["validation"]["loss"] for e in self.history):
                self.save(best_path)
        return self.history

    def _train_epoch(self) -> dict[str, float]:
        self.model.train()
        rows, totals = len(self.train["input_ids"]), Totals()
        order = torch.randperm(rows, generator=_seeded(self.config.seed, 2, self.epoch))
        for step in range(self.steps_per_epoch):
            chosen = order[step * self.rows_per_step : (step + 1) * self.rows_per_step]
            batch = self.task.prepare(_rows(self.train, chosen), _seeded(self.config.seed, 3, self.epoch, step))
            totals_of_step = self.task.counts(batch)
            torch.manual_seed(_seeded(self.config.seed, 4, self.epoch, step).initial_seed())  # dropout
            for start in range(0, len(chosen), self.config.batch_size):
                part = {k: v.to(self.device) for k, v in _rows(batch, slice(start, start + self.config.batch_size)).items()}
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.config.precision == "bf16"):
                    output = self.model(*_inputs(part))
                output = tuple(o.float() for o in output) if isinstance(output, tuple) else output.float()
                statistics = self.task.statistics(output, part)
                # Divide by the count of the whole step, so that accumulation equals one large batch.
                loss = sum(statistics[name][0] / totals_of_step[name].clamp(min=1).item() for name in self.task.objectives)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"the loss is {loss.item()} in epoch {self.epoch + 1}, step {step + 1}")
                loss.backward()
                totals.add(statistics)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.clip_norm)
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
        return totals.means(self.task.objectives)

    def save(self, path: str | Path) -> None:
        torch.save({
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "epoch": self.epoch,
            "history": self.history,
            "model_config": self.model.config.to_dict(),
            "training_config": self._plan(),
        }, path)

    def _plan(self) -> dict:
        """What must be equal for an exact continuation. The device may change."""
        settings = {k: v for k, v in dataclasses.asdict(self.config).items() if k != "device"}
        return {**settings, "training_rows": len(self.train["input_ids"])}

    def load(self, path: str | Path) -> None:
        """Continue from ``path``. The model and the training settings must be the same."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        for kind, mine in (("model_config", self.model.config.to_dict()), ("training_config", self._plan())):
            changed = [f"{k}: {saved[kind].get(k)} there, {v} here" for k, v in mine.items() if saved[kind].get(k) != v]
            if changed:
                raise ValueError(f"the checkpoint was made with other settings ({'; '.join(changed)})")
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.scheduler.load_state_dict(saved["scheduler"])
        self.epoch, self.history = saved["epoch"], saved["history"]


def main() -> None:
    from .config import BertConfig
    from .data.toy import toy_pretraining_data
    from .model import BertForPreTraining

    print("Software test on a tiny corpus. The numbers say nothing about language understanding.")
    toy = toy_pretraining_data(seed=0)
    torch.manual_seed(0)
    model = BertForPreTraining(BertConfig.tiny(vocab_size=toy.vocab_size))
    config = TrainingConfig(epochs=100, batch_size=8, learning_rate=3e-3, device="cpu")
    task = PreTraining(toy.mask_id, toy.vocab_size)
    for e in Trainer(model, task, toy.train, toy.validation, config).fit():
        if e["epoch"] % 20 == 0 or e["epoch"] == 1:
            show = " ".join(f"{k} {v:.3f}" for k, v in e["train"].items())
            print(f"epoch {e['epoch']:>2}  train: {show}  validation loss: {e['validation']['loss']:.3f}")


if __name__ == "__main__":
    main()

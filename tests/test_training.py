"""The training loop. The runs are far too small to say anything about language."""
import math

import pytest
import torch

from bert_pytorch.config import BertConfig
from bert_pytorch.data.mlm import IGNORE
from bert_pytorch.data.toy import toy_pretraining_data
from bert_pytorch.model import BertForPreTraining, BertForSequenceClassification
from bert_pytorch.training import (
    Classification,
    PreTraining,
    Trainer,
    TrainingConfig,
    evaluate,
    learning_rate_factor,
    parameter_groups,
    pick_device,
)

QUIET = dict(hidden_dropout=0.0, attention_dropout=0.0)


@pytest.fixture(scope="module")
def toy():
    return toy_pretraining_data(seed=0)


def pretraining(toy, model=None, **options):
    torch.manual_seed(0)
    model = model or BertForPreTraining(BertConfig.tiny(vocab_size=toy.vocab_size, **QUIET))
    config = TrainingConfig(**{**dict(epochs=2, batch_size=8, learning_rate=3e-3, device="cpu"), **options})
    return Trainer(model, PreTraining(toy.mask_id, toy.vocab_size), toy.train, toy.validation, config)


def separable(rows, seed=0):
    """Class = which of two tokens appears. Any working classifier learns this."""
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(10, 100, (rows, 12), generator=generator)
    labels = torch.randint(0, 2, (rows,), generator=generator)
    ids[:, 0], ids[:, 5] = 1, 5 + labels
    return {"input_ids": ids, "token_type_ids": torch.zeros_like(ids), "attention_mask": torch.ones_like(ids), "labels": labels}


# --- Learning -------------------------------------------------------------------------------


def test_smoke_pretraining_learns_the_toy_corpus(toy):
    """Proves that data, model, losses and optimiser work together, and nothing more."""
    trainer = pretraining(toy, epochs=100)
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    history = trainer.fit()
    last = history[-1]["train"]
    assert last["mlm_loss"] < 0.7 * history[0]["train"]["mlm_loss"] and last["nsp_loss"] < 0.3
    # Below the entropy of the word frequencies. That alone does not prove the use of context.
    share = torch.bincount(toy.train["input_ids"][~toy.train["special_tokens_mask"]]).float()
    share = share[share > 0] / share.sum()
    assert last["mlm_loss"] < -(share * share.log()).sum().item()
    assert all(math.isfinite(v) for epoch in history for part in ("train", "validation") for v in epoch[part].values())
    unchanged = [k for k, v in trainer.model.state_dict().items() if torch.equal(v, before[k])]
    assert unchanged == []


def test_smoke_classification_learns_a_separable_problem():
    torch.manual_seed(0)
    model = BertForSequenceClassification(BertConfig.tiny(**QUIET))
    config = TrainingConfig(epochs=8, batch_size=16, learning_rate=3e-3, device="cpu")
    history = Trainer(model, Classification(), separable(256), separable(64, seed=1), config).fit()
    assert history[-1]["validation"]["accuracy"] > 0.95


# --- Metrics are weighted by what they count ------------------------------------------------


def test_metrics_do_not_depend_on_the_batch_size(toy):
    trainer = pretraining(toy)
    results = [evaluate(trainer.model, trainer.task, toy.validation, batch_size=b, seed=0) for b in (1, 3, 1000)]
    for other in results[1:]:
        assert other == pytest.approx(results[0], rel=1e-5)


def test_token_metrics_count_tokens_not_batches():
    """Two batches, with 1 and 9 predicted tokens: the mean is over 10 tokens."""
    task = PreTraining(mask_id=3, vocab_size=20)
    logits = torch.zeros(2, 10, 20)
    logits[0, 0, 7] = 100.0
    labels = torch.full((2, 10), IGNORE)
    labels[0, 0] = 7
    labels[1, :9] = 7
    parts = [task.statistics((logits[i : i + 1], torch.zeros(1, 2)), {"mlm_labels": labels[i : i + 1], "nsp_labels": torch.zeros(1, dtype=torch.long)}) for i in (0, 1)]
    correct = sum(p["mlm_accuracy"][0].item() for p in parts)
    count = sum(p["mlm_accuracy"][1].item() for p in parts)
    assert (correct, count) == (1, 10)


def test_accumulation_equals_a_larger_batch(toy):
    """Including the MLM part, whose number of predicted tokens differs between the pieces."""
    whole, pieces = (pretraining(toy, batch_size=b, accumulation=a, epochs=1) for b, a in ((16, 1), (4, 4)))
    whole.fit(), pieces.fit()
    for (name, a), b in zip(whole.model.named_parameters(), pieces.model.parameters()):
        assert (a - b).abs().max() < 2e-4, name


# --- Optimiser and schedule -----------------------------------------------------------------


def test_biases_and_layer_norm_are_not_decayed():
    model = BertForPreTraining(BertConfig.tiny())
    decayed, free = parameter_groups(model, 0.01)
    names = {id(p): n for n, p in model.named_parameters()}
    assert decayed["weight_decay"] == 0.01 and free["weight_decay"] == 0.0
    assert all("bias" in names[id(p)] or "layer_norm" in names[id(p)] for p in free["params"])
    assert not any("bias" in names[id(p)] or "layer_norm" in names[id(p)] for p in decayed["params"])
    assert len(decayed["params"]) + len(free["params"]) == len(names)


def test_linear_schedule():
    factors = [learning_rate_factor(step, 100, 0.1, "linear") for step in range(101)]
    assert factors[0] == pytest.approx(0.1) and factors[9] == pytest.approx(1.0) and factors[100] == 0.0
    assert factors[:10] == sorted(factors[:10]) and factors[9:] == sorted(factors[9:], reverse=True)
    assert learning_rate_factor(50, 100, 0.1, "constant") == 1.0


def test_the_optimiser_sees_clipped_gradients(toy):
    trainer, norms = pretraining(toy, epochs=1, clip_norm=0.5), []

    def measure(*_):
        norms.append(torch.cat([p.grad.flatten() for p in trainer.model.parameters()]).norm().item())

    trainer.optimizer.register_step_pre_hook(measure)
    trainer.fit()
    assert norms and max(norms) == pytest.approx(0.5, abs=1e-3)


def test_validation_runs_without_dropout(toy):
    torch.manual_seed(0)
    model = BertForPreTraining(BertConfig.tiny(vocab_size=toy.vocab_size, hidden_dropout=0.5, attention_dropout=0.5)).train()
    task = PreTraining(toy.mask_id, toy.vocab_size)
    first, second = (evaluate(model, task, toy.validation, batch_size=8, seed=0) for _ in range(2))
    assert first == second and model.training


def test_a_run_without_any_selected_token_stays_finite(toy):
    """PyTorch's mean loss would be NaN here, and the original training had no guard against it."""
    trainer = pretraining(toy, epochs=1)
    trainer.task = PreTraining(toy.mask_id, toy.vocab_size, probability=0.0)
    history = trainer.fit()
    assert history[0]["train"]["mlm_loss"] == history[0]["validation"]["mlm_loss"] == 0.0
    assert all(math.isfinite(v) for part in ("train", "validation") for v in history[0][part].values())
    assert all(torch.isfinite(p).all() for p in trainer.model.parameters())


# --- Reproducibility ------------------------------------------------------------------------


def test_same_seed_same_result(toy):
    a, b = (pretraining(toy).fit() for _ in range(2))
    assert a == b


def test_a_resumed_run_equals_an_uninterrupted_one(toy, tmp_path):
    with_dropout = dict(model=None, epochs=3)

    def fresh():
        torch.manual_seed(0)
        return BertForPreTraining(BertConfig.tiny(vocab_size=toy.vocab_size, hidden_dropout=0.2, attention_dropout=0.2))

    whole = pretraining(toy, **{**with_dropout, "model": fresh()})
    expected = whole.fit()
    first = pretraining(toy, **{**with_dropout, "model": fresh()})
    first.fit(until_epoch=1)
    first.save(tmp_path / "last.pt")
    torch.manual_seed(999)
    second = pretraining(toy, **{**with_dropout, "model": BertForPreTraining(first.model.config)})
    second.load(tmp_path / "last.pt")
    assert second.fit() == expected
    for (name, a), b in zip(whole.model.named_parameters(), second.model.parameters()):
        assert torch.equal(a, b), name


def test_a_checkpoint_of_another_model_is_refused(toy, tmp_path):
    trainer = pretraining(toy, epochs=1)
    trainer.save(tmp_path / "last.pt")
    other = pretraining(toy, model=BertForPreTraining(BertConfig.tiny(vocab_size=toy.vocab_size, num_hidden_layers=1)))
    with pytest.raises(ValueError, match="num_hidden_layers"):
        other.load(tmp_path / "last.pt")


@pytest.mark.parametrize("change", [dict(learning_rate=1e-5), dict(batch_size=4), dict(seed=7), dict(epochs=5)])
def test_a_run_cannot_continue_with_other_settings(toy, tmp_path, change):
    trainer = pretraining(toy)
    trainer.save(tmp_path / "last.pt")
    with pytest.raises(ValueError, match=next(iter(change))):
        pretraining(toy, **change).load(tmp_path / "last.pt")


def test_the_number_of_epochs_is_taken_literally(toy):
    trainer = pretraining(toy, epochs=1)
    assert trainer.fit(until_epoch=0) == []
    with pytest.raises(ValueError, match="planned for 1"):
        trainer.fit(until_epoch=2)


def test_the_best_validation_epoch_is_kept(toy, tmp_path):
    trainer = pretraining(toy, epochs=4)
    history = trainer.fit(best_path=tmp_path / "best.pt")
    best = min(history, key=lambda e: e["validation"]["loss"])
    restored = pretraining(toy, epochs=4)
    restored.load(tmp_path / "best.pt")
    again = evaluate(restored.model, restored.task, toy.validation, batch_size=8, seed=0)
    assert again == pytest.approx(best["validation"], rel=1e-6)


# --- Settings that cannot work --------------------------------------------------------------


@pytest.mark.parametrize(
    "change,message",
    [
        (dict(epochs=0), "epochs"),
        (dict(accumulation=0), "accumulation"),
        (dict(warmup=1.0), "warmup"),
        (dict(schedule="cosine"), "schedule"),
        (dict(precision="fp16"), "fp16"),
        (dict(learning_rate=0.0), "learning_rate"),
    ],
)
def test_impossible_settings_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        TrainingConfig(**{**dict(epochs=1, batch_size=1, learning_rate=1e-3), **change})


def test_devices():
    assert pick_device("cpu").type == "cpu"
    assert pick_device("auto").type in {"cpu", "mps", "cuda"}
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="cuda is not available"):
            pick_device("cuda")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU")
def test_bf16_on_the_apple_gpu_is_refused_not_ignored(toy):
    with pytest.raises(ValueError, match="bf16"):
        pretraining(toy, device="mps", precision="bf16")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU")
def test_training_runs_on_the_apple_gpu(toy):
    history = pretraining(toy, device="mps", epochs=1).fit()
    expected = pretraining(toy, epochs=1).fit()
    assert history[0]["train"]["loss"] == pytest.approx(expected[0]["train"]["loss"], rel=1e-2)


@pytest.mark.parametrize("precision,expected", [("bf16", torch.bfloat16), ("fp32", torch.float32)])
def test_the_requested_precision_is_used(toy, precision, expected):
    trainer, seen = pretraining(toy, precision=precision, epochs=1), set()
    layer = trainer.model.bert.layers[0].ffn.linear1
    layer.register_forward_hook(lambda module, _, output: seen.add(output.dtype) if module.training else None)
    assert math.isfinite(trainer.fit()[0]["train"]["loss"]) and seen == {expected}


def test_toy_data_has_separate_documents_and_valid_batches(toy):
    for part in (toy.train, toy.validation, toy.test):
        ids, segments, mask = part["input_ids"], part["token_type_ids"], part["attention_mask"]
        assert (ids[:, 0] == toy.cls_id).all() and ((ids == toy.sep_id).sum(1) == 2).all()
        assert torch.equal(ids == toy.pad_id, mask == 0) and set(segments.unique().tolist()) == {0, 1}
        assert set(part["nsp_labels"].tolist()) == {0, 1}

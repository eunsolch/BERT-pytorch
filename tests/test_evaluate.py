"""Evaluation bookkeeping, with a stand-in classifier."""
import numpy as np
import pytest

from bert_pytorch.evaluate import compare_predictions, evaluate_texts


class Stub:
    """Predicts the class from the second token and remembers what it was given."""

    def __init__(self):
        self.shapes, self.masks = [], []

    def __call__(self, ids, segments, mask):
        self.shapes.append(ids.shape)
        self.masks.append(mask.min())
        return np.eye(3)[ids[:, 1] % 3] * 2.0


def encode(text, max_length):
    return [1, *map(int, text.split()), 2][:max_length], [0] * min(len(text.split()) + 2, max_length)


def test_every_text_is_run_alone_and_without_padding():
    stub = Stub()
    result = evaluate_texts(stub, encode, ["0 7 7", "1", "2 9", "0"], [0, 1, 1, 0], ["a", "b", "c"], max_length=128)
    assert stub.shapes == [(1, 5), (1, 3), (1, 4), (1, 3)] and set(stub.masks) == {1}
    assert result["predictions"] == [0, 1, 2, 0] and result["metrics"]["correct"] == 3
    assert result["margins"] == [2.0] * 4 and result["tokens"] == {"median": 3.5, "p95": 4.85, "max": 5, "truncated": 0}


def test_only_texts_that_lost_tokens_count_as_truncated():
    result = evaluate_texts(Stub(), encode, ["0 7 7 7", "0 7", "0"], [0, 0, 0], ["a", "b", "c"], max_length=4)
    assert result["tokens"] == {"median": 4.0, "p95": 4.0, "max": 4, "truncated": 1}  # 6, 4 and 3 tokens


def test_losses_and_gains_are_told_apart():
    labels = [0] * 10
    before = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
    after = [1, 1, 1, 0, 0, 0, 0, 1, 1, 2]
    result = compare_predictions(labels, before, after)
    assert result.pop("interval_95_points") == pytest.approx([-57.19, 17.19], abs=0.01)  # -20 +- 196 * sqrt(4 - 0.4) / 10
    assert result == {
        "changed": 5, "right_to_wrong": 3, "wrong_to_right": 1, "wrong_to_other_wrong": 1, "accuracy_change_points": -20.0,
    }


def test_no_change_is_not_presented_as_certainty():
    assert compare_predictions([0, 1], [0, 0], [0, 0])["interval_95_points"] is None

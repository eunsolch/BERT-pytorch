"""Classification metrics against values worked out by hand."""
import numpy as np
import pytest

from bert_pytorch.metrics import classification_metrics

LABELS = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
PREDICTIONS = [0, 0, 1, 2, 1, 1, 0, 2, 2, 2]


def test_values_worked_out_by_hand():
    m = classification_metrics(LABELS, PREDICTIONS, ["a", "b", "c"])
    assert m["confusion"] == [[2, 1, 1], [1, 2, 0], [0, 0, 3]]
    assert (m["correct"], m["total"], m["accuracy"]) == (7, 10, 0.7)
    precision, recall = [2 / 3, 2 / 3, 3 / 4], [2 / 4, 2 / 3, 1.0]
    f1 = [2 * p * r / (p + r) for p, r in zip(precision, recall)]
    assert m["macro_precision"] == pytest.approx(np.mean(precision))
    assert m["macro_recall"] == pytest.approx(np.mean(recall))
    assert m["macro_f1"] == pytest.approx(np.mean(f1))
    assert m["per_class"]["a"] == pytest.approx({"precision": 2 / 3, "recall": 0.5, "f1": f1[0], "support": 4})


def test_a_class_that_is_never_predicted_counts_as_zero():
    m = classification_metrics([0, 1], [0, 0], ["a", "b"])
    assert m["per_class"]["b"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1}
    assert m["macro_f1"] == pytest.approx((2 / 3) / 2)


@pytest.mark.parametrize("labels,predictions", [([0, 1], [0]), ([], []), ([0, 3], [0, 0]), ([0, 0], [0, -1])])
def test_unusable_input_is_refused(labels, predictions):
    with pytest.raises(ValueError):
        classification_metrics(labels, predictions, ["a", "b"])

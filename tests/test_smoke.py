"""From a text to a label, the way both README examples go, on a tiny random model and without downloads.

CI also runs this file alone after the README's install command, with the newest version of every package.
"""
import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

for package, extra in (("tokenizers", "data"), ("onnx", "onnx"), ("onnxscript", "onnx"), ("onnxruntime", "onnx")):
    pytest.importorskip(package, reason=f'needs the "{extra}" extra')

from bert_pytorch.config import BertConfig  # noqa: E402
from bert_pytorch.export import export_onnx  # noqa: E402
from bert_pytorch.interop import hugging_face_names, load_checkpoint  # noqa: E402
from bert_pytorch.model import BertForSequenceClassification  # noqa: E402
from bert_pytorch.models import load_classifier  # noqa: E402
from bert_pytorch.quantize import quantize  # noqa: E402
from bert_pytorch.text import TextEncoder, collate  # noqa: E402
from tests.inputs import save_tokenizer  # noqa: E402
from tests.tolerances import ONNX_TINY_LOGITS  # noqa: E402

LABELS = ["World", "Sports", "Business", "Sci/Tech"]


@pytest.fixture
def checkpoint(tmp_path):
    """The three files that ``hub.fetch`` returns for the real model."""
    torch.manual_seed(0)
    model = BertForSequenceClassification(BertConfig.tiny(num_labels=len(LABELS), initializer_range=0.2))
    names, c = hugging_face_names(model), model.config
    save_file({names[name]: value.clone() for name, value in model.state_dict().items()}, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps(dict(
        model_type="bert", hidden_act="gelu", vocab_size=c.vocab_size, hidden_size=c.hidden_size,
        num_hidden_layers=c.num_hidden_layers, num_attention_heads=c.num_attention_heads,
        intermediate_size=c.intermediate_size, max_position_embeddings=c.max_position_embeddings,
        type_vocab_size=c.type_vocab_size, hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1,
        layer_norm_eps=c.layer_norm_eps, id2label=dict(enumerate(LABELS)),
    )), encoding="utf-8")
    save_tokenizer(tmp_path / "tokenizer.json")
    return tmp_path


def test_the_way_of_the_readme_from_text_to_label(checkpoint, tmp_path, monkeypatch):
    model = load_checkpoint(BertForSequenceClassification, checkpoint)
    export_onnx(model, tmp_path / "fp32.onnx", LABELS)
    quantize(tmp_path / "fp32.onnx", tmp_path / "int8.onnx")
    monkeypatch.setenv("BERT_ARTIFACTS", str(tmp_path))

    encode = TextEncoder(checkpoint / "tokenizer.json")
    batch = collate([encode(text, max_length=32) for text in ("a b c d a b", "d c")])
    with torch.inference_mode():
        expected = model(*map(torch.from_numpy, batch)).numpy()
    assert expected.shape == (2, 4) and np.abs(expected[0] - expected[1]).max() > 0.01  # the text matters
    for name in ("onnx-fp32", "onnx-int8"):
        classify = load_classifier(name, threads=2)
        scores = classify(*batch)
        assert scores.shape == (2, 4) and np.isfinite(scores).all()
        assert classify.labels == LABELS
        if name == "onnx-fp32":
            assert np.abs(scores - expected).max() <= ONNX_TINY_LOGITS

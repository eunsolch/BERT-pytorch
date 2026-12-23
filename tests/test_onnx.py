"""Export and quantization, on a tiny random model. Speed and accuracy are measured elsewhere."""
import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx", reason='needs the "onnx" extra')
pytest.importorskip("onnxscript", reason='needs the "onnx" extra')
pytest.importorskip("onnxruntime", reason='needs the "onnx" extra')

from bert_pytorch.config import BertConfig  # noqa: E402
from bert_pytorch.export import export_onnx  # noqa: E402
from bert_pytorch.model import BertForSequenceClassification  # noqa: E402
from bert_pytorch.quantize import inspect_model, profile_operators, quantize  # noqa: E402
from bert_pytorch.runtime import OnnxClassifier, TorchClassifier  # noqa: E402
from tests.inputs import make_batch, pad_right  # noqa: E402
from tests.tolerances import ONNX_LOGITS  # noqa: E402

LAYERS = BertConfig.tiny().num_hidden_layers


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("onnx")
    generator = torch.Generator().manual_seed(0)
    model = BertForSequenceClassification(BertConfig.tiny(num_labels=3)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=generator) * 0.1 + (p.dim() == 1 and p.mean() > 0.5))
    export_onnx(model, folder / "fp32.onnx", ["x", "y", "z"])
    quantize(folder / "fp32.onnx", folder / "int8.onnx")
    quantize(folder / "fp32.onnx", folder / "linear.onnx", embeddings=False)
    return model, folder


def numpy_batch(batch, length, total=None, seed=0):
    given = make_batch(BertConfig.tiny(), batch, length, seed)
    return tuple(t.numpy() for t in (pad_right(*given, total) if total else given))


@pytest.mark.parametrize("shape", [(1, 1, None), (1, 7, None), (5, 20, 33), (2, 64, None)])
def test_onnx_gives_the_same_logits_as_pytorch(files, shape):
    model, folder = files
    batch = numpy_batch(*shape)
    difference = np.abs(OnnxClassifier(folder / "fp32.onnx", threads=1)(*batch) - TorchClassifier(model, threads=1)(*batch))
    assert difference.max() <= ONNX_LOGITS


def test_every_input_reaches_the_exported_graph(files):
    """Exporting with one tensor used for two inputs drops one of them without a warning."""
    run = OnnxClassifier(files[1] / "fp32.onnx", threads=1)
    ids, segments, mask = numpy_batch(1, 12)
    base = run(ids, segments, mask)
    shorter = mask.copy()
    shorter[:, 8:] = 0
    for changed in ((np.roll(ids, 1), segments, mask), (ids, 1 - segments, mask), (ids, segments, shorter)):
        assert np.abs(run(*changed) - base).max() > 1e-3


def test_the_file_is_complete_and_names_no_local_path(files):
    folder = files[1]
    assert sorted(p.name for p in folder.iterdir()) == ["fp32.onnx", "int8.onnx", "linear.onnx"]
    for path in folder.iterdir():
        onnx.checker.check_model(str(path), full_check=True)
        content = path.read_bytes()
        assert b"/Users/" not in content and b"/home/" not in content and b"model.py" not in content


def test_the_file_carries_its_configuration_and_labels(files):
    run = OnnxClassifier(files[1] / "int8.onnx", threads=1)
    assert run.labels == ["x", "y", "z"] and run.config.hidden_size == 32


def test_linear_layers_become_integer_products(files):
    """Six per encoder layer, the pooler and the classifier. Attention scores have no constant weight."""
    for name in ("int8.onnx", "linear.onnx"):
        found = inspect_model(files[1] / name)
        assert found["operators"]["MatMulInteger"] == 6 * LAYERS + 2
        assert found["float_products_with_constant_weight"] == 0
        assert found["operators"]["MatMul"] == 2 * LAYERS


def test_embeddings_are_quantized_only_when_asked(files):
    full, linear, fp32 = (inspect_model(files[1] / f"{n}.onnx") for n in ("int8", "linear", "fp32"))
    assert full["weight_bytes"]["float32"] < linear["weight_bytes"]["float32"] < fp32["weight_bytes"]["float32"]
    assert full["quantized_embeddings"] == 3 and linear["quantized_embeddings"] == 0
    assert "int8" not in fp32["weight_bytes"] and "MatMulInteger" not in fp32["operators"]


def test_int8_runs_as_integer_products_and_stays_close(files):
    model, folder = files
    batch = numpy_batch(4, 30)
    run = OnnxClassifier(folder / "int8.onnx", threads=1)
    exact, found = TorchClassifier(model, threads=1)(*batch), run(*batch)
    assert not np.array_equal(exact, found) and np.abs(exact - found).max() < 0.5 * np.abs(exact).max()
    executed = profile_operators(folder / "int8.onnx", batch)
    assert any("MatMulInteger" in op for op in executed), sorted(executed)


def test_a_float_model_cannot_pass_as_int8(files, tmp_path):
    with pytest.raises(ValueError, match="not an INT8 model"):
        OnnxClassifier(files[1] / "fp32.onnx", threads=1, expect_int8=True)


@pytest.mark.parametrize("kind", ["torch", "onnx"])
def test_both_backends_refuse_the_same_inputs(files, kind):
    model, folder = files
    run = TorchClassifier(model, threads=1) if kind == "torch" else OnnxClassifier(folder / "fp32.onnx", threads=1)
    ids, segments, mask = numpy_batch(2, 8)
    empty = mask.copy()
    empty[1] = 0
    for batch, message in (
        ((ids, segments, empty), "row 1 has no visible token"),
        ((ids + 1000, segments, mask), "vocabulary"),
        ((ids, segments[:, :4], mask), "token_type_ids"),
        (tuple(np.ones((1, 65), np.int64) for _ in range(3)), "65 tokens"),
    ):
        with pytest.raises(ValueError, match=message):
            run(*batch)

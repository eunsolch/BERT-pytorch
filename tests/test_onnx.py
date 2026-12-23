"""Export and quantization, on a tiny random model. Speed and accuracy are measured elsewhere."""
import platform

import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx", reason='needs the "onnx" extra')
pytest.importorskip("onnxscript", reason='needs the "onnx" extra')
pytest.importorskip("onnxruntime", reason='needs the "onnx" extra')

from benchmarks.int8_error import linear_layers as linear_names  # noqa: E402
from benchmarks.int8_error import rounded  # noqa: E402
from bert_pytorch.config import BertConfig  # noqa: E402
from bert_pytorch.export import export_onnx  # noqa: E402
from bert_pytorch.model import BertForSequenceClassification  # noqa: E402
from bert_pytorch.quantize import compare_weights, inspect_model, linear_layers, profile_operators, quantize  # noqa: E402
from bert_pytorch.runtime import OnnxClassifier, TorchClassifier  # noqa: E402
from tests.inputs import make_batch, pad_right  # noqa: E402
from tests.tolerances import ONNX_TINY_LOGITS  # noqa: E402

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
    assert difference.max() <= ONNX_TINY_LOGITS


@pytest.mark.parametrize("operator,attribute,value", [("Gelu", "approximate", "tanh"), ("LayerNormalization", "epsilon", 1e-5)])
def test_the_comparison_notices_a_wrong_export(files, tmp_path, operator, attribute, value):
    model, folder = files
    graph = onnx.load(str(folder / "fp32.onnx"))
    for node in graph.graph.node:
        if node.op_type == operator:
            kept = [a for a in node.attribute if a.name != attribute]
            del node.attribute[:]
            node.attribute.extend([*kept, onnx.helper.make_attribute(attribute, value)])
    onnx.save(graph, str(tmp_path / "wrong.onnx"))
    batch = numpy_batch(5, 20, 33)
    difference = np.abs(OnnxClassifier(tmp_path / "wrong.onnx", threads=1)(*batch) - TorchClassifier(model, threads=1)(*batch))
    assert difference.max() > ONNX_TINY_LOGITS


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
    # Signed around zero for linear layers, unsigned with an offset for the lookup tables.
    assert full["linear_weight_types"] == linear["linear_weight_types"] == ["int8"] and full["embedding_types"] == ["uint8"]
    assert "int8" not in fp32["weight_bytes"] and "MatMulInteger" not in fp32["operators"]


def test_int8_runs_as_integer_products_and_stays_close(files):
    model, folder = files
    batch = numpy_batch(4, 30)
    run = OnnxClassifier(folder / "int8.onnx", threads=1)
    exact, found = TorchClassifier(model, threads=1)(*batch), run(*batch)
    assert not np.array_equal(exact, found) and np.abs(exact - found).max() < 0.5 * np.abs(exact).max()
    executed = profile_operators(folder / "int8.onnx", batch)
    assert any("MatMulInteger" in op for op in executed), sorted(executed)


@pytest.mark.parametrize("name,claimed", [("fp32", "int8"), ("int8", "fp32"), ("linear", "int8")])
def test_a_file_cannot_pass_as_another_variant(files, name, claimed):
    with pytest.raises(ValueError, match=f"not '{claimed}'"):
        OnnxClassifier(files[1] / f"{name}.onnx", threads=1, precision=claimed)


@pytest.mark.parametrize("left_out", ["MatMul", "Gather"])
def test_an_incomplete_quantization_leaves_no_file(files, tmp_path, monkeypatch, left_out):
    import onnxruntime.quantization as ort_quantization

    original = ort_quantization.quantize_dynamic

    def partly(*args, op_types_to_quantize, **options):
        return original(*args, op_types_to_quantize=[o for o in op_types_to_quantize if o != left_out], **options)

    monkeypatch.setattr(ort_quantization, "quantize_dynamic", partly)
    with pytest.raises(RuntimeError, match="incomplete"):
        quantize(files[1] / "fp32.onnx", tmp_path / "int8.onnx")
    assert list(tmp_path.iterdir()) == []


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


def rounded_with_16_bit_sums(model, *, weights=True, inputs=None, keep_float=(), **options):
    """``rounded``, calculated like x86 processors without VNNI: the sum of two neighbouring products is cut off at 16 bits.

    ONNX Runtime documents this: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
    """
    if not weights:  # no integer product, so nothing is cut off
        return rounded(model, weights=False, inputs=inputs, keep_float=keep_float, **options)

    def product(layer, args, _):
        x, weight_step = args[0], layer.weight.abs().max() / 127
        low, high = x.min().clamp(max=0), x.max().clamp(min=0)
        step = (high - low) / 255
        zero = torch.round(-low / step)
        x, w = torch.clamp(torch.round(x / step) + zero, 0, 255), torch.round(layer.weight / weight_step)
        pairs = (x.unsqueeze(-2) * w).unflatten(-1, (-1, 2)).sum(-1).clamp(-(2**15), 2**15 - 1)
        return (pairs.sum(-1) - zero * w.sum(-1)) * step * weight_step + layer.bias

    result = rounded(model, inputs=[], keep_float=keep_float, **options)
    for name in set(linear_names(model) if inputs is None else inputs) - set(keep_float):
        result.get_submodule(name).register_forward_hook(product)
    return result


INT8_BATCHES = [numpy_batch(1, 16, seed=seed) for seed in range(20)]


def logits(classify):
    if isinstance(classify, torch.nn.Module):
        classify = TorchClassifier(classify, threads=1)
    return np.concatenate([classify(*b) for b in INT8_BATCHES])


def calculation_behind(theirs, model, **options):
    """The exact calculation, or on x86 only, the one with 16-bit sums: whichever gives these logits. Also the limit.

    The limit is a fifth of what exact rounding changes. Cut-off sums change more, but that must not loosen it.
    """
    limit = 0.2 * np.abs(logits(rounded(model, **options)) - logits(model)).mean()
    known = [rounded, rounded_with_16_bit_sums] if platform.machine() in {"x86_64", "AMD64"} else [rounded]
    distances = {calculate: np.abs(theirs - logits(calculate(model, **options))).mean() for calculate in known}
    found = min(distances, key=distances.get)
    assert distances[found] < limit
    return found, limit


def test_int8_logits_are_what_8_bit_rounding_gives(files):
    """A second calculation in PyTorch. A wrong scale or a layer that is rounded differently would show up."""
    model, folder = files
    theirs = logits(OnnxClassifier(folder / "int8.onnx", threads=1))
    calculate, limit = calculation_behind(theirs, model)
    for different in ({"weights": False}, {"inputs": linear_names(model)[:-3]}, {"embeddings": False}):
        assert np.abs(theirs - logits(calculate(model, **different))).mean() > limit


def test_16_bit_sums_give_what_an_older_x86_processor_returned(files):
    """Recorded in a CI run on Linux on 23 December 2026, where ONNX Runtime missed the exact calculation by this much."""
    model = files[0]
    difference = np.abs(logits(rounded_with_16_bit_sums(model)) - logits(rounded(model)))
    assert difference.mean() == pytest.approx(0.018892, abs=1e-5)
    recorded = [[0, 0.087918, 0], [0.000418, 0.026936, 0.001208], [0.001734, 0.119458, 0.002010], [0.000312, 0.050802, 0.002518]]
    assert difference[[0, 1, -2, -1]] == pytest.approx(np.array(recorded), abs=1e-5)


# --- Single layers left in float32 ----------------------------------------------------------

KEPT = ["bert.layers.0.ffn.linear2", "bert.layers.1.attn.w_q"]


@pytest.fixture(scope="module")
def mixed(files, tmp_path_factory):
    path = tmp_path_factory.mktemp("mixed") / "mixed.onnx"
    quantize(files[1] / "fp32.onnx", path, keep_float=KEPT)
    return path


def test_exactly_the_named_layers_stay_in_float(files, mixed):
    batch = numpy_batch(1, 12)
    full, some, none = (linear_layers(path, batch) for path in (files[1] / "int8.onnx", mixed, files[1] / "fp32.onnx"))
    assert len(full) == len(some) == len(none) == 6 * LAYERS + 2 and set(full) == set(some) == set(none)
    assert {name for name, layer in some.items() if layer["weight_type"] == "float32"} == set(KEPT)
    assert {layer["weight_type"] for layer in full.values()} == {"int8"} and {layer["weight_type"] for layer in none.values()} == {"float32"}
    assert some[KEPT[0]]["weight_shape"] == [64, 32]


def test_the_runtime_really_executes_these_layers_in_float(files, mixed):
    """The file says what should run; the profile says what did."""
    for name, layer in linear_layers(mixed, numpy_batch(1, 12)).items():
        if name in KEPT:
            assert layer["kernel"] == "MatMul" and layer["input_types"] == ["float"]
        else:
            assert layer["kernel"] in {"DynamicQuantizeMatMul", "MatMulIntegerToFloat"} and "int8" in layer["input_types"], name
    fp32 = linear_layers(files[1] / "fp32.onnx", numpy_batch(1, 12)).values()
    assert {layer["kernel"] for layer in fp32} == {"MatMul", "Gemm", "FusedGemm"} and all(layer["input_types"] == ["float"] for layer in fp32)


def test_all_other_weights_are_those_of_the_int8_file(files, mixed):
    found = compare_weights(mixed, files[1] / "int8.onnx")
    assert found["different"] == [] and len(found["only_in_first"]) == 2 and len(found["only_in_second"]) == 2 * 3
    against_fp32 = compare_weights(mixed, files[1] / "fp32.onnx")
    assert against_fp32["different"] == [] and not set(found["only_in_first"]) & set(against_fp32["only_in_first"])
    assert compare_weights(files[1] / "fp32.onnx", files[1] / "fp32.onnx") == {
        "identical": len(onnx.load(str(files[1] / "fp32.onnx")).graph.initializer), "different": [], "only_in_first": [], "only_in_second": []}


def test_a_changed_weight_is_noticed(files, tmp_path):
    model = onnx.load(str(files[1] / "int8.onnx"))
    weight = max(model.graph.initializer, key=lambda i: len(i.raw_data))
    weight.raw_data = bytes([weight.raw_data[0] ^ 1]) + weight.raw_data[1:]
    onnx.save(model, str(tmp_path / "changed.onnx"))
    assert compare_weights(tmp_path / "changed.onnx", files[1] / "int8.onnx")["different"] == [weight.name]


@pytest.mark.parametrize("unknown", ["bert.layers.9.ffn.linear2", "node_MatMul_1", "classifier"])
def test_a_layer_that_cannot_be_kept_is_an_error(files, tmp_path, unknown):
    with pytest.raises(ValueError, match="cannot stay in float32"):
        quantize(files[1] / "fp32.onnx", tmp_path / "mixed.onnx", keep_float=[unknown])
    assert list(tmp_path.iterdir()) == []


def test_the_wrong_layer_in_float_leaves_no_file(files, tmp_path, monkeypatch):
    """The number of float layers would be right here, so only comparing the names helps."""
    import onnxruntime.quantization as ort_quantization

    original = ort_quantization.quantize_dynamic
    other = linear_layers(files[1] / "fp32.onnx", numpy_batch(1, 4))["bert.layers.0.attn.w_o"]["node"]
    monkeypatch.setattr(ort_quantization, "quantize_dynamic", lambda *a, nodes_to_exclude, **o: original(*a, nodes_to_exclude=[other], **o))
    with pytest.raises(RuntimeError, match="incomplete"):
        quantize(files[1] / "fp32.onnx", tmp_path / "mixed.onnx", keep_float=KEPT[:1])
    assert list(tmp_path.iterdir()) == []


def test_a_mixed_file_cannot_pass_as_plain_int8(files, mixed):
    assert OnnxClassifier(mixed, threads=1, precision=f"int8, float32: {', '.join(KEPT)}").labels == ["x", "y", "z"]
    for path, claimed in ((mixed, "int8"), (files[1] / "int8.onnx", f"int8, float32: {', '.join(KEPT)}")):
        with pytest.raises(ValueError, match="is 'int8"):
            OnnxClassifier(path, threads=1, precision=claimed)
    onnx.checker.check_model(str(mixed), full_check=True)
    assert b"/Users/" not in mixed.read_bytes()


def test_mixed_logits_are_what_8_bit_rounding_gives(files, mixed):
    model = files[0]
    theirs = logits(OnnxClassifier(mixed, threads=1))
    calculate, limit = calculation_behind(theirs, model, keep_float=KEPT)
    assert np.abs(theirs - logits(calculate(model))).mean() > limit

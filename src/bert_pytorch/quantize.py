"""Dynamic INT8 quantization with ONNX Runtime, and proof of what it did.

Weights are stored as 8-bit integers. The range of each activation is measured while the model
runs, so no calibration data is needed. The integer product replaces the float one in every
linear layer, except in layers that are named in ``keep_float``. Softmax, GELU, LayerNorm, additions and the products inside attention stay in
float32, because they have no constant weight or no dynamic integer version.
"""
from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")


def _products(graph) -> dict:
    """{linear layer: the node with its matrix product}.

    The exporter renames the weights, so a layer is recognised by its bias, which keeps its name.
    """
    weights = {i.name for i in graph.initializer}
    made_by = {output: node for node in graph.node for output in node.output}
    found = {}
    for node in graph.node:
        bias = next((n for n in node.input if n in weights and n.endswith(".bias")), None)
        if bias is None or node.op_type not in ("Add", "Gemm"):
            continue
        product = node
        if node.op_type == "Add":
            product = made_by.get(next(n for n in node.input if n != bias))
            while product is not None and product.op_type in ("Cast", "Mul"):  # back from integers to float
                product = made_by.get(product.input[0])
        if product is not None and product.op_type in ("MatMul", "MatMulInteger", "Gemm"):
            found[bias.removesuffix(".bias")] = product
    return found


def quantize(source: str | Path, target: str | Path, *, embeddings: bool = True, keep_float: Sequence[str] = ()) -> None:
    """Write an INT8 version of ``source``. ``embeddings=False`` leaves the lookup tables in float32.

    ``keep_float`` names linear layers of the encoder whose weights and inputs stay in float32.

    ONNX Runtime stores the matrices of linear layers as signed integers around zero, and the
    lookup tables as unsigned integers with an offset. ``target`` appears only if every other linear
    layer, and every table that was asked for, was really quantized.
    """
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    target = Path(target)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        prepared, result = Path(folder) / "prepared.onnx", Path(folder) / "result.onnx"
        quant_pre_process(str(source), str(prepared))
        products = {name: node.name for name, node in _products(onnx.load(str(prepared)).graph).items() if node.op_type == "MatMul"}
        if unknown := sorted(set(keep_float) - set(products)):  # ONNX Runtime would ignore them without a word
            raise ValueError(f"{unknown} cannot stay in float32: only the encoder's linear layers can")
        quantize_dynamic(
            str(prepared), str(result), op_types_to_quantize=["MatMul", "Gather"] if embeddings else ["MatMul"],
            weight_type=QuantType.QInt8, per_channel=False, reduce_range=False,
            nodes_to_exclude=[products[name] for name in keep_float],
        )
        model = onnx.load(str(result))
        kept = {p.key: p.value for p in onnx.load(str(source), load_external_data=False).metadata_props}
        del model.metadata_props[:]
        precision = "int8" if embeddings else "int8, linear layers only"
        if keep_float:
            precision += f", float32: {', '.join(keep_float)}"
        onnx.helper.set_model_props(model, {**kept, "precision": precision})
        onnx.save(model, str(result))
        found = inspect_model(result)
        in_float = {name for name, node in _products(model.graph).items() if node.op_type != "MatMulInteger"}
        complete = found["operators"].get("MatMulInteger") and found["float_products_with_constant_weight"] == len(set(keep_float))
        if not complete or in_float != set(keep_float) or found["quantized_embeddings"] != (3 if embeddings else 0):
            raise RuntimeError(f"quantization is incomplete: {found}")
        os.replace(result, target)


def inspect_model(path: str | Path) -> dict:
    """What the graph consists of: operators, weight bytes by type, and linear layers left in float."""
    import onnx

    graph = onnx.load(str(path)).graph
    types = {i.name: onnx.helper.tensor_dtype_to_np_dtype(i.data_type).name for i in graph.initializer}
    shapes = {i.name: tuple(i.dims) for i in graph.initializer}
    sizes = Counter()
    for i in graph.initializer:
        sizes[types[i.name]] += int(np.prod(i.dims, dtype=np.int64)) * np.dtype(types[i.name]).itemsize
    return {
        "operators": dict(sorted(Counter(n.op_type for n in graph.node).items())),
        "weight_bytes": dict(sizes),
        "float_products_with_constant_weight": sum(
            n.op_type in ("MatMul", "Gemm") and any(types.get(name) == "float32" for name in n.input[:2]) for n in graph.node
        ),
        "quantized_embeddings": sum(n.op_type == "Gather" and types.get(n.input[0]) in ("uint8", "int8") for n in graph.node),
        "linear_weight_types": sorted({types[n.input[1]] for n in graph.node if n.op_type == "MatMulInteger"}),
        "embedding_types": sorted({types[n.input[0]] for n in graph.node if n.op_type == "Gather" and len(shapes.get(n.input[0], ())) == 2}),
    }


def compare_weights(first: str | Path, second: str | Path) -> dict:
    """Which constants of two files have the same name, type, shape and bytes."""
    import onnx

    def constants(path):
        return {i.name: (i.data_type, tuple(i.dims), onnx.numpy_helper.to_array(i).tobytes()) for i in onnx.load(str(path)).graph.initializer}

    a, b = constants(first), constants(second)
    return {
        "identical": sum(a[name] == b[name] for name in a.keys() & b.keys()),
        "different": sorted(name for name in a.keys() & b.keys() if a[name] != b[name]),
        "only_in_first": sorted(a.keys() - b.keys()), "only_in_second": sorted(b.keys() - a.keys()),
    }


def linear_layers(path: str | Path, batch) -> dict[str, dict]:
    """For every linear layer: the type of its weights in the file, and the kernel and input types that really ran."""
    import onnx

    graph = onnx.load(str(path)).graph
    weights = {i.name: i for i in graph.initializer}
    ran = {event["name"].removesuffix("_kernel_time").removeprefix("fused "): event["args"] for event in _profile(path, batch, threads=1, runs=1)}
    layers = {}
    for name, node in _products(graph).items():
        weight = weights[node.input[1]]
        layers[name] = {
            "node": node.name, "weight": weight.name, "weight_type": onnx.helper.tensor_dtype_to_np_dtype(weight.data_type).name,
            "weight_shape": list(weight.dims), "kernel": ran[node.name]["op_name"],
            # A float product lists "float" only; an integer kernel also lists its int8 weights.
            "input_types": sorted({kind for value in ran[node.name]["input_type_shape"] for kind in value}),
        }
    return layers


def _profile(path: str | Path, batch, *, threads: int, runs: int) -> list[dict]:
    """One event per executed node and run, after ONNX Runtime's own optimisations."""
    import onnxruntime as ort

    with tempfile.TemporaryDirectory() as folder:
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        options.enable_profiling, options.profile_file_prefix = True, str(Path(folder) / "profile")
        options.log_severity_level = 3
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for _ in range(runs):
            session.run(None, dict(zip(("input_ids", "token_type_ids", "attention_mask"), batch)))
        events = json.loads(Path(session.end_profiling()).read_text(encoding="utf-8"))
    return [e for e in events if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]


def profile_operators(path: str | Path, batch, *, threads: int = 1, runs: int = 5) -> dict[str, dict]:
    """The operators that really ran after ONNX Runtime's own optimisations: {name: count, share of time}."""
    count, spent = Counter(), Counter()
    for event in _profile(path, batch, threads=threads, runs=runs):
        operator = event["args"]["op_name"]
        count[operator] += 1
        spent[operator] += event["dur"]
    total = sum(spent.values())
    return {op: {"nodes": count[op] // runs, "time_share": spent[op] / total} for op in sorted(count, key=spent.get, reverse=True)}

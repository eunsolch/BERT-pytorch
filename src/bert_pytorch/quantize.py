"""Dynamic INT8 quantization with ONNX Runtime, and proof of what it did.

Weights are stored as 8-bit integers. The range of each activation is measured while the model
runs, so no calibration data is needed. The integer product replaces the float one in every
linear layer. Softmax, GELU, LayerNorm, additions and the products inside attention stay in
float32, because they have no constant weight or no dynamic integer version.
"""
from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")


def quantize(source: str | Path, target: str | Path, *, embeddings: bool = True) -> None:
    """Write an INT8 version of ``source``. ``embeddings=False`` leaves the lookup tables in float32.

    ONNX Runtime stores the matrices of linear layers as signed integers around zero, and the
    lookup tables as unsigned integers with an offset. ``target`` appears only if every linear
    layer, and every table that was asked for, was really quantized.
    """
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    target = Path(target)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        prepared, result = Path(folder) / "prepared.onnx", Path(folder) / "result.onnx"
        quant_pre_process(str(source), str(prepared))
        quantize_dynamic(
            str(prepared), str(result), op_types_to_quantize=["MatMul", "Gather"] if embeddings else ["MatMul"],
            weight_type=QuantType.QInt8, per_channel=False, reduce_range=False,
        )
        model = onnx.load(str(result))
        kept = {p.key: p.value for p in onnx.load(str(source), load_external_data=False).metadata_props}
        del model.metadata_props[:]
        onnx.helper.set_model_props(model, {**kept, "precision": "int8" if embeddings else "int8, linear layers only"})
        onnx.save(model, str(result))
        found = inspect_model(result)
        complete = found["operators"].get("MatMulInteger") and not found["float_products_with_constant_weight"]
        if not complete or found["quantized_embeddings"] != (3 if embeddings else 0):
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


def profile_operators(path: str | Path, batch, *, threads: int = 1, runs: int = 5) -> dict[str, dict]:
    """The operators that really ran after ONNX Runtime's own optimisations: {name: count, share of time}."""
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
    count, spent = Counter(), Counter()
    for event in events:
        if event.get("cat") == "Node" and event["name"].endswith("_kernel_time"):
            operator = event["args"]["op_name"]
            count[operator] += 1
            spent[operator] += event["dur"]
    total = sum(spent.values())
    return {op: {"nodes": count[op] // runs, "time_share": spent[op] / total} for op in sorted(count, key=spent.get, reverse=True)}

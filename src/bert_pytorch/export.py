"""Export a classifier to one ONNX file with free batch size and sequence length."""
from __future__ import annotations

import contextlib
import io
import json
import logging
import warnings
from pathlib import Path

import torch

INPUTS = ("input_ids", "token_type_ids", "attention_mask")


def export_onnx(model: torch.nn.Module, path: str | Path, labels: list[str]) -> None:
    try:
        from onnx_ir.passes.common import clear_metadata_and_docstring
    except ImportError as exc:
        raise ImportError('ONNX export needs the "onnx" extra: pip install -e ".[onnx]"') from exc

    # Three separate tensors: if one object were used for two inputs, the exporter would merge
    # them without a warning. Two rows, because a batch of one would be taken as a fixed size.
    ids = torch.ones(2, 8, dtype=torch.long)
    segments, mask = torch.zeros(2, 8, dtype=torch.long), torch.ones(2, 8, dtype=torch.long)
    free = {0: "batch", 1: "sequence"}
    logger = logging.getLogger("torch.onnx")
    level = logger.level
    logger.setLevel(logging.ERROR)  # notes about torchvision, which this project does not use
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.filterwarnings("ignore", message="# The axis name")
            program = torch.onnx.export(
                model.eval(), (ids, segments, mask), dynamo=True, opset_version=20,
                input_names=list(INPUTS), output_names=["logits"], dynamic_shapes=(free, free, free),
            )
    finally:
        logger.setLevel(level)
    clear_metadata_and_docstring.ClearMetadataAndDocStringPass()(program.model)  # it holds local file paths
    program.model.metadata_props.update(
        bert_config=json.dumps(model.config.to_dict()), labels=json.dumps(labels), precision="fp32"
    )
    program.save(str(path), external_data=False)

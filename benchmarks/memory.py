"""Process memory of each variant on macOS, following docs/benchmark.md.

    python -m benchmarks.memory --out artifacts/my-mac/m2
    python -m benchmarks.memory --plan mixed --out artifacts/my-mac/mixed/m2      # the follow-up in docs/mixed_precision.md
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from bert_pytorch.models import artifact

from .conditions import environment
from .run import PLANS, file_hashes, git_commit, start_worker, write_inputs

CELLS, REPEATS = ("1x128", "8x128"), 3


def onnx_sizes(plan: str) -> dict[str, int]:
    """Bytes of the ONNX files that belong to a plan. The first plan also reports INT8 with float embeddings."""
    names = [v for v in PLANS[plan].variants if v != "pytorch"] + (["onnx-int8-linear"] if plan == "original" else [])
    return {name: artifact(name).stat().st_size for name in names}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", choices=PLANS, default="original")
    args = parser.parse_args(argv)
    variants, onnx_files = PLANS[args.plan].variants, onnx_sizes(args.plan)  # a missing file stops here, not after the runs
    runs = []
    with tempfile.TemporaryDirectory() as folder:
        inputs = Path(folder) / "inputs.npz"
        write_inputs(inputs)
        for repeat in range(REPEATS):
            for cell in CELLS:
                for variant in variants:
                    found = start_worker("memory", variant, inputs, [cell])
                    if found["torch_imported"] != (variant == "pytorch"):
                        raise RuntimeError(f"{variant}: PyTorch must be loaded for its own variant only")
                    runs.append({"variant": variant, "cell": cell, "repeat": repeat, **found})
                    print(variant, cell, f"{found['after_inference_mb']:.0f} MB after inference", flush=True)
    from bert_pytorch import hub

    weights = hub.fetch(hub.AG_NEWS_BERT) / "model.safetensors"
    sizes = {"pytorch": weights.stat().st_size, **onnx_files}
    record = {
        "commit": git_commit(), "environment": environment(), "model_files_sha256": file_hashes(variants), "file_bytes": sizes, "runs": runs,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "memory.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

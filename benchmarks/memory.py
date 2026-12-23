"""Process memory of each variant on macOS, following docs/benchmark.md.

    python -m benchmarks.memory --out artifacts/my-mac/m2
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from bert_pytorch.models import ONNX_FILES, artifact

from .conditions import environment
from .run import VARIANTS, file_hashes, git_commit, start_worker, write_inputs

CELLS, REPEATS = ("1x128", "8x128"), 3


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    runs = []
    with tempfile.TemporaryDirectory() as folder:
        inputs = Path(folder) / "inputs.npz"
        write_inputs(inputs)
        for repeat in range(REPEATS):
            for cell in CELLS:
                for variant in VARIANTS:
                    found = start_worker("memory", variant, inputs, [cell])
                    if found["torch_imported"] != (variant == "pytorch"):
                        raise RuntimeError(f"{variant}: PyTorch must be loaded for its own variant only")
                    runs.append({"variant": variant, "cell": cell, "repeat": repeat, **found})
                    print(variant, cell, f"{found['after_inference_mb']:.0f} MB after inference", flush=True)
    from bert_pytorch import hub

    weights = hub.fetch(hub.AG_NEWS_BERT) / "model.safetensors"
    sizes = {"pytorch": weights.stat().st_size, **{name: artifact(name).stat().st_size for name in ONNX_FILES}}
    record = {
        "commit": git_commit(), "environment": environment(), "model_files_sha256": file_hashes(), "file_bytes": sizes, "runs": runs,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "memory.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

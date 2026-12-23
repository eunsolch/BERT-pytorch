"""Largest allowed absolute differences. Fixed before the first comparison was run.

They are not raised to make a test pass. A real checkpoint that exceeds a float32 limit passes
only if both models agree to ``CHECKPOINT_FLOAT64`` in float64, which shows that the excess is
rounding, and the excess is then published in docs/correctness.md.
"""

TINY_FLOAT64 = 1e-10
TINY_FLOAT32 = 1e-5

# BERT-base and BERT-Tiny with real weights, float32
CHECKPOINT_FLOAT32 = {"embeddings": 1e-5, "hidden": 1e-4, "pooled": 5e-5, "class": 1e-4, "nsp": 1e-4, "mlm": 2e-4}
CHECKPOINT_FLOAT64 = 1e-8

ONNX_LOGITS = 1e-3  # ONNX Runtime FP32 against PyTorch FP32, real checkpoint

# Added after a review, which showed that 1e-3 is too loose for the tiny model: an export with a
# wrong GELU or LayerNorm eps passed. This limit is stricter, and both mistakes exceed it.
ONNX_TINY_LOGITS = 5e-6

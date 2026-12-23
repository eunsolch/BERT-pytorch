"""Set before anything from Hugging Face or ONNX Runtime is imported; both read these at import."""
import os

os.environ["USE_HUB_KERNELS"] = "0"  # the reference must be plain PyTorch
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

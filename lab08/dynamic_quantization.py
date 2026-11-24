import csv
import json
import sys
from pathlib import Path

import torch

LAB08_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB08_DIR.parent))
sys.path.insert(1, str(LAB08_DIR))

from lab08.config import CHECKPOINT_DIR, ensure_dirs, RESULTS_DIR
from dataset import get_loaders
from models import BaselineCNN
from lab08.utils import evaluate, measure_latency, save_quantized_model


def run():
    ensure_dirs()
    _, test_loader = get_loaders()
    model = BaselineCNN()
    model.load_state_dict(torch.load(
        CHECKPOINT_DIR / "baseline_cnn.pt", map_location="cpu", weights_only=True))
    model.eval()

    available = list(torch.backends.quantized.supported_engines)
    if "qnnpack" in available:
        torch.backends.quantized.engine = "qnnpack"
        selected_backend = "qnnpack"
    elif "fbgemm" in available:
        torch.backends.quantized.engine = "fbgemm"
        selected_backend = "fbgemm"
    else:
        raise RuntimeError(f"No supported quantized backend. Available: {available}")

    quantized = torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8)
    quantized.eval()
    path = RESULTS_DIR / "baseline_dynamic_quantized.pt"
    size_mb = save_quantized_model(quantized, path)
    accuracy = evaluate(quantized, test_loader, "cpu")
    latency = measure_latency(quantized, device="cpu")

    row = {
        "model": "Dynamic Quantization",
        "accuracy_percent": accuracy,
        "size_mb": size_mb,
        "latency_ms_per_image_batch_1": latency,
        "backend": selected_backend,
        "backend_available": json.dumps(available),
        "platform": "Apple Silicon (CPU/QNNPACK)",
        "limitations": "Dynamic quantization quantizes Linear weights/activations at inference; CPU export/runtime support is required and MPS kernels are not used.",
    }
    csv_path = RESULTS_DIR / "dynamic_quantization_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    run()

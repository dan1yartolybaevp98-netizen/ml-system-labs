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
from lab08.utils import evaluate, make_calibration_subset, measure_latency, save_quantized_model


class QuantizableBaselineCNN(BaselineCNN):
    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        x = self.quant(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x

    def __init__(self, num_classes=10):
        super().__init__(num_classes)
        self.quant = torch.ao.quantization.QuantStub()
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


def run():
    ensure_dirs()
    train_loader, test_loader = get_loaders()
    available = list(torch.backends.quantized.supported_engines)
    if "qnnpack" in available:
        torch.backends.quantized.engine = "qnnpack"
        backend = "qnnpack"
    elif "fbgemm" in available:
        torch.backends.quantized.engine = "fbgemm"
        backend = "fbgemm"
    else:
        raise RuntimeError(f"No supported quantized backend: {available}")

    model = QuantizableBaselineCNN()
    baseline_state = torch.load(
        CHECKPOINT_DIR / "baseline_cnn.pt", map_location="cpu", weights_only=True)
    model.features.load_state_dict({
        k.replace("features.", ""): v
        for k, v in baseline_state.items()
        if k.startswith("features.")
    }, strict=False)
    model.classifier.load_state_dict({
        k.replace("classifier.", ""): v
        for k, v in baseline_state.items()
        if k.startswith("classifier.")
    }, strict=False)
    model.eval()
    torch.ao.quantization.fuse_modules(model.features, [["0", "1", "2"]], inplace=True)
    torch.ao.quantization.fuse_modules(model.features, [["4", "5", "6"]], inplace=True)
    torch.ao.quantization.fuse_modules(model.features, [["8", "9", "10"]], inplace=True)
    torch.ao.quantization.fuse_modules(model.classifier, [["1", "2"]], inplace=True)
    model.qconfig = torch.ao.quantization.get_default_qconfig(backend)
    torch.ao.quantization.prepare(model, inplace=True)

    with torch.no_grad():
        for batch_index, (images, _) in enumerate(make_calibration_subset(train_loader, 500)):
            model(images)
    torch.ao.quantization.convert(model, inplace=True)
    model.eval()

    path = RESULTS_DIR / "baseline_static_quantized.pt"
    size_mb = save_quantized_model(model, path)
    accuracy = evaluate(model, test_loader, "cpu")
    latency = measure_latency(model, device="cpu")
    row = {
        "model": "Static Quantization",
        "accuracy_percent": accuracy,
        "size_mb": size_mb,
        "latency_ms_per_image_batch_1": latency,
        "backend": backend,
        "calibration_images": 500,
        "backend_available": json.dumps(available),
        "limitations": "Static quantization requires a representative calibration set and backend-supported quantized operators. Apple Silicon MPS execution may require CPU conversion/QNNPACK.",
    }
    csv_path = RESULTS_DIR / "static_quantization_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    run()

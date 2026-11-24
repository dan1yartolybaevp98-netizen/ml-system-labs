import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

LAB08_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB08_DIR.parent))
sys.path.insert(1, str(LAB08_DIR))

from lab08.config import CHECKPOINT_DIR, ensure_dirs, RESULTS_DIR
from dataset import get_loaders
from models import BaselineCNN


def run():
    ensure_dirs()
    model = BaselineCNN()
    model.load_state_dict(torch.load(
        CHECKPOINT_DIR / "baseline_cnn.pt", map_location="cpu", weights_only=True))
    model.eval()

    _, test_loader = get_loaders()
    sample = next(iter(test_loader))[0][:1]
    onnx_path = RESULTS_DIR / "baseline_cnn.onnx"
    try:
        torch.onnx.export(
            model, sample, onnx_path, input_names=["input"],
            output_names=["logits"], dynamic_axes={"input": {0: "batch"}},
            opset_version=17, do_constant_folding=True)
    except Exception as exc:
        result = {
            "status": "export_failed",
            "error": f"{type(exc).__name__}: {exc}",
            "onnx_path": str(onnx_path),
            "torch_latency_ms_per_image": None,
            "onnxruntime_latency_ms_per_image": None,
            "max_absolute_error": None,
            "agreement_within_1e-4": False,
        }
        (RESULTS_DIR / "onnx_validation.json").write_text(json.dumps(result, indent=2))
        raise

    try:
        import onnx
        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)
        validation_status = "validated"
    except Exception as exc:
        validation_status = f"onnx_validation_failed: {type(exc).__name__}: {exc}"

    try:
        import onnxruntime as ort
        available = ort.get_available_providers()
        preferred = "CPUExecutionProvider"
        session = ort.InferenceSession(str(onnx_path), providers=[preferred])
        input_name = session.get_inputs()[0].name
        torch_output = model(sample).detach().cpu().numpy()
        ort_output = session.run(None, {input_name: sample.numpy()})[0]
        max_error = float(np.max(np.abs(torch_output - ort_output)))

        warmup = 30
        iterations = 150
        for _ in range(warmup):
            session.run(None, {input_name: sample.numpy()})
        start = time.perf_counter()
        for _ in range(iterations):
            session.run(None, {input_name: sample.numpy()})
        ort_latency = (time.perf_counter() - start) * 1000.0 / iterations
        torch_latency = None
        with torch.no_grad():
            for _ in range(warmup):
                model(sample)
            start = time.perf_counter()
            for _ in range(iterations):
                model(sample)
            torch_latency = (time.perf_counter() - start) * 1000.0 / iterations

        result = {
            "status": validation_status,
            "onnx_path": str(onnx_path),
            "onnxruntime_version": ort.__version__,
            "available_providers": available,
            "provider_used": preferred,
            "max_absolute_error": max_error,
            "agreement_within_1e-4": max_error <= 1e-4,
            "torch_latency_ms_per_image": torch_latency,
            "onnxruntime_latency_ms_per_image": ort_latency,
        }
    except Exception as exc:
        result = {
            "status": "runtime_validation_failed",
            "onnx_path": str(onnx_path),
            "error": f"{type(exc).__name__}: {exc}",
            "onnxruntime_latency_ms_per_image": None,
            "max_absolute_error": None,
            "agreement_within_1e-4": False,
        }

    (RESULTS_DIR / "onnx_validation.json").write_text(json.dumps(result, indent=2))
    print(f"Saved {RESULTS_DIR / 'onnx_validation.json'}")


if __name__ == "__main__":
    run()

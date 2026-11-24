import json
from pathlib import Path

import pandas as pd

LAB08_DIR = Path(__file__).resolve().parent
RESULTS_DIR = LAB08_DIR / "results"


def run():
    lines = [
        "# Lab 8 — Quantization and Export",
        "",
        "## Reproducibility",
        "Experiments use the existing Fashion-MNIST cache and trained Lab 7 checkpoints.",
        "Random seed: 42. Quantized experiments run on CPU with the backend selected from",
        "PyTorch's supported-engines list.",
        "",
        "## Manual quantization",
    ]
    manual = pd.read_csv(RESULTS_DIR / "manual_quantization_results.csv")
    lines.extend([
        manual.to_markdown(index=False),
        "",
        "The selected tensor was `features.0.weight` from the trained baseline CNN.",
        "Symmetric INT8 used scale `max(abs(W))/127`; 4-bit and 2-bit used the corresponding",
        "positive maxima, 7 and 1. Per-channel scaling used one scale per output channel.",
        "",
        "## Dynamic and static quantization",
    ])
    for filename in ("dynamic_quantization_results.csv", "static_quantization_results.csv"):
        frame = pd.read_csv(RESULTS_DIR / filename)
        lines.append(frame.to_markdown(index=False))
        lines.append("")

    onnx_path = RESULTS_DIR / "onnx_validation.json"
    if onnx_path.exists():
        onnx = json.loads(onnx_path.read_text())
        lines.extend([
            "## ONNX validation",
            "```json",
            json.dumps(onnx, indent=2),
            "```",
            "",
        ])

    lines.extend([
        "## Calibration rationale",
        "The static quantization observer/calibration input is 500 randomly sampled training",
        "images. Calibration must cover real inputs and expected value/range distributions;",
        "a convenient but nonrepresentative subset can skew observer ranges and reduce accuracy.",
        "",
        "## Apple Silicon limitations",
        "Dynamic/static quantized tensors execute through quantized CPU kernels when supported.",
        "They do not imply native MPS acceleration. QNNPACK was selected only if reported by",
        "`torch.backends.quantized.supported_engines`; otherwise an available backend was used.",
        "Static quantization can be limited by unsupported operator/backend combinations.",
        "",
        "## Variant comparison",
    ])
    comparison = pd.read_csv(RESULTS_DIR / "final_comparison_table.csv")
    lines.append(comparison.to_markdown(index=False))
    lines.extend([
        "",
        "## Deployment recommendations",
        "- **Cloud:** prefer the highest-accuracy measured variant if throughput and memory permit.",
        "- **Edge:** prefer a quantized variant with the strongest measured accuracy/latency/size trade-off.",
        "- **Mobile:** prefer the compact student or distilled quantized model when framework support exists.",
        "- **TinyML:** no generic deployment recommendation can be made until MCU memory, integer kernels,",
        "  and operator support are measured; neither 87k-parameter nor 1M-parameter CNN is assumed deployable.",
        "",
        "## Trade-offs",
        "Quantization reduces storage and can reduce CPU latency, but backend support and kernel",
        "coverage determine actual gains. Pruning in dense tensors may not reduce checkpoint size or",
        "latency without sparse kernels. Distillation changes architecture and can improve memory",
        "efficiency independently of quantization. Accuracy, latency, size, and hardware constraints",
        "must therefore be evaluated together.",
    ])
    (LAB08_DIR / "final_report.md").write_text("\n".join(lines) + "\n")
    print(f"Saved {LAB08_DIR / 'final_report.md'}")


if __name__ == "__main__":
    run()

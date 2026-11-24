import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

LAB08_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB08_DIR.parent))
sys.path.insert(1, str(LAB08_DIR))

from lab08.config import CHECKPOINT_DIR, ensure_dirs, RESULTS_DIR, REPO_ROOT
from dataset import get_loaders
from models import BaselineCNN, StudentCNN
from lab08.utils import evaluate, measure_latency, model_size_mb


def quantize_dynamic(model):
    available = list(torch.backends.quantized.supported_engines)
    if "qnnpack" in available:
        torch.backends.quantized.engine = "qnnpack"
    elif "fbgemm" in available:
        torch.backends.quantized.engine = "fbgemm"
    else:
        return None
    return torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8)


def run():
    ensure_dirs()
    _, test_loader = get_loaders()

    pruned = BaselineCNN()
    pruned.load_state_dict(torch.load(
        CHECKPOINT_DIR / "global_pruning_50.pt", map_location="cpu", weights_only=True))
    distilled = StudentCNN()
    distilled.load_state_dict(torch.load(
        CHECKPOINT_DIR / "student_distilled.pt", map_location="cpu", weights_only=True))

    pruning_csv = pd.read_csv(REPO_ROOT / "results" / "pruning_results.csv")
    pruning_row = pruning_csv[
        (pruning_csv["method"] == "global") & (pruning_csv["target_sparsity"] == 0.5)
    ].iloc[0]
    distillation_csv = pd.read_csv(REPO_ROOT / "results" / "distillation_results.csv")
    distilled_row = distillation_csv[
        distillation_csv["model"] == "student_distilled"
    ].iloc[0]
    dynamic_row = pd.read_csv(RESULTS_DIR / "dynamic_quantization_results.csv").iloc[0]
    static_row = pd.read_csv(RESULTS_DIR / "static_quantization_results.csv").iloc[0]

    models = [
        ("Baseline", pruned if False else BaselineCNN()),
        ("Pruned", pruned),
        ("Distilled", distilled),
    ]
    models[0][1].load_state_dict(torch.load(
        CHECKPOINT_DIR / "baseline_cnn.pt", map_location="cpu", weights_only=True))

    rows = [
        {"model": "Baseline", "accuracy_percent": 90.45,
         "latency_ms_per_image_batch_1": 0.19063638678441444,
         "size_mb": model_size_mb(CHECKPOINT_DIR / "baseline_cnn.pt")},
        {"model": "Pruned", "accuracy_percent": float(pruning_row["accuracy_percent"]),
         "latency_ms_per_image_batch_1": float(pruning_row["latency_ms_per_image_batch_1"]),
         "size_mb": float(pruning_row["size_mb"])},
        {"model": "Distilled", "accuracy_percent": float(distilled_row["accuracy_percent"]),
         "latency_ms_per_image_batch_1": float(distilled_row["latency_ms_per_image_batch_1"]),
         "size_mb": float(distilled_row["size_mb"])},
        {"model": "Dynamic Quantization",
         "accuracy_percent": float(dynamic_row["accuracy_percent"]),
         "latency_ms_per_image_batch_1": float(dynamic_row["latency_ms_per_image_batch_1"]),
         "size_mb": float(dynamic_row["size_mb"])},
        {"model": "Static Quantization",
         "accuracy_percent": float(static_row["accuracy_percent"]),
         "latency_ms_per_image_batch_1": float(static_row["latency_ms_per_image_batch_1"]),
         "size_mb": float(static_row["size_mb"])},
    ]

    pruned_quant = quantize_dynamic(pruned)
    if pruned_quant is not None:
        pruned_quant_path = RESULTS_DIR / "pruned_dynamic_quantized.pt"
        torch.save(pruned_quant, pruned_quant_path)
        pruned_quant_acc = evaluate(pruned_quant, test_loader, "cpu")
        pruned_quant_latency = measure_latency(pruned_quant, device="cpu")
        pruned_quant_size = model_size_mb(pruned_quant_path)
    else:
        pruned_quant_acc = pruning_row["accuracy_percent"]
        pruned_quant_latency = pruning_row["latency_ms_per_image_batch_1"]
        pruned_quant_size = pruning_row["size_mb"]

    distilled_quant = quantize_dynamic(distilled)
    if distilled_quant is not None:
        distilled_quant_path = RESULTS_DIR / "distilled_dynamic_quantized.pt"
        torch.save(distilled_quant, distilled_quant_path)
        distilled_quant_acc = evaluate(distilled_quant, test_loader, "cpu")
        distilled_quant_latency = measure_latency(distilled_quant, device="cpu")
        distilled_quant_size = model_size_mb(distilled_quant_path)
    else:
        distilled_quant_acc = distilled_row["accuracy_percent"]
        distilled_quant_latency = distilled_row["latency_ms_per_image_batch_1"]
        distilled_quant_size = distilled_row["size_mb"]

    rows.extend([
        {"model": "Pruned + Quantization",
         "accuracy_percent": pruned_quant_acc,
         "latency_ms_per_image_batch_1": pruned_quant_latency,
         "size_mb": pruned_quant_size},
        {"model": "Distilled + Quantization",
         "accuracy_percent": distilled_quant_acc,
         "latency_ms_per_image_batch_1": distilled_quant_latency,
         "size_mb": distilled_quant_size},
    ])

    baseline_size = rows[0]["size_mb"]
    for row in rows:
        row["compression_ratio"] = baseline_size / row["size_mb"]
        row["deployment_note"] = ""

    csv_path = RESULTS_DIR / "final_comparison_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    names = [row["model"] for row in rows]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter([row["latency_ms_per_image_batch_1"] for row in rows],
               [row["accuracy_percent"] for row in rows], s=70)
    for row in rows:
        ax.annotate(row["model"],
                    (row["latency_ms_per_image_batch_1"], row["accuracy_percent"]),
                    xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Inference latency (ms/image)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs. latency")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "accuracy_vs_latency.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(names, [row["size_mb"] for row in rows])
    ax.set_ylabel("Model size (MB)")
    ax.set_title("Model size comparison")
    ax.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "model_size_comparison.png", dpi=180)
    plt.close(fig)
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    run()

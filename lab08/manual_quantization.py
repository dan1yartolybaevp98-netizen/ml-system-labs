import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

LAB08_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB08_DIR.parent))
sys.path.insert(1, str(LAB08_DIR))

from lab08.config import CHECKPOINT_DIR, ensure_dirs, RESULTS_DIR
from models import BaselineCNN


def symmetric_quantize_per_tensor(weight, bits):
    max_int = (2 ** (bits - 1)) - 1
    scale = weight.abs().max().item() / max_int
    if scale == 0:
        return torch.zeros_like(weight), torch.tensor(0.0), torch.zeros_like(weight)
    quantized = torch.clamp(torch.round(weight / scale), -max_int, max_int)
    reconstructed = quantized * scale
    return quantized, torch.tensor(scale), reconstructed


def symmetric_quantize_per_channel(weight, bits):
    max_int = (2 ** (bits - 1)) - 1
    channel_max = weight.abs().flatten(1).max(dim=1).values
    scale = channel_max / max_int
    scale = scale.reshape(-1, *([1] * (weight.ndim - 1)))
    quantized = torch.clamp(torch.round(weight / scale), -max_int, max_int)
    reconstructed = quantized * scale
    return quantized, scale, reconstructed


def mse(original, reconstructed):
    return torch.mean((original - reconstructed) ** 2).item()


def run():
    ensure_dirs()
    model = BaselineCNN()
    checkpoint = CHECKPOINT_DIR / "baseline_cnn.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing baseline checkpoint: {checkpoint}")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    weight = model.features[0].weight.detach().cpu()

    rows = []
    for bits in (8, 4, 2):
        _, tensor_scale, tensor_recon = symmetric_quantize_per_tensor(weight, bits)
        _, channel_scale, channel_recon = symmetric_quantize_per_channel(weight, bits)
        rows.append({
            "bits": bits,
            "scaling": "per_tensor",
            "scale": tensor_scale.item(),
            "scale_min": tensor_scale.item(),
            "scale_max": tensor_scale.item(),
            "mse": mse(weight, tensor_recon),
            "tensor_name": "features.0.weight",
        })
        rows.append({
            "bits": bits,
            "scaling": "per_channel",
            "scale": None,
            "scale_min": channel_scale.flatten().min().item(),
            "scale_max": channel_scale.flatten().max().item(),
            "mse": mse(weight, channel_recon),
            "tensor_name": "features.0.weight",
        })

    csv_path = RESULTS_DIR / "manual_quantization_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(8, 5))
    for scaling in ("per_tensor", "per_channel"):
        selected = [row for row in rows if row["scaling"] == scaling]
        ax.plot([row["bits"] for row in selected],
                [row["mse"] for row in selected],
                marker="o", label=scaling)
    ax.set_xlabel("Quantization bits")
    ax.set_ylabel("Mean squared error")
    ax.set_title("Symmetric weight quantization error")
    ax.invert_xaxis()
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "quantization_error.png", dpi=180)
    plt.close(fig)
    print(f"Saved {csv_path}")
    print(f"Saved {RESULTS_DIR / 'quantization_error.png'}")


if __name__ == "__main__":
    run()

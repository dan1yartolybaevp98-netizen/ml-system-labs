import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset, DataLoader

from config import RANDOM_SEED


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device="cpu"):
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


def measure_latency(model, input_shape=(1, 1, 28, 28),
                    warmup=30, iterations=150, device="cpu"):
    model.eval()
    sample = torch.randn(*input_shape)
    if device != "cpu":
        sample = sample.to(device)
    with torch.no_grad():
        for _ in range(warmup):
            model(sample)
        if device == "cpu":
            torch.set_num_threads(max(1, torch.get_num_threads()))
        elif device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iterations):
            model(sample)
        if device == "cpu":
            pass
        elif device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0 / iterations


def model_size_mb(path):
    return Path(path).stat().st_size / (1024 ** 2)


def save_quantized_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, path)
    return model_size_mb(path)


def make_calibration_subset(train_loader, size=500):
    dataset = train_loader.dataset
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    indices = torch.randperm(len(dataset), generator=generator)[:size].tolist()
    subset = Subset(dataset, indices)
    return DataLoader(subset, batch_size=50, shuffle=False)

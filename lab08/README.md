# Lab 8 — Quantization and Export

This directory extends the existing Lab 7 Fashion-MNIST project. It reuses the
baseline, pruned, and distilled checkpoints in `../results/checkpoints/` and the
existing dataset in `../data/`.

## Environment

Run from the Lab 7 repository root:

```bash
.venv/bin/python -m pip install -r lab08/requirements.txt
```

## Run experiments

```bash
.venv/bin/python lab08/manual_quantization.py
.venv/bin/python lab08/dynamic_quantization.py
.venv/bin/python lab08/static_quantization.py
.venv/bin/python lab08/onnx_export.py
.venv/bin/python lab08/model_comparison.py
.venv/bin/python lab08/final_report.py
```

## Tasks

- `manual_quantization.py`: per-tensor/per-channel symmetric quantization for 8, 4,
  and 2 bits; writes CSV and error plot.
- `dynamic_quantization.py`: post-training dynamic quantization and CPU benchmark.
- `static_quantization.py`: fuse, prepare, calibrate on 500 training images,
  convert, and benchmark.
- `onnx_export.py`: export with `torch.onnx.export`, validate ONNX, and compare
  PyTorch with ONNX Runtime within `1e-4`.
- `model_comparison.py`: combine existing and newly measured variants into a table
  and plots.
- `final_report.py`: generate `final_report.md` from executed measurements.

## Apple Silicon

PyTorch quantization is evaluated on CPU and may use QNNPACK if
`torch.backends.quantized.supported_engines` reports QNNPACK. The scripts record
the actual backend; they do not assume MPS quantized-kernel support. MPS remains
appropriate for floating-point PyTorch operations.

# Lab 8 — Quantization and Export

## Reproducibility
Experiments use the existing Fashion-MNIST cache and trained Lab 7 checkpoints.
Random seed: 42. Quantized experiments run on CPU with the backend selected from
PyTorch's supported-engines list.

## Manual quantization
|   bits | scaling     |        scale |   scale_min |   scale_max |         mse | tensor_name       |
|-------:|:------------|-------------:|------------:|------------:|------------:|:------------------|
|      8 | per_tensor  |   0.00401799 |  0.00401799 |  0.00401799 | 1.28999e-06 | features.0.weight |
|      8 | per_channel | nan          |  0.0017323  |  0.00401799 | 5.22559e-07 | features.0.weight |
|      4 | per_tensor  |   0.0728978  |  0.0728978  |  0.0728978  | 0.000461748 | features.0.weight |
|      4 | per_channel | nan          |  0.0314289  |  0.0728978  | 0.000177883 | features.0.weight |
|      2 | per_tensor  |   0.510284   |  0.510284   |  0.510284   | 0.0276369   | features.0.weight |
|      2 | per_channel | nan          |  0.220002   |  0.510284   | 0.00922544  | features.0.weight |

The selected tensor was `features.0.weight` from the trained baseline CNN.
Symmetric INT8 used scale `max(abs(W))/127`; 4-bit and 2-bit used the corresponding
positive maxima, 7 and 1. Per-channel scaling used one scale per output channel.

## Dynamic and static quantization
| model                |   accuracy_percent |   size_mb |   latency_ms_per_image_batch_1 | backend   | backend_available   | platform                    | limitations                                                                                                                                  |
|:---------------------|-------------------:|----------:|-------------------------------:|:----------|:--------------------|:----------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------|
| Dynamic Quantization |              90.46 |   1.25066 |                       0.267417 | qnnpack   | ["qnnpack"]         | Apple Silicon (CPU/QNNPACK) | Dynamic quantization quantizes Linear weights/activations at inference; CPU export/runtime support is required and MPS kernels are not used. |

| model               |   accuracy_percent |   size_mb |   latency_ms_per_image_batch_1 | backend   |   calibration_images | backend_available   | limitations                                                                                                                                                              |
|:--------------------|-------------------:|----------:|-------------------------------:|:----------|---------------------:|:--------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Static Quantization |              90.43 |   0.98035 |                       0.220878 | qnnpack   |                  500 | ["qnnpack"]         | Static quantization requires a representative calibration set and backend-supported quantized operators. Apple Silicon MPS execution may require CPU conversion/QNNPACK. |

## ONNX validation
```json
{
  "status": "validated",
  "onnx_path": "/Users/daniyar/Downloads/Lab7/lab08/results/baseline_cnn.onnx",
  "onnxruntime_version": "1.32.0",
  "available_providers": [
    "CoreMLExecutionProvider",
    "AzureExecutionProvider",
    "CPUExecutionProvider"
  ],
  "provider_used": "CPUExecutionProvider",
  "max_absolute_error": 4.76837158203125e-06,
  "agreement_within_1e-4": true,
  "torch_latency_ms_per_image": 0.22166111351301274,
  "onnxruntime_latency_ms_per_image": 0.1537019464497765
}
```

## Calibration rationale
The static quantization observer/calibration input is 500 randomly sampled training
images. Calibration must cover real inputs and expected value/range distributions;
a convenient but nonrepresentative subset can skew observer ranges and reduce accuracy.

## Apple Silicon limitations
Dynamic/static quantized tensors execute through quantized CPU kernels when supported.
They do not imply native MPS acceleration. QNNPACK was selected only if reported by
`torch.backends.quantized.supported_engines`; otherwise an available backend was used.
Static quantization can be limited by unsupported operator/backend combinations.

## Variant comparison
| model                    |   accuracy_percent |   latency_ms_per_image_batch_1 |   size_mb |   compression_ratio |   deployment_note |
|:-------------------------|-------------------:|-------------------------------:|----------:|--------------------:|------------------:|
| Baseline                 |              90.45 |                       0.190636 |  3.88243  |            1        |               nan |
| Pruned                   |              92.3  |                       0.199901 |  3.88256  |            0.999966 |               nan |
| Distilled                |              89.56 |                       0.196342 |  0.340753 |           11.3937   |               nan |
| Dynamic Quantization     |              90.46 |                       0.267417 |  1.25066  |            3.1043   |               nan |
| Static Quantization      |              90.43 |                       0.220878 |  0.98035  |            3.96025  |               nan |
| Pruned + Quantization    |              92.3  |                       0.269451 |  1.25061  |            3.10443  |               nan |
| Distilled + Quantization |              89.55 |                       0.201965 |  0.128434 |           30.2289   |               nan |

## Deployment recommendations
- **Cloud:** prefer the highest-accuracy measured variant if throughput and memory permit.
- **Edge:** prefer a quantized variant with the strongest measured accuracy/latency/size trade-off.
- **Mobile:** prefer the compact student or distilled quantized model when framework support exists.
- **TinyML:** no generic deployment recommendation can be made until MCU memory, integer kernels,
  and operator support are measured; neither 87k-parameter nor 1M-parameter CNN is assumed deployable.

## Trade-offs
Quantization reduces storage and can reduce CPU latency, but backend support and kernel
coverage determine actual gains. Pruning in dense tensors may not reduce checkpoint size or
latency without sparse kernels. Distillation changes architecture and can improve memory
efficiency independently of quantization. Accuracy, latency, size, and hardware constraints
must therefore be evaluated together.

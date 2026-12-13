# Quantized CLIP text encoder

YOLO-World scores image regions against the normalized 512-d vector from the original CLIP ViT-B/32 text encoder. These variants compress that text tower. The vision tower stays out of the runtime artifact. Baseline CLIP remains the default.

The text encoder is 242.0 MiB of FP32 weights inside the 337.6 MiB `ViT-B-32.pt` checkpoint: a 96.5 MiB token table (49,408 × 512), a 145.3 MiB 12-layer transformer, and a 0.15 MiB positional embedding. `encode` never runs the vision tower.

## TinyCLIP is not a drop-in

TinyCLIP ViT-39M/16 Text-19M returns a 512-d vector, but it is not the vector YOLO-World was trained on. `python -m benchmarks.clip_text tests/fixtures/bus.jpg person --variants baseline tinyclip` on one CPU thread (5 warmups, 30 samples, no ExecuTorch threadpool) measured:

| Prompt | Cosine vs original CLIP | Baseline detections | TinyCLIP detections |
| --- | ---: | --- | --- |
| person | −0.003 | 4 at 0.909 | 0 |
| bus | 0.010 | 1 at 0.908 | 0 |
| car | 0.015 | 0 | 4 at 0.310 |

Detections use `tests/fixtures/bus.jpg`, confidence 0.25, IoU 0.7, and image size 640. JPEG-to-first-mask is undefined for TinyCLIP while `person` yields no box. Text encode latency in that run was 105.2 ms median (129.0 ms p95) for original CLIP and 52.1 ms median (59.7 ms p95) for TinyCLIP.

## Build

Weight-only INT16 and INT8 quantize each token row and each linear output channel. The forward dequantizes those weights and runs the matmul in FP32. LayerNorm, biases, and the positional embedding stay FP32. The causal mask stays `-inf`.

```sh
python -m models.clip_vit_b32.int16.build
python -m models.clip_vit_b32.int8.build
```

The XNNPACK program stores the same per-row INT8 token table outside the `.pte` and lowers the text body with ExecuTorch. Weights are per-channel INT8. Activation scales are dynamic. A static histogram scale, including one clamped at `-1e4` or `-50`, made `person`, `bus`, and `a photo of a cat` the same vector, so the build uses dynamic activation scales. The causal mask is a registered buffer clamped at `-50` so export does not keep OpenAI CLIP's `-inf` attribute. The build refuses the program if `person` and `bus` embeddings are identical.

```sh
python -m models.clip_vit_b32.xnnpack_int8.build
```

`pruned_int8` copies six of the twelve blocks, distills them onto the original text vectors, then quantizes with this same INT8 scheme.

```sh
python -m models.clip_vit_b32.pruned_int8.build
```

Each loader reads only its artifact directory. It does not open `ViT-B-32.pt` again.

## Text-encode scorecard

`python -m benchmarks.clip_text tests/fixtures/bus.jpg person` compares `baseline`, `tinyclip`, `int16`, `int8`, `xnnpack_int8`, and `pruned_int8` on one thread with the starting encoder rotated each sample. This run loads the XNNPACK program, so it sets the ExecuTorch threadpool to 1. Compare rows within this run only.

| Variant | Median | p95 | Artifact | Resident text weights | person cosine | person boxes | bus boxes | car boxes |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| baseline | 101.7 ms | 105.5 ms | 337.6 MiB | 242.0 MiB | 1 | 4 at 0.909 | 1 at 0.908 | 0 |
| tinyclip | 51.2 ms | 65.4 ms | 158.6 MiB | 169.8 MiB | −0.003 | 0 | 0 | 4 at 0.310 |
| int16 | 145.9 ms | 159.7 ms | 121.7 MiB | 121.6 MiB | 1.000 | 4 at 0.909 | 1 at 0.908 | 0 |
| int8 | 144.6 ms | 150.9 ms | 61.3 MiB | 61.2 MiB | 0.9998 | 4 at 0.903 | 1 at 0.891 | 0 |
| xnnpack_int8 | 80.5 ms | 82.9 ms | 61.4 MiB | 61.4 MiB | 0.9997 | 4 at 0.895 | 1 at 0.902 | 0 |
| pruned_int8 | 71.6 ms | 75.2 ms | 43.0 MiB | 43.0 MiB | 0.9953 | 4 at 0.940 | 1 at 0.936 | 0 |

Cosine is against original CLIP. `bus` and `car` cosine are 1.000 and 1.000 for INT16, 0.996 and 0.998 for weight-only INT8, 0.9996 and 0.9994 for XNNPACK INT8, and 0.9968 and 0.9955 for pruned INT8. Weight-only INT16 and INT8 dequantize in PyTorch on every matmul, so encode is slower than the FP32 baseline. The XNNPACK program and the pruned INT8 tower are faster than that baseline. Resident size is the integer weights, their FP32 scales, and the small FP32 leftovers. For XNNPACK it also includes the `.pte`.

`pruned_int8` keeps 6 of the 12 text blocks, distills those weights back onto original CLIP, then applies the same INT8 quantization. The bus-fixture counts match. Phrases outside the distillation list do not: `my keys` cosine is 0.900. See [the pruned INT8 note](../pruned_int8/README.md).

## JPEG to first mask

`python -m benchmarks.latency tests/fixtures/bus.jpg person` for each quantized variant, because each one still returns a `person` box. Same fixture, one thread, 5 warmups, 30 samples. Baseline, INT16, and INT8 do not reset the ExecuTorch threadpool. The XNNPACK run does, so its milliseconds are not a paired comparison with the other three. The mask path is dominated by detection and SAM; the CLIP stage is a small slice of it.

| Variant | Median | p95 |
| --- | ---: | ---: |
| baseline | 2292 ms | 2342 ms |
| int16 | 2319 ms | 2350 ms |
| int8 | 2342 ms | 2439 ms |
| xnnpack_int8 | 2305 ms | 2426 ms |

CPU: Intel64 Family 6 Model 186 Stepping 2, Windows 11, one thread, 5 warmups, 30 samples.

# Quantized CLIP text encoder

YOLO-World scores image regions against the normalized 512-d vector from the original CLIP ViT-B/32 text encoder. These variants compress that text tower. The vision tower stays out of the runtime artifact. Baseline CLIP remains the default.

The text encoder is 242.0 MiB of FP32 weights inside the 337.6 MiB `ViT-B-32.pt` checkpoint: a 96.5 MiB token table (49,408 × 512), a 145.3 MiB 12-layer transformer, and a 0.15 MiB positional embedding. `encode` never runs the vision tower.

TinyCLIP ViT-39M/16 Text-19M returns a 512-d vector in a different embedding space. The paired measurements are in [the CLIP comparison](../README.md).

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

Each loader reads only its artifact directory. It does not open `ViT-B-32.pt` again. The paired text-encoder scorecard and the full-pipeline sweep are in [the CLIP comparison](../README.md).

## JPEG to first mask

`python -m benchmarks.pipeline_latency tests/fixtures/bus.jpg person` for each quantized variant, because each one still returns a `person` box. Same fixture, one thread, 5 warmups, 30 samples. Baseline, INT16, and INT8 do not reset the ExecuTorch threadpool. The XNNPACK run does, so its milliseconds are not a paired comparison with the other three. The mask path is dominated by detection and SAM; the CLIP stage is a small slice of it.

| Variant | Median | p95 |
| --- | ---: | ---: |
| baseline | 2292 ms | 2342 ms |
| int16 | 2319 ms | 2350 ms |
| int8 | 2342 ms | 2439 ms |
| xnnpack_int8 | 2305 ms | 2426 ms |

CPU: Intel64 Family 6 Model 186 Stepping 2, Windows 11, one thread, 5 warmups, 30 samples.

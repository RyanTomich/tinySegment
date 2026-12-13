# CLIP ViT-B/32

YOLO-World scores image regions against the normalized 512-d vector from the original CLIP text encoder. The variants below keep that contract. The website and pipeline latency benchmark default to `pruned_xnnpack_int8`. Standalone `encode-text` defaults to `baseline`. Each variant's build and loader live in its own directory.

| Variant | What it changes |
| --- | --- |
| `baseline` | OpenAI CLIP ViT-B/32, text and vision towers |
| [`int16`](int16/README.md) | Weight-only INT16 text tower. Matmuls dequantize to FP32 |
| [`int8`](int8/README.md) | Weight-only INT8 text tower. Matmuls dequantize to FP32 |
| [`xnnpack_int8`](xnnpack_int8/README.md) | INT8 text body lowered with XNNPACK. Dynamic activation scales |
| [`pruned`](pruned/README.md) | Six of the twelve text blocks, distilled back onto original CLIP, kept in FP32 |
| [`pruned_int8`](pruned_int8/README.md) | The `pruned` weights, then weight-only INT8 |
| [`pruned_xnnpack_int8`](pruned_xnnpack_int8/README.md) | Same distilled six blocks compiled for XNNPACK. See the linked CPU latency and COCO comparison. |
| [`tinyclip`](tinyclip/README.md) | TinyCLIP ViT-39M/16 Text-19M. A different embedding space |
| [`tinyclip_int8`](tinyclip_int8/README.md) | TinyCLIP text and vision towers lowered with XNNPACK |

The text tower inside `ViT-B-32.pt` is 242.0 MiB of FP32 weights: a 96.5 MiB token table (49,408 × 512), a 145.3 MiB 12-layer transformer, and a 0.15 MiB positional embedding. `encode` never runs the vision tower. Build recipes are in [the quantization note](text_quant/README.md).

## Text encoding

`python -m benchmarks.clip_text_latency tests/fixtures/bus.jpg person` compares the registered encoders on one thread, with 5 warmups and 30 samples. The starting encoder rotates each sample. This run loads the XNNPACK program, so it sets the ExecuTorch threadpool to 1. Compare rows within this run only.

Detections use the bus fixture, confidence 0.25, IoU 0.7, and image size 640. Cosine is against original CLIP.

| Variant | Median | p95 | Artifact | Resident text weights | person cosine | person boxes | bus boxes | car boxes |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| baseline | 101.1 ms | 108.0 ms | 337.6 MiB | 242.0 MiB | 1 | 4 at 0.909 | 1 at 0.908 | 0 |
| tinyclip | 50.4 ms | 65.2 ms | 158.6 MiB | 169.8 MiB | −0.003 | 0 | 0 | 4 at 0.310 |
| int16 | 141.3 ms | 148.2 ms | 121.7 MiB | 121.6 MiB | 1.000 | 4 at 0.909 | 1 at 0.908 | 0 |
| int8 | 140.2 ms | 150.5 ms | 61.3 MiB | 61.2 MiB | 0.9998 | 4 at 0.903 | 1 at 0.891 | 0 |
| xnnpack_int8 | 80.1 ms | 92.3 ms | 61.4 MiB | 61.4 MiB | 0.9997 | 4 at 0.895 | 1 at 0.902 | 0 |
| pruned | 50.6 ms | 54.8 ms | 169.8 MiB | 169.8 MiB | 0.9955 | 4 at 0.927 | 1 at 0.925 | 0 |
| pruned_int8 | 70.7 ms | 78.3 ms | 43.0 MiB | 43.0 MiB | 0.9953 | 4 at 0.940 | 1 at 0.936 | 0 |

`bus` and `car` cosine are 1.000 and 1.000 for INT16, 0.996 and 0.998 for weight-only INT8, 0.9996 and 0.9994 for XNNPACK INT8, 0.9970 and 0.9955 for `pruned`, and 0.9968 and 0.9955 for `pruned_int8`. Weight-only INT16 and INT8 dequantize in PyTorch on every matmul, so encode is slower than the FP32 baseline. The XNNPACK program is faster than that baseline. Resident size is the integer weights, their FP32 scales, and the small FP32 leftovers. For XNNPACK it also includes the `.pte`.

`pruned` and `pruned_int8` are one distillation. The INT8 copy is the same weights after per-row rounding. That cuts the artifact from 169.8 MiB to 43.0 MiB and moves `person` cosine by 0.0001. Encode gets slower, 50.6 ms to 70.7 ms, because each INT8 matmul dequantizes back to FP32. Both match the bus-fixture counts. Phrases outside the COCO distillation list stay near cosine 0.90. Held-out phrases are listed in [the pruned INT8 note](pruned_int8/README.md).

TinyCLIP returns a 512-d vector in a different space, so the bus fixture's `person` prompt produces no box and JPEG-to-mask is undefined for it.

CPU: Intel64 Family 6 Model 186 Stepping 2, Windows 11.

## Full pipeline

`python -m benchmarks.pipeline_latency tests/fixtures/bus.jpg person --clip-variant pruned_int8` runs that encoder with the pipeline defaults: `xnnpack_int8` YOLO and `pruned_int8_stage3_stage4` SAM. The baseline row is `--clip-variant baseline --detector-variant baseline --segmenter-variant baseline`. The historical measurements below used one CPU thread, 5 warmups and 30 samples. The current runner uses one warmup and defaults to 15 samples. The end-to-end median is a separate pass from the stage medians. XNNPACK YOLO letterboxes to 640×480. Baseline YOLO letterboxes to 640×640.

| Stage | Baseline median | Baseline p95 | Pipeline median | Pipeline p95 |
| --- | ---: | ---: | ---: | ---: |
| Full pipeline | 2866.5 ms | 2923.9 ms | 2103.9 ms | 2230.5 ms |
| CLIP text encoding | 101.5 ms | 111.6 ms | 76.0 ms | 82.1 ms |
| YOLO detection | 437.6 ms | 460.2 ms | 388.7 ms | 401.9 ms |
| SAM image encoding | 1505.6 ms | 1524.9 ms | 797.6 ms | 822.4 ms |
| SAM mask decoding | 797.4 ms | 890.9 ms | 816.9 ms | 868.7 ms |
| Image loading | 7.2 ms | 7.7 ms | 7.2 ms | 7.7 ms |

Both runs find 4 people. Artifact size is the file the loader reads. The XNNPACK detector still reads the 24.7 MiB PyTorch checkpoint for its head and also loads both backbone programs. SAM's pruned checkpoint replaces the baseline file. The two INT8 programs replace two blocks inside it.

| Stage | Baseline artifact | Pipeline artifact |
| --- | ---: | ---: |
| CLIP | 337.6 MiB | 43.0 MiB |
| YOLO | 24.7 MiB | 24.7 MiB + 9.9 MiB programs |
| SAM | 133.0 MiB | 85.6 MiB + 2.8 MiB programs |
| Total | 495.3 MiB | 166.0 MiB |

Accuracy on the same fixture, against the all-baseline run:

| Comparison | Result |
| --- | --- |
| Full pipeline, combined mask | IoU 0.959. Matched box IoU 0.978, 0.998, 0.995, 0.986. Top score 0.943 versus 0.909 |
| CLIP, `person` embedding | cosine 0.995 |
| YOLO, baseline CLIP embedding | 4 boxes. Matched box IoU 0.997, 0.999, 0.995, 0.987. Scores 0.909, 0.900, 0.891, 0.602 versus 0.909, 0.895, 0.889, 0.614 |
| SAM, the baseline boxes | per-mask IoU 0.961, 0.966, 0.963, 0.908. Combined mask IoU 0.959 |

Same CPU as the text-encoding run.

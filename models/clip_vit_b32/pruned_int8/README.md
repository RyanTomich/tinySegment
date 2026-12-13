# CLIP text encoder, depth-pruned then weight-only INT8

The text tower keeps every other residual block of ViT-B/32 (layers 0, 2, 4, 6, 8, 10). Width stays 512 and each MLP stays 2048, so those blocks are copied from the baseline rather than sliced. The student is then trained to match the frozen baseline's normalized text vectors on the 80 COCO class names and on `a photo of a {name}`. The kept epoch is the one with the highest minimum cosine on that list. The same per-row INT8 scheme as `int8` quantizes the result. The vision tower is not in the artifact.

```sh
python -m models.clip_vit_b32.pruned_int8.build
tinysegment encode-text person --variant pruned_int8 --output outputs/clip-pruned-int8.npz
```

Before distillation, the minimum cosine on the COCO prompts is 0.595. After 52 epochs it is 0.996 on `person`, `bus`, and `car`, and the minimum over the full training list is 0.995. INT8 does not move those three. The artifact is 43.0 MiB resident, against 61.2 MiB for the unpruned INT8 text tower and 242.0 MiB for the FP32 text tower.

Held-out phrases are not in that list. Their cosine with original CLIP after quantization:

| Prompt | Cosine |
| --- | ---: |
| keys | 0.935 |
| wallet | 0.924 |
| headphones | 0.908 |
| sunglasses | 0.919 |
| coffee mug | 0.928 |
| notebook | 0.918 |
| water bottle | 0.935 |
| houseplant | 0.925 |
| my keys | 0.900 |
| a photo of a wallet | 0.919 |

An earlier checkpoint at 0.957 cosine on `person` returned no person box on the bus fixture. These held-out phrases are in that range. The text-encoder scorecard is in [the text quantization note](../text_quant/README.md).

## Full pipeline

`python -m benchmarks.latency tests/fixtures/bus.jpg person --clip-variant pruned_int8` runs this encoder with the pipeline defaults: `xnnpack_int8` YOLO and `pruned_int8_stage3_stage4` SAM. The baseline row is `--clip-variant baseline --detector-variant baseline --segmenter-variant baseline`. Both use one CPU thread, 5 warmups, and 30 samples. The end-to-end median is a separate pass from the stage medians. XNNPACK YOLO letterboxes to 640×480; baseline YOLO letterboxes to 640×640.

| Stage | Baseline median | Baseline p95 | Pipeline median | Pipeline p95 |
| --- | ---: | ---: | ---: | ---: |
| Full pipeline | 2866.5 ms | 2923.9 ms | 2103.9 ms | 2230.5 ms |
| CLIP text encoding | 101.5 ms | 111.6 ms | 76.0 ms | 82.1 ms |
| YOLO detection | 437.6 ms | 460.2 ms | 388.7 ms | 401.9 ms |
| SAM image encoding | 1505.6 ms | 1524.9 ms | 797.6 ms | 822.4 ms |
| SAM mask decoding | 797.4 ms | 890.9 ms | 816.9 ms | 868.7 ms |
| Image loading | 7.2 ms | 7.7 ms | 7.2 ms | 7.7 ms |

Both runs find 4 people. Artifact size is the file the loader reads. The XNNPACK detector still reads the 24.7 MiB PyTorch checkpoint for its head and also loads both backbone programs. SAM's pruned checkpoint replaces the baseline file; the two INT8 programs replace two blocks inside it.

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

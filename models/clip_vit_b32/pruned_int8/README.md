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

An earlier checkpoint at 0.957 cosine on `person` returned no person box on the bus fixture. These held-out phrases are in that range. Latency, size, and the full-pipeline comparison are in [the CLIP comparison](../README.md).

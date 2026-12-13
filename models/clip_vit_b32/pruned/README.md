# CLIP text encoder, depth-pruned FP32

The text tower keeps every other residual block of ViT-B/32 (layers 0, 2, 4, 6, 8, 10). Width stays 512 and each MLP stays 2048. The student is distilled onto the frozen baseline's normalized text vectors on the 80 COCO class names, with the same recipe as [`pruned_int8`](../pruned_int8/README.md). This variant stops before quantization.

```sh
python -m models.clip_vit_b32.pruned.build
tinysegment encode-text person --variant pruned --output outputs/clip-pruned.npz
```

The build also replaces `pruned_int8` with the INT8 copy of these same weights. The paired comparison is in [the CLIP comparison](../README.md).

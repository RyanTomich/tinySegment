# CLIP text encoder, weight-only INT8

Symmetric INT8 weights for the original CLIP ViT-B/32 text tower. Each token row and each linear output channel has its own scale. Matmuls dequantize back to FP32. The vision tower is not in the artifact.

```sh
python -m models.clip_vit_b32.int8.build
tinysegment encode-text person --variant int8 --output outputs/clip-int8.npz
```

The artifact is 61.3 MiB (61.2 MiB resident) against 242.0 MiB for the FP32 text encoder. On the bus fixture its `person` embedding cosine with original CLIP is 0.9998, and the detection counts match the baseline. The scorecard and the TinyCLIP comparison are in [the text quantization note](../text_quant/README.md).

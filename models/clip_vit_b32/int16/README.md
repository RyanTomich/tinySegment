# CLIP text encoder, weight-only INT16

Symmetric INT16 weights for the original CLIP ViT-B/32 text tower. Each token row and each linear output channel has its own scale. Matmuls dequantize back to FP32. The vision tower is not in the artifact.

```sh
python -m models.clip_vit_b32.int16.build
tinysegment encode-text person --variant int16 --output outputs/clip-int16.npz
```

The artifact is 121.7 MiB (121.6 MiB resident) against 242.0 MiB for the FP32 text encoder. On the bus fixture its `person` embedding cosine with original CLIP is 1.000, and the detection counts match the baseline. The scorecard and the TinyCLIP comparison are in [the text quantization note](../text_quant/README.md).

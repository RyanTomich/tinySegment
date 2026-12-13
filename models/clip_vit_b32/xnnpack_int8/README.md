# CLIP text encoder, XNNPACK INT8

Per-channel INT8 weights for the original CLIP text body, lowered with XNNPACK. Activation scales are computed dynamically. Static histogram scales made `person`, `bus`, and `a photo of a cat` the same vector, so the build does not use them. The token table is the same per-row INT8 storage as weight-only INT8 and stays outside the `.pte`. The vision tower is not compiled.

```sh
python -m models.clip_vit_b32.xnnpack_int8.build
tinysegment encode-text person --variant xnnpack_int8 --output outputs/clip-xnnpack-int8.npz
```

The program plus token table is 61.4 MiB. On the bus fixture its `person` embedding cosine with original CLIP is 0.9997, and the detection counts match the baseline. CPU only. The scorecard and the TinyCLIP comparison are in [the text quantization note](../text_quant/README.md).

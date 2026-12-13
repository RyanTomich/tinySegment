# TinyCLIP ViT-39M/16 Text-19M

This CLIP variant loads [TinyCLIP ViT-39M/16 Text-19M](https://huggingface.co/wkcn/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M), distilled on YFCC-15M. The vision tower is a 12-layer ViT with width 512 and patch size 16. The text tower is 6 layers at the same width. Both use GELU. Projected embeddings are 512-dimensional, so `encode(prompts)` keeps the baseline text contract: a normalized float tensor of shape `(1, number_of_labels, 512)`.

YOLO-World's detection head was trained on OpenAI CLIP ViT-B/32 embeddings. TinyCLIP embeddings can be passed to that head, and they occupy a different embedding space.

## Weights

`tinysegment setup-weights --tinyclip` downloads `TinyCLIP-ViT-39M-16-Text-19M-YFCC15M.pt` into `clip_vit_b32/tinyclip/artifacts/` and checks its SHA-256. The file is the checkpoint published with the [TinyCLIP model zoo](https://github.com/wkcn/TinyCLIP-model-zoo/releases/download/checkpoints/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M.pt).

```sh
tinysegment setup-weights --tinyclip
tinysegment encode-text person --variant tinyclip --output outputs/tinyclip.npz
tinysegment run tests/fixtures/bus.jpg person --clip-variant tinyclip --output outputs/tinyclip.png
```

Text-encoding latency uses one CPU thread, five warmups, and 30 measured `encode` calls, alternating which model runs first. The bus fixture's `person` prompt produces no TinyCLIP detection at the benchmark confidence, so JPEG-to-mask is not defined for this variant.

```sh
python -m benchmarks.clip_text_latency tests/fixtures/bus.jpg person --variants baseline tinyclip
```

The paired run against the other CLIP variants is in [the CLIP comparison](../README.md).

Static INT8 exports the text tower and the vision tower, including the patch convolution, with the XNNPACK quantizer. The token embedding stays FP32. Build and measure in the ExecuTorch environment:

```sh
python -m models.clip_vit_b32.tinyclip_int8.build
python -m benchmarks.clip_text_latency tests/fixtures/bus.jpg person
```

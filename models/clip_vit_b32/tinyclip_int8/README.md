# TinyCLIP static INT8

This variant exports the TinyCLIP vision tower and the text transformer to XNNPACK INT8 programs. Activation scales come from a calibration pass. Linear layers and the patch convolution are quantized. Token lookup stays in PyTorch because the lowered embedding ignored token ids.

`python -m models.clip_vit_b32.tinyclip_int8.build` reads the fp32 TinyCLIP checkpoint, checks that the linear attention rewrite matches it, and writes `text-int8.pte`, `vision-int8.pte`, and `manifest.json` under `clip_vit_b32/tinyclip_int8/artifacts/`. Text calibration is the prompt list in `calibration.json`. Vision calibration is `tests/fixtures/bus.jpg`.

```sh
python -m models.clip_vit_b32.tinyclip_int8.build
python -m benchmarks.clip_text_latency tests/fixtures/bus.jpg person
```

`benchmarks.clip_text_latency` times `encode` for baseline CLIP, fp32 TinyCLIP, and this variant on one thread. After the timed samples it records program sizes, `person` embedding cosines, and detection counts for `person`, `bus`, and `car` on the bus image.

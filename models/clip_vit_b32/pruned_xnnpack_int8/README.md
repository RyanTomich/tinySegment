# Pruned CLIP with XNNPACK INT8

This variant compiles the six distilled transformer blocks from [pruned_int8](../pruned_int8/README.md). The build reconstructs the linear weights once for export, then applies the same dynamic activation and per-channel INT8 weight quantization as [xnnpack_int8](../xnnpack_int8/README.md). It reuses the original INT8 token codes, scales and positional embeddings. No additional training is needed.

## Build and run

Use the Python 3.12 CPU environment with ExecuTorch 1.6.0 and torchao 0.18.0. If the pruned artifact is missing, build it first with `python -m models.clip_vit_b32.pruned_int8.build` using the baseline CLIP checkpoint. Run these commands from the checkout root.

```sh
python -m models.clip_vit_b32.pruned_xnnpack_int8.build
tinysegment encode-text person bus --variant pruned_xnnpack_int8 --output outputs/pruned-xnnpack.npz
python -m benchmarks.pipeline_latency tests/fixtures/bus.jpg person --clip-variant pruned_xnnpack_int8
tinysegment demo --clip-variant pruned_xnnpack_int8
```

The pipeline and demo also need their detector and SAM artifacts. The demo requires speech support. Set `TINYSEGMENT_WEIGHTS_DIR` or use `--weights-dir` to change the storage root. For standalone inference, deploy just `text-int8.pte`, `token-int8.pt` and `manifest.json` from `clip_vit_b32/pruned_xnnpack_int8/artifacts/`. The manifest records the input checkpoint hash, kept layers and both output hashes. The loader verifies both outputs and also accepts the bundle directory via `--checkpoint`.

## Comparison on Apple M4 Pro

The following commands require all three variants and the baseline detector for the untimed fixture check. Each invocation rotates the starting encoder, uses one CPU thread and times one uncached call to `text.encode` per sample. The table pools 150 samples per prompt after 15 warmups each. Sizes include the required checkpoint or program and token table, excluding metadata and the shared tokenizer.

```sh
python -m benchmarks.clip_text_latency tests/fixtures/bus.jpg person --warmups 15 --samples 150 \
  --variants pruned_int8 xnnpack_int8 pruned_xnnpack_int8
python -m benchmarks.clip_text_latency tests/fixtures/bus.jpg "my keys" --warmups 15 --samples 150 \
  --variants pruned_xnnpack_int8 xnnpack_int8 pruned_int8
```

| Encoder | Median ms | p95 ms | MiB | Box AP | AP50 | Held-out cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pruned_xnnpack_int8 | 4.33 | 4.40 | 43.09 | 36.029 | 49.606 | 0.9211 |
| pruned_int8 | 7.78 | 7.98 | 43.02 | 36.045 | 49.628 | 0.9211 |
| xnnpack_int8 | 8.49 | 8.62 | 61.43 | 36.085 | 49.634 | 0.9996 |

Box AP was measured separately against COCO val2017 annotations with the XNNPACK YOLO-World detector fixed across variants. We used the 984 images remaining in `fixed1000` after excluding 16 detector calibration images. Each encoder supplied all 80 class names in category ID order. The detector used 640 × 480 (height × width), confidence 0.001, NMS IoU 0.7 and four CPU threads. AP is the COCO mean over IoU 0.50 to 0.95, in points out of 100.

The pruned encoder trained on those class names. For a separate check, held-out cosine averages agreement with baseline CLIP over the ten phrases in `pruned_int8.build.HOLDOUT`. It measures embedding drift. The compiled and original pruned encoders averaged 0.9997 cosine with each other on those phrases. Detection accuracy on novel phrases remains unmeasured.

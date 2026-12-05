# TinySegment

TinySegment turns a text prompt and an image into object masks using CLIP, YOLO-World, and EfficientViT-SAM. Each stage runs independently, so you can replace one model and try it in the same pipeline.

## Quickstart

**Set up the three vision baselines.** Run these commands from the repo root on macOS arm64.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python models/yolo_world_v2_small/baseline/restore_source.py
python -m pip install -r requirements.lock
python -m pip install --no-build-isolation --no-deps -e .
tinysegment setup-weights
```

**Run each stage** on the bundled bus image. CLIP encodes `person`, YOLO-World finds matching boxes, and SAM turns those boxes into masks.

```sh
tinysegment encode-text person --output outputs/text.npz
tinysegment detect tests/fixtures/bus.jpg --embeddings outputs/text.npz --output outputs/boxes.json
tinysegment segment tests/fixtures/bus.jpg --boxes outputs/boxes.json --output outputs/masks.npz
```

**Run the full pipeline** to save an overlay of the people in the image.

```sh
tinysegment run tests/fixtures/bus.jpg person --output outputs/overlay.png
```

**Try the experimental CPU segmenter.** Build `int8_stage3_stage4` locally from baseline SAM, then run it on the same image. Use the separate Python 3.12 environment from the [ExecuTorch setup and build recipe](models/efficientvit_sam_l0/int8_stage3_stage4/README.md).

```sh
python -m models.efficientvit_sam_l0.int8_stage3_stage4.build
tinysegment run tests/fixtures/bus.jpg person --segmenter-variant int8_stage3_stage4 --output outputs/int8.png
```

**Try the XNNPACK CPU detector.** In the same ExecuTorch environment, build the YOLO backbone from representative calibration JPEGs. The loader uses the compiled backbone and the matching PyTorch checkpoint for the prompt-conditioned detection head.

```sh
python -m models.yolo_world_v2_small.xnnpack_int8.build /path/to/calibration/*.jpg
tinysegment run tests/fixtures/bus.jpg person --detector-variant xnnpack_int8 --output outputs/xnnpack.png
```

The detector accepts **640 × 480** and **320 × 256** tensors (height × width after letterboxing). The bus fixture produces these shapes with `--image-size 640` and `320`. To use INT8 SAM too, add `--segmenter-variant int8_stage3_stage4`. The earlier [standalone ONNX experiment](models/yolo_world_v2_small/int8/) includes its own export, benchmark, and evaluation scripts.

For an existing custom weights root, move the complete `yolo_world_v2_small/int8/artifacts/xnnpack/` directory to `yolo_world_v2_small/xnnpack_int8/artifacts/`. Both compiled programs and their manifest can be reused directly.

**Profile pipeline latency.** From the checkout root, run one image and prompt with the models loaded on one CPU thread.

```sh
python -m benchmarks.latency tests/fixtures/bus.jpg person
```

Each measured request writes one row to a new `outputs/benchmarks/<run>/measurements.csv`. Use `--output PATH` to choose a new file. The command prints its path. Each row records the image, prompt, model variants, detection count, pass, and sample number. The `total` pass times opening the image through returning all masks and their union. The `stages` pass measures image decoding and orientation, CLIP text encoding, YOLO detection, SAM image encoding, and SAM decoding across all boxes. Durations are integer nanoseconds. An empty field means that pass did not measure it. Zero detections produce zero SAM stage timings. Defaults are five warmups and 30 samples per pass. Use `--warmups` and `--samples` to change them.

To profile the demo's compiled models, use the ExecuTorch environment with the programs already built. The detector uses the demo's fixed 640 × 480 input (height × width).

```sh
python -m benchmarks.latency tests/fixtures/bus.jpg person \
  --detector-variant xnnpack_int8 --segmenter-variant pruned_int8_stage3_stage4 \
  --segmenter-checkpoint models/efficientvit_sam_l0/pruned/prune50/best/model.pt
```

**Reproduce the three-backend experiment.** In the ExecuTorch environment, compare PyTorch FP32, XNNPACK FP32, and XNNPACK INT8 on three pinned single-bird JPEGs. Each backend gets one warmup and six measured rounds per image per pass. The first run prepares missing images, weights, and programs. Append `--pruned-checkpoint PATH` to use pruned SAM for INT8.

```sh
python -m benchmarks.experiments.single_object
```

Each run writes 108 first-mask requests to `outputs/benchmarks/<run>/measurements.csv` and records the inputs, CPU, software versions and program hashes in the adjacent `run.json`. Use `pass=profile` for the five stage durations and `pass=total` for independent end-to-end latency. The CSV uses integer nanoseconds.

**Use the voice-controlled camera.** In the baseline environment, install Moonshine and start with `person`. Live speech appears in white at the bottom left. The current target stays pinned in cyan at the bottom right. Say “Reachy, bus” to switch targets. Press `q` to quit.

```sh
python -m pip install --no-build-isolation -e '.[speech]'
tinysegment setup-weights --speech
tinysegment video person
```

## Architecture

| Location | What lives here |
| --- | --- |
| `src/tinysegment/` | CLI, model selection, image pipeline, and live camera loop |
| `benchmarks/` | Pipeline latency profiler and three-backend timing experiment |
| `models/<family>/baseline/` | Original model source or runtime adapter, loader, and download manifest |
| `models/<family>/<variant>/` | Experimental model changes, build recipe, and loader |

Downloaded weights and built programs live in each baseline or variant’s Git-ignored `artifacts/` directory.

## How to edit

**Change the pipeline.** Edit `segment_image()` to change how detector boxes reach SAM, or `run()` to change the live camera loop. Both are in [pipeline.py](src/tinysegment/pipeline.py).

**Add a SAM variant.**

1. Create a directory beside `models/efficientvit_sam_l0/baseline/` with your changes, build recipe, and loader. Follow the [INT8 SAM example](models/efficientvit_sam_l0/int8_stage3_stage4/).
2. Have the loader return a segmenter with the baseline’s `segment(image, boxes)` interface. Register the loader by name in `pipeline.py` under `VARIANTS["segmenter"]`.
3. Pass `--variant NAME` to `tinysegment segment` or `--segmenter-variant NAME` to `tinysegment run`. Compare the outputs on the same image. See the [baseline validation notes](docs/validation.md).
4. Measure box-prompted mask accuracy on the fixed 1,000-image COCO validation split using the [SAM evaluation commands](models/efficientvit_sam_l0/evaluation/README.md).

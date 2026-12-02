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

**Time one image and prompt.** From the checkout root, run the baseline on one CPU thread. The JSON output reports individual request times, the median, and p95 in milliseconds after five warmups and 30 measured requests.

```sh
python -m benchmarks.first_mask tests/fixtures/bus.jpg person
```

**Compare three CPU backends.** Use the ExecuTorch environment above.

```sh
python -m benchmarks.single_object
```

To use pruned SAM in the INT8 column, append `--pruned-checkpoint PATH` with the pruned `model.pt` used to build the stage 3 and 4 INT8 programs. Both FP32 controls use the baseline SAM.

The first run downloads missing pinned images and weights and builds missing programs. Prepared runs work offline. Each backend gets one untimed warmup on the first JPEG. Each timed pass then runs six paired rounds on each of three COCO JPEGs, using the prompt `bird` and one CPU thread. The runner checks the boxes and masks after both passes and saves the results when all checks pass. The XNNPACK columns compile YOLO backbone layers 0–9 and the first block of SAM stages 3 and 4. Each request re-encodes the prompt and image.

Each run prints the five stage timings and independent JPEG-to-mask latency, then the path to `outputs/benchmarks/<run>/measurements.csv`. The CSV contains 54 stage-profiled and 54 end-to-end requests in integer nanoseconds. The table reports means and pooled within-image standard deviations in milliseconds. The adjacent `run.json` records the inputs, benchmark source hashes, program hashes, versions and CPU.

To regenerate that table, set `CSV` to the printed measurements path. For a historical resident-latency or stage 4 operator table, set `REPORT` to the corresponding research `report.json`.

```sh
python -m benchmarks.single_object --report "$CSV"
python -m benchmarks.report_table "$REPORT"
```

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
| `benchmarks/` | First-mask timing, three-backend comparison, and report generation |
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

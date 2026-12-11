# TinySegment

TinySegment turns a text prompt and an image into object masks using CLIP, YOLO-World, and EfficientViT-SAM. Each stage runs independently, so you can replace one model and try it in the same pipeline.

## Quickstart

The full CPU pipeline defaults to baseline CLIP, the XNNPACK INT8 YOLO detector, and `pruned_int8_stage3_stage4` SAM. Spoken input uses baseline Moonshine. The latency and cache benchmarks start with text. Run the full pipeline in the ExecuTorch environment with both compiled bundles and the matching `efficientvit_sam_l0/pruned/prune50/best/model.pt` under the active weights root. The [deployment guide](src/tinysegment/demo/README.md#run-with-the-compiled-detector-and-pruned-sam) lists the three assets.

**Start the website.** From the repo root, set up the vision stages and Moonshine speech recognition. The baseline lock is validated on macOS arm64.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python models/yolo_world_v2_small/baseline/restore_source.py
python -m pip install -r requirements.lock
python -m pip install --no-build-isolation -e '.[speech]'
python -m pip install executorch==1.6.0 torchao==0.18.0
tinysegment setup-weights --speech
tinysegment demo
```

Open [the local website](http://127.0.0.1:8766) and say “hey Bob, find my keys.” The page shows the camera, the recognized target, and the latest segmentation. For a USB-connected or onboard Reachy, follow the [robot launch instructions](src/tinysegment/demo/README.md#robot). Stop the server with Ctrl+C.

**Profile pipeline latency.** From the checkout root, run one image and prompt with the models loaded on one CPU thread.

```sh
python -m benchmarks.latency tests/fixtures/bus.jpg person
```

The profiler prints median end-to-end latency over three measured runs and ranks the five stages by median time. Each run starts with resident models and an empty CLIP embedding cache. Use `--samples N` to change the run count and `--warmups N` to change the five untimed warmup runs.

To measure one query across frames, append `--next-image PATH` for each subsequent image in order. For example, with three local images:

```sh
python -m benchmarks.latency frame1.jpg person --next-image frame2.jpg --next-image frame3.jpg
```

Use `--next-request IMAGE QUERY` to switch queries within the same run. Each image uses the most recent query until another is supplied. Consecutive identical queries reuse the CLIP embedding. The summary lists each position’s median latency, detection count and cache hits, followed by the median of the per-run summed request times.

Each request writes one CSV row under `outputs/benchmarks/<run>/measurements.csv`. Use `--output PATH` to choose a new file. The independent `total` pass times opening the image through returning all masks and their union. The `stages` pass times image loading, CLIP, YOLO detection, SAM image encoding, and SAM decoding across all boxes. Durations are nanoseconds. A cache hit records zero CLIP time in the stages pass. Zero detections record zero SAM time. Match rows by `sample` (run number) and `image_position` (one-based).

**Run each stage** on the bundled bus image. CLIP encodes `person`, YOLO-World finds matching boxes, and SAM turns those boxes into masks.

```sh
tinysegment encode-text person --output outputs/text.npz
tinysegment detect tests/fixtures/bus.jpg --embeddings outputs/text.npz --output outputs/boxes.json
tinysegment segment tests/fixtures/bus.jpg --boxes outputs/boxes.json --output outputs/masks.npz
```

**Try the experimental CPU segmenter.** Build `int8_stage3_stage4` locally from baseline SAM, then run it on the same image. Use the separate Python 3.12 environment from the [ExecuTorch setup and build recipe](models/efficientvit_sam_l0/int8_stage3_stage4/README.md).

```sh
python -m models.efficientvit_sam_l0.int8_stage3_stage4.build
python -m benchmarks.latency tests/fixtures/bus.jpg person --segmenter-variant int8_stage3_stage4
```

**Try the XNNPACK CPU detector.** In the same ExecuTorch environment, build the YOLO backbone from representative calibration JPEGs. The loader uses the compiled backbone and the matching PyTorch checkpoint for the prompt-conditioned detection head.

```sh
python -m models.yolo_world_v2_small.xnnpack_int8.build /path/to/calibration/*.jpg
python -m benchmarks.latency tests/fixtures/bus.jpg person --detector-variant xnnpack_int8
```

The detector accepts **640 × 480** and **320 × 256** tensors (height × width after letterboxing). The website and latency benchmark use the first shape for this detector. The earlier [standalone ONNX experiment](models/yolo_world_v2_small/int8/) includes its own export, benchmark, and evaluation scripts.

For an existing custom weights root, move the complete `yolo_world_v2_small/int8/artifacts/xnnpack/` directory to `yolo_world_v2_small/xnnpack_int8/artifacts/`. Both compiled programs and their manifest can be reused directly.

To measure the all-PyTorch baseline, supply `--detector-variant baseline --segmenter-variant baseline`.

**Compare SAM backends.** In the ExecuTorch environment, compare PyTorch FP32, XNNPACK FP32, and XNNPACK INT8 using the same prune50 checkpoint. Every backend gets the same three decoded RGB images and their fixed COCO bird boxes. Six rounds per image balance execution order. To select another pruned checkpoint, supply `--pruned-checkpoint PATH` and its matching INT8 programs in the active weights root.

```sh
python -m benchmarks.experiments.single_object
```

The 108 measurements cover SAM image encoding and decoding one mask. The console reports median total and stage latencies and speedup over PyTorch FP32. The adjacent `run.json` records the box coordinates, checkpoint hash, compiled program hashes, CPU, and software versions.

## Architecture

| Location | What lives here |
| --- | --- |
| `src/tinysegment/` | Website launcher, stage commands, and shared vision pipeline |
| `src/tinysegment/demo/` | Website, camera and speech capture, and Reachy control |
| `benchmarks/` | Pipeline latency profiler and three-backend timing experiment |
| `models/<family>/baseline/` | Original model source or runtime adapter, loader, and download manifest |
| `models/<family>/<variant>/` | Experimental model changes, build recipe, and loader |

Downloaded weights and built programs live in each baseline or variant’s Git-ignored `artifacts/` directory.

## How to edit

**Change the pipeline.** Edit `segment_image()` in [pipeline.py](src/tinysegment/pipeline.py) to change how detector boxes reach SAM. The website processes spoken object commands in [demo/app.py](src/tinysegment/demo/app.py).

**Add a SAM variant.**

1. Create a directory beside `models/efficientvit_sam_l0/baseline/` with your changes, build recipe, and loader. Follow the [INT8 SAM example](models/efficientvit_sam_l0/int8_stage3_stage4/).
2. Have the loader return a segmenter with the baseline’s `segment(image, boxes)` interface. Register the loader by name in `pipeline.py` under `VARIANTS["segmenter"]`.
3. Pass `--variant NAME` to `tinysegment segment` or `--segmenter-variant NAME` to `tinysegment demo`. Compare variants on the same image and detector boxes with the standalone segment command.
4. Measure box-prompted mask accuracy on the fixed 1,000-image COCO validation split using the [SAM evaluation commands](models/efficientvit_sam_l0/evaluation/README.md).

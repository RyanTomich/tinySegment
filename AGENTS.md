# Repository guidelines

TinySegment turns a prompt and an image into masks. To debug a prediction, save the output of the stage before the one you are changing. Detector experiments can reuse CLIP embeddings, and SAM experiments can reuse detector boxes. The same stage objects serve the website, local-image benchmark, and individual stage commands.

## Set up a checkout

Run these commands from the repository root. The baseline lock is validated on macOS arm64 with Python 3.12 and CPU inference.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python models/yolo_world_v2_small/baseline/restore_source.py
python -m pip install -r requirements.lock
python -m pip install --no-build-isolation --no-deps -e .
tinysegment setup-weights
```

The restore script verifies the pinned Ultralytics source, downloading it if missing. Run it **before installing or building a wheel** so setuptools discovers the detector package. Keep detector modifications in tracked variant code or patches. The restored tree is Git-ignored. Preserve the upstream import names (`clip`, `ultralytics`, `efficientvit`, `segment_anything`) when changing packaging. The YOLO checkpoint deserializes an upstream Python class.

`models/storage.py` reads each family's `baseline/manifest.json`. Weight setup fetches missing files, verifies SHA-256, and makes the originals read-only. The editable checkout uses `models/` as its storage root. A wheel installation defaults to `~/.cache/tinysegment/models/`. To share a different root across setup, builds, and inference, set `TINYSEGMENT_WEIGHTS_DIR`. CLI commands also accept `--weights-dir DIR`. Supply the parent of the family directories. Write predictions under `outputs/`, outside weights storage and at paths distinct from all inputs.

## 1. Run the website or benchmark a local image

For full-pipeline inference, follow the [weight setup guide](README.md#get-the-weights) to install or build the compiled CLIP, YOLO and SAM programs and the prune50 checkpoint in the ExecuTorch environment. For live operation, install the speech extra, download its weights, and launch the website.

```sh
python -m pip install --no-build-isolation -e '.[speech]'
tinysegment setup-weights --speech
tinysegment demo
```

Open [the local website](http://127.0.0.1:8766) and say “hey Bob, find my keys.” The website segments the latest camera frame for every spoken object command. Its mask view shows the original image when there are no detections. For a USB-connected or onboard Reachy, see the [demo guide](src/tinysegment/demo/README.md).

To measure image-to-masks latency, run this from the checkout root. The benchmark loads the models once, applies EXIF orientation, converts the file to RGB, and measures the full request and its individual stages. Quote a multiword prompt.

```sh
python -m benchmarks.pipeline_latency tests/fixtures/bus.jpg person
```

| Where to make a change | Responsibility |
| --- | --- |
| `src/tinysegment/cli.py` | CLI arguments, image orientation, stage file formats, output path checks, and website and standalone stage dispatch |
| `src/tinysegment/pipeline.py` | `VARIANTS` and `load_stage()` select loaders. `load_models()` constructs the three stages. `segment_image()` passes detector boxes to SAM. `render_overlay()` draws the result. |
| `src/tinysegment/demo/` | Camera and microphone capture, target extraction, segmentation snapshots, HTTP serving, and Reachy control |
| `benchmarks/pipeline_latency.py` | Local image and prompt inputs, CPU timing passes, and measurements CSV |
| `models/<family>/baseline/loader.py` | Model construction, preprocessing, and inference for that family. Vision source, licenses, and provenance live under `baseline/upstream/`. |
| `models/stage.py` | Common vision-stage fields (`model`, `checkpoint`, `metadata`), evaluation mode, and device selection |
| `src/tinysegment/__init__.py` | Public Python imports for the three vision baseline loaders. Preserve these when moving model code. |

## 2. Run a baseline model independently

Each command loads only the stage it exercises. These commands leave reusable inputs for testing a replacement on the same fixture.

```sh
tinysegment encode-text person --output outputs/text.npz
tinysegment detect tests/fixtures/bus.jpg --embeddings outputs/text.npz --output outputs/boxes.json
tinysegment segment tests/fixtures/bus.jpg --boxes outputs/boxes.json --output outputs/baseline.npz
```

| Stage key and model family | Python interface and file contract |
| --- | --- |
| `clip` · `clip_vit_b32` | `encode(prompts)` returns a normalized float tensor. The NPZ holds `embeddings` of shape `(1, number_of_labels, 512)` and ordered `labels`. Pass multiple labels as separate arguments to `encode-text`. |
| `detector` · `yolo_world_v2_small` | `detect(image, embeddings, labels, confidence, iou, image_size)` returns JSON-compatible `boxes`, `scores`, `class_ids`, `labels`, and `image_size` as `[width, height]`. Class IDs index the input labels. Boxes are pixel-space `[x1, y1, x2, y2]` on the EXIF-corrected image. |
| `segmenter` · `efficientvit_sam_l0` | `segment(image, boxes)` returns boolean `masks` of shape `(N, height, width)`, float32 `scores` of shape `(N,)`, and `combined_mask`, the union of all masks at `(height, width)`. The CLI saves these arrays in an NPZ. Empty boxes yield zero masks and an all-false union. |

To run SAM alone, you can also supply your own JSON, e.g. `{"image_size":[810,1080],"boxes":[[40,390,240,905]]}` for the bundled bus image. Use finite coordinates with positive box width and height. The CLI checks `image_size` against the oriented input when present.

Use `tinysegment inspect segmenter` (also `clip` or `detector`) to see the module tree, defining source file, checkpoint hash, and parameter count. In Python, `from tinysegment import load_text_encoder, load_detector, load_segmenter` gives access to the resident stages and their editable `.model` objects.

## 3. Make an experimental model

1. **Choose how to load the change.** For weights compatible with the existing loader and architecture, save a separate checkpoint. For example, SAM accepts `--checkpoint PATH` on `segment` and `--segmenter-checkpoint PATH` in `benchmarks.pipeline_latency`. For a different architecture, preprocessing path, or runtime, give the variant a package under `models/<family>/<variant>/` beside `baseline/`. Include `__init__.py` for setuptools discovery. If the loader needs a new tracked data file, check the package-data patterns in `pyproject.toml` so the file ships in the wheel.
2. **Implement the loader.** Put the changed modules and their construction in the variant package. In `loader.py`, accept the keyword arguments `weights_dir=None`, `checkpoint=None`, and `device='cpu'` that `load_stage()` passes. If modifying the baseline in memory, delegate to its loader with those arguments, replace the relevant modules, and return the stage in evaluation mode. Preserve the stage's input/output contract above and its `.model`, `.checkpoint`, and `.metadata` for `inspect`.
3. **Make it reproducible.** Keep build or export code, required dependencies, and a recipe beside the loader. Store generated checkpoints and programs in the variant's ignored `artifacts/`. Record the identity of inputs and compiled programs. Put model-specific fixtures and comparisons in the family's `evaluation/` when adding them. Shared fixtures belong in `tests/fixtures/`. Keep independent experiment snapshots and results in ignored `runs/`. Inference, builds, setup, and evaluations must work with an empty run history.

The implemented example is `models/efficientvit_sam_l0/int8_stage3_stage4/`. Its `build.py` captures inputs to the first block of backbone stages 3 and 4 using images pinned in `calibration.json`. Its `export.py` quantizes and lowers each block to XNNPACK. The builder publishes both programs together. At load time, `loader.py` starts from baseline SAM, replaces only `stages[index].op_list[0]` for those two stages, and records the program hashes in stage metadata. The existing predictor and mask decoder still handle boxes.

## 4. Build and run the experimental segmenter

Use a separate Python 3.12 environment for ExecuTorch. From the repo root, the following creates one under ignored `.runtime/`. The baseline setup above supplies the restored detector source and checkpoints.

```sh
python3.12 -m venv .runtime/stage4-env
source .runtime/stage4-env/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-build-isolation --no-deps -e .
python -m pip install executorch==1.6.0 torchao==0.18.0
python -m models.efficientvit_sam_l0.int8_stage3_stage4.build
```

The build verifies 16 calibration JPEGs and fetches any missing ones. To reuse local images, append `--coco-root DIR` where `DIR/val2017/` contains the JPEGs. On success the builder prints the directory containing `stage3-int8.pte` and `stage4-int8.pte`. The loader expects both under `efficientvit_sam_l0/int8_stage3_stage4/artifacts/` in the active weights root. For a custom location, pass the directory containing both files to `--segmenter-program-dir`. A checkpoint override selects the underlying SAM weights. [Variant build recipe](models/efficientvit_sam_l0/int8_stage3_stage4/README.md)

In that environment, reuse the image and boxes from step 2. This tests the CPU segmenter independently of CLIP and YOLO.

```sh
tinysegment segment tests/fixtures/bus.jpg --boxes outputs/boxes.json \
  --variant int8_stage3_stage4 --output outputs/int8.npz
```

To test a new loader before registering it, import it directly and compare masks for the saved boxes. This example uses the existing INT8 loader and reports one mask IoU per detection on the bus fixture.

```python
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from models.efficientvit_sam_l0.int8_stage3_stage4.loader import load_research_segmenter

boxes = json.loads(Path("outputs/boxes.json").read_text())["boxes"]
with Image.open("tests/fixtures/bus.jpg") as source:
    image = ImageOps.exif_transpose(source).convert("RGB")
sam = load_research_segmenter(device="cpu")
result = sam.segment(image, boxes)
assert result["masks"].shape == (len(boxes), image.height, image.width)
with np.load("outputs/baseline.npz") as baseline:
    for ref, candidate in zip(baseline["masks"], result["masks"], strict=True):
        union = (ref | candidate).sum()
        print((ref & candidate).sum() / union if union else 1.0)
```

## 5. Integrate a variant into the pipeline

1. In `src/tinysegment/pipeline.py`, map the variant name to its loader under the matching stage in `VARIANTS`. Follow `_load_int8` to defer optional imports until selection. Keep standalone stage defaults independent of the full-pipeline defaults in `PIPELINE_VARIANTS`.
2. The website launcher and the latency benchmark read this registry. Standalone commands and `inspect` pass `--variant NAME` to `load_stage()`. The benchmark accepts `--clip-variant`, `--detector-variant`, and `--segmenter-variant`. The website launcher accepts `--clip-variant`. If a new variant needs an explicit program directory, update the INT8-specific check in `load_stage()` and the program input paths passed to `validate_output_path()` in `cli.py`.
3. Exercise the standalone stage first, then select it in the full pipeline. This example selects the unpruned INT8 SAM while keeping the default CLIP and XNNPACK detector.

```sh
python -m benchmarks.pipeline_latency tests/fixtures/bus.jpg person \
  --segmenter-variant int8_stage3_stage4
```

Compare `outputs/baseline.npz` and `outputs/int8.npz` by box index. Check shape, mask IoU, and scores with identical boxes. Agreement with the baseline measures drift. For a claim about accuracy, compare both against the same ground truth. For a performance claim, measure the relevant size, operation count, or latency using the same inputs, device, and thread count.

## Checks and contribution conventions

Run these from the baseline environment (`source .venv/bin/activate`).

```sh
python -m unittest discover -s tests
TINYSEGMENT_INTEGRATION=1 python -m unittest discover -s tests
python -m pip wheel --no-deps --no-build-isolation . -w dist
```

Choose the test file by the behavior that could break. Extend an existing class or add a class in that file. Use named `subTest` cases when several variants share the same contract. Keep the default suite independent of checkpoints, external services, hardware and experiment history.

| File under `tests/` | Responsibility |
| --- | --- |
| `test_pipeline.py` | CLI inputs and defaults, EXIF orientation, prompt reuse, stage handoffs and overlays |
| `test_stages.py` | Numerical behavior, validation, coordinates, tensor shapes, scores and masks |
| `test_variants.py` | Loader dispatch, device restrictions, artifact compatibility and module replacement |
| `test_storage.py` | Weight setup, bundle installation, checksums and output protection |
| `test_demo.py` | Speech commands, camera lifecycle, fresh frames and HTTP responses |
| `test_datasets.py` | Dataset preparation, offline reuse, split identity and calibration exclusions |
| `test_accuracy.py` | Prediction formats, comparable runs, restart behavior and vision and speech metrics |
| `test_latency.py` | Timing boundaries, warmups, cache accounting, balanced ordering and aggregation |
| `test_integration.py` | Real checkpoints, isolated CLI stages, compiled inference and training through validation |

Use `python -m unittest discover -s tests -p test_variants.py` to run one file. The COCO scoring cases require the `eval` extra. The baseline integration flag above enables isolated CLI checks with network and run-history access blocked, plus the public loader round trip. In the ExecuTorch environment, run the following optional checks with the corresponding artifacts installed.

```sh
TINYSEGMENT_XNNPACK_INTEGRATION=1 python -m unittest discover -s tests -p test_integration.py
TINYSEGMENT_QAT_TEST_CHECKPOINT=models/efficientvit_sam_l0/pruned/prune50/best/model.pt \
  python -m unittest discover -s tests -p test_integration.py
```

- Place `unittest` cases in `tests/test_*.py` and name methods `test_*`. Follow the surrounding four-space Python style, with `snake_case` for functions and modules and `PascalCase` for classes. There is no configured formatter or linter.
- Use a short imperative commit summary. In a pull request, name the affected stage and behavior, list checks run, link the relevant issue when available, and include before-and-after measurements for accuracy or performance claims.

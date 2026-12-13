# TinySegment

TinySegment finds objects in an image and draws a mask for each match. [Try a spoken command on the website](#run-the-website) or [measure latency on a local image](#benchmark-latency).

## Models

The website and benchmark share these CPU models. Only the website uses Moonshine.

| Stage        | Model                       | Default variant                                                               | What it does                                                                     |
| ------------ | --------------------------- | ----------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| Speech       | Moonshine Tiny Streaming EN | [`baseline`](models/moonshine_tiny_streaming_en/baseline/)                    | Transcribes the spoken command                                                   |
| Text         | CLIP ViT-B/32               | [`pruned_xnnpack_int8`](models/clip_vit_b32/pruned_xnnpack_int8/)             | Encodes the prompt with six distilled INT8 blocks                                |
| Detection    | YOLO-World v2 Small         | [`xnnpack_int8`](models/yolo_world_v2_small/xnnpack_int8/)                    | Finds boxes using an INT8 backbone and the original detection head               |
| Segmentation | EfficientViT-SAM L0         | [`pruned_int8_stage3_stage4`](models/efficientvit_sam_l0/int8_stage3_stage4/) | Turns boxes into masks using a pruned encoder with INT8 blocks in stages 3 and 4 |

## Installation

Use Python 3.12. The dependency lock was validated on macOS arm64. Run the commands from the repository root and reactivate the environment in each new terminal.

```sh
git clone https://github.com/RyanTomich/tinySegment.git
cd tinySegment
python3.12 -m venv .venv
source .venv/bin/activate
python models/yolo_world_v2_small/baseline/restore_source.py
python -m pip install -r requirements.lock
python -m pip install --no-build-isolation -e '.[speech]'
python -m pip install executorch==1.6.0 torchao==0.18.0
```

### Get the weights

Choose **one** path. Both use `models/` by default. Set `TINYSEGMENT_WEIGHTS_DIR` before setup to use a different directory. For benchmarks alone, omit `--speech`.

**If you have the v1 bundle**, place `tinysegment-pipeline-v1.zip` in `outputs/` and run the following command.

```sh
tinysegment setup-weights --pipeline --speech
```

This downloads the original checkpoints and verifies the [optimized files](models/pipeline-v1.json) before installing them. You can also pass a ZIP path or HTTPS URL after `--pipeline`. There is no public release yet.

**Without the bundle**, build all three variants from the original weights. The builders download COCO calibration data, including 768 training images for SAM. The v1 SAM checkpoint received additional distillation, so local builds can produce different masks.

```sh
tinysegment setup-weights --speech
python -m pip install --no-build-isolation -e '.[eval]'
python -m models.clip_vit_b32.pruned_int8.build
python -m models.clip_vit_b32.pruned_xnnpack_int8.build
python -m models.yolo_world_v2_small.xnnpack_int8.build --coco-root .runtime/coco
python -m models.efficientvit_sam_l0.pruned.calibration setup --coco-root .runtime/coco
sam_root="${TINYSEGMENT_WEIGHTS_DIR:-models}/efficientvit_sam_l0/pruned/prune50"
python -m models.efficientvit_sam_l0.pruned.build --name best \
  --config models/efficientvit_sam_l0/pruned/prune50.json --coco-root .runtime/coco \
  --out-root "$sam_root"
python -m models.efficientvit_sam_l0.int8_stage3_stage4.build --coco-root .runtime/coco \
  --pruned-checkpoint "$sam_root/best/model.pt"
```

**Verify the vision models** before starting the website. Expect a detection count, a timing table and a CSV path.

```sh
python -m benchmarks.pipeline_latency tests/fixtures/bus.jpg person --samples 1
```

## Run the website

```sh
tinysegment demo
```

Open [127.0.0.1:8766](http://127.0.0.1:8766), allow camera and microphone access, and say **“Hey Bob, find my keys.”** The page shows the recognized object and masks on the latest frame. A robot connection warning is normal on a laptop. Press Ctrl+C to stop.

<details>
<summary>See the demo with the bundled bus image and the prompt “person”</summary>

![TinySegment showing the bus image and four detected people highlighted in blue](src/tinysegment/demo/preview.png)

</details>

**Optional Reachy setup.** For USB hardware, run `python -m pip install reachy_mini` and start `reachy-mini-daemon` in a separate terminal before launching the demo. See the [robot guide](src/tinysegment/demo/README.md#robot).

## Benchmark latency

One command measures **end-to-end latency and every vision stage**. Replace the image and prompt as needed. Quote multiword prompts and use `--samples 30` to change the sample count.

```sh
python -m benchmarks.pipeline_latency tests/fixtures/bus.jpg person
```

The benchmark loads the models once and runs one warmup, then 15 samples per pass on one CPU thread. One pass times opening the image through returning all masks. A separate pass times each stage. Both exclude speech and model loading.

The v1 bundle found four people in this example run on macOS arm64.

```text
Stage                  Median (ms)
End-to-end                  343.33
SAM image encoding          181.89
SAM mask decoding            98.82
YOLO detection               51.75
CLIP text encoding            4.00
Image loading                 1.95
```

To compare with the original models on the same input, select all three baselines.

```sh
python -m benchmarks.pipeline_latency tests/fixtures/bus.jpg person \
  --clip-variant baseline --detector-variant baseline --segmenter-variant baseline
```

Raw timings go to `outputs/benchmarks/latency-*/measurements.csv`. See the [benchmark guide](benchmarks/README.md) for CSV fields, repeated prompts, multi-frame runs and accuracy evaluation.

## Architecture

```text
Speech → Moonshine → prompt → CLIP → embedding
Image + embedding → YOLO-World → boxes
Image + boxes → EfficientViT-SAM → masks
```

[Pipeline code](src/tinysegment/pipeline.py) selects defaults in `PIPELINE_VARIANTS`, loads the three vision stages in `load_models()` and passes boxes to SAM in `segment_image()`. The [CLI](src/tinysegment/cli.py), [website](src/tinysegment/demo/) and [benchmarks](benchmarks/) share these stages. Each [model family](models/) keeps the original loader in `baseline/` and each variant in a sibling directory.

## Contributor guide

Save the input to the stage you are changing. These standalone commands use the baseline models, so you can reuse embeddings or boxes while comparing variants.

```sh
tinysegment encode-text person --output outputs/text.npz
tinysegment detect tests/fixtures/bus.jpg --embeddings outputs/text.npz --output outputs/boxes.json
tinysegment segment tests/fixtures/bus.jpg --boxes outputs/boxes.json --output outputs/masks.npz
```

To add a variant, follow the [INT8 SAM example](models/efficientvit_sam_l0/int8_stage3_stage4/), preserve the stage interface and register its loader in `VARIANTS`. Select it with `--variant NAME` on the standalone command or the corresponding stage flag in the benchmark.

```sh
python -m unittest discover -s tests
TINYSEGMENT_INTEGRATION=1 python -m unittest discover -s tests
```

To package an existing v1 installation, run `python -m models.pipeline_bundle`. It verifies the files and writes `outputs/tinysegment-pipeline-v1.zip`.

See [AGENTS.md](AGENTS.md) for stage contracts, packaging and contribution conventions.

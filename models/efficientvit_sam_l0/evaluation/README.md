# EfficientViT-SAM L0 evaluation

Use `sam_coco_evaluate` to measure box-prompted mask accuracy and `quantization_trace` to inspect the INT8 encoder blocks.

## COCO mask accuracy

The benchmark measures how well EfficientViT-SAM L0 segments an object given its annotated bounding box. Each eligible COCO object has equal weight. Every segmenter receives the same RGB image and the same boxes in annotation-ID order.

### Run a benchmark

From the checkout root, use the baseline environment for baseline SAM or the variant's runtime environment for an experiment. Install the optional COCO mask decoder there. To compare baseline and INT8 together, use the [INT8 environment and built programs](../int8_stage3_stage4/README.md).

```sh
python -m pip install --no-build-isolation -e '.[eval]'
python -m models.efficientvit_sam_l0.evaluation.sam_coco_evaluate setup
python -m models.efficientvit_sam_l0.evaluation.sam_coco_evaluate run --all-variants
```

Setup fetches the official COCO 2017 annotations archive, verifies the SHA-256 of the validation instance annotations, and downloads only the selected JPEGs. It reuses existing files and checks that each image decodes at its annotated dimensions. The default data root is `models/data/coco2017/` in a checkout, or `~/.cache/tinysegment/coco` in a wheel installation. Set `COCO_ROOT` to reuse another location. For whole-archive setup and the full validation and training workflow, see the [fine-tuning implementation plan](../finetuning/README.md). To use your own copy, pass `--coco-root DIR` to both commands, where `DIR` contains `annotations/instances_val2017.json` and `val2017/`. Scoring works offline.

The default `run` evaluates baseline alone. Repeat `--variant NAME` to compare selected registered variants. A variant without default weights, such as `pruned`, needs `--checkpoint pruned=PATH`. `--all-variants` skips it unless that flag is given. To compare several pruned checkpoints at once, use [`pruned/sam_pruning_evaluate.py`](../pruned/README.md#evaluation-sam_pruning_evaluatepy-run_designpy-sweeppy). Use `--weights-dir DIR` for an alternate model store and `--threads N` to set CPU inference threads (default 1).

| Split | Images | Selection |
| --- | ---: | --- |
| `fixed1000` (default) | 1,000 | 7,585 instances, including the historical 100 images |
| `legacy100` | 100 | Original 742-instance comparison |
| `full-held-out` | 4,936 | Every val2017 image with eligible instances, excluding the 16 INT8 calibration images |

Pass `--split NAME` to both setup and run. For the fixed 1,000, the manifest extends the historical 100 with `random.Random(0).sample(sorted(remaining_eligible_image_ids), 900)`, after excluding the calibration images. The packaged manifests pin both image and annotation IDs. Reserve evaluation images when choosing calibration or training data for future variants.

### Metrics and report

The evaluator converts COCO's stored-raster boxes from `[x, y, width, height]` to `[x1, y1, x2, y2]`. It skips crowd annotations, empty segmentations, nonpositive areas, and invalid boxes. It computes intersection over union (IoU) between each returned full-resolution boolean mask and the corresponding COCO mask.

The table shows mean instance IoU in percent across all objects and by COCO annotation area (small below 32² pixels, medium below 96², large otherwise). If baseline is selected, each row includes the difference from baseline in percentage points. The command prints the path to a new `runs/sam/<run>/quality.json` with split and artifact hashes, runtime settings, counts, and per-annotation IoU fractions. All registered variants run sequentially, keeping one model resident at a time.

#### Measured reference

On November 27, 2026, baseline and `int8_stage3_stage4` scored the same 7,585 ground-truth boxes on `fixed1000` using four CPU inference threads.

| Object size | Instances | Baseline mIoU (%) | INT8 mIoU (%) | INT8 difference (points) |
| --- | ---: | ---: | ---: | ---: |
| All | 7,585 | 78.614 | 78.207 | −0.406 |
| Small | 3,231 | 74.932 | 74.847 | −0.084 |
| Medium | 2,500 | 80.742 | 80.108 | −0.635 |
| Large | 1,854 | 82.160 | 81.500 | −0.660 |

On `legacy100`, the same artifacts reproduced the historical one-thread means of 78.41% and 77.96% respectively.

### Evaluate a new segmenter

Register the loader under `VARIANTS["segmenter"]` to use the CLI. An unregistered prototype can use the same scoring function after setup. The scorer calls `segment(image, boxes)` once per image and reads the returned `masks` and `scores` in box order.

```python
import torch
from models.efficientvit_sam_l0.evaluation.sam_coco_evaluate import load_dataset, score_segmenter

dataset = load_dataset(split="fixed1000")
with torch.inference_mode():
    result = score_segmenter(my_segmenter, dataset, name="prototype")
print(result["groups"]["all"])
```

## INT8 quantization trace

Use the [INT8 environment and built programs](../int8_stage3_stage4/README.md) with Matplotlib installed. From the repository root, pass a COCO root for the 16 calibration JPEGs and a new directory for this run.

```sh
python -m models.efficientvit_sam_l0.evaluation.quantization_trace \
  --coco-root models/data/coco2017 --run-dir runs/sam/quantization-trace
```

The command verifies the calibration images and fetches missing JPEGs. It traces the entry blocks of encoder stages 3 and 4 on `tests/fixtures/bus.jpg`. Pass `--trace-image PATH` to use another image held out from calibration.

Each stage directory contains the FP32 trace, the integer replay, and the compiled XNNPACK output for comparison. It also contains activation histograms pooled over the calibration images. The plotted calibration histograms are in `<run-dir>/diagnostics/paired-histograms.pdf`. Report figures and LaTeX tables go under `reports/efficientvit-sam-quantization/` by default. Use `--report-dir DIR` to write them elsewhere.

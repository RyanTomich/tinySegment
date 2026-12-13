# TinySegment benchmarks

Run these commands from the repository root after [setting up the models](../README.md#installation). The latency runner accepts a text prompt and skips speech recognition.

## Pipeline latency

Use the same image, query and thread count when comparing models. Check the detection count because SAM decodes one mask per box. The default runner uses one CPU thread, one warmup and 15 measured sequences per pass. Each sequence starts with resident models and an empty CLIP cache.

```sh
python -m benchmarks.pipeline_latency tests/fixtures/bus.jpg person
python -m benchmarks.pipeline_latency tests/fixtures/bus.jpg person \
  --clip-variant baseline --detector-variant baseline --segmenter-variant baseline
```

Use `--samples 30` to change the sample count. To change one model, pass just its variant flag. The remaining stages keep the [pipeline defaults](../README.md#models).

### Multiple frames and prompts

```sh
python -m benchmarks.pipeline_latency tests/fixtures/bus.jpg person \
  --next-image tests/fixtures/bus.jpg --next-request tests/fixtures/bus.jpg bus
```

The second request reuses the previous prompt embedding. The third changes the prompt and runs CLIP again. Replace the repeated image with successive frames to profile a sequence. The summary shows each position's median latency, detections and cache hits, plus the median of the sequence totals.

### Reading the CSV

The runner prints the path to `outputs/benchmarks/latency-*/measurements.csv`. Use `--output outputs/custom.csv` to choose a new file. Each pass writes a row per request. Match rows by `sample` and `image_position` (both start at 1). Divide nanoseconds by 1,000,000 for milliseconds.

| Pass | Column | Measurement |
| --- | --- | --- |
| `total` | `total_ns` | Opening the image through returning all masks and their union |
| `stages` | `image_ns` | Image decoding, EXIF orientation and RGB conversion |
| `stages` | `clip_ns` | Text encoding, zero on a cache hit |
| `stages` | `detector_ns` | YOLO detection |
| `stages` | `sam_image_ns` | SAM image encoding |
| `stages` | `sam_mask_ns` | SAM decoding summed over all boxes |

The passes time separate requests, so use `total_ns` for end-to-end latency. Empty fields belong to the other pass. With zero detections both SAM timings are zero.

## Single-object SAM latency

In the ExecuTorch environment, compare PyTorch FP32, XNNPACK FP32, and XNNPACK INT8 using the same prune50 checkpoint. Every backend gets the same three decoded RGB images and their fixed COCO bird boxes. Six rounds per image balance execution order. To select another pruned checkpoint, supply `--pruned-checkpoint PATH` and its matching INT8 programs in the active weights root.

```sh
python -m benchmarks.experiments.sam_single_object_latency
```

The 108 measurements cover SAM image encoding and decoding one mask. The console reports median total and stage latencies and speedup over PyTorch FP32. The adjacent `run.json` records the box coordinates, checkpoint hash, compiled program hashes, CPU, and software versions.

## Pipeline accuracy

Run both model configurations against the same COCO validation images. Skip dataset setup if you already have the pinned images and annotations.

```sh
python -m pip install --no-build-isolation -e '.[eval]'
python -m models.efficientvit_sam_l0.evaluation.sam_coco_evaluate setup --split fixed1000 --coco-root .runtime/coco
python -m benchmarks.pipeline_accuracy --coco-root .runtime/coco
```

The evaluator excludes detector calibration images from the SAM split. With the report artifacts this leaves 984 images and 7,469 ground-truth SAM prompts. Both detectors use 640 × 480 inputs (height × width), confidence 0.001 and NMS IoU 0.7. The 80 COCO class names were used in CLIP distillation, so the comparison measures known-vocabulary performance.

The printed directory under `outputs/benchmarks/` contains `accuracy.csv`, model and dataset identities, embeddings, and per-image predictions. A is FP32 throughout. B replaces CLIP, C replaces YOLO and D replaces both. A and D also pass their boxes to baseline and pruned INT8 SAM, respectively. Mask AP uses the detector's category and score for each instance. Standalone SAM mIoU uses the same ground-truth boxes for both models.

Use `--limit 3` for a smoke test. To resume, repeat the same command with `--run-dir PATH` pointing to the printed directory. To reuse standalone SAM results, add `--sam-reports FP32_JSON PRUNED_JSON` with matching `fixed1000` quality reports. Without these files the evaluator computes the two scores directly.

## Benchmark index

| Component | What it measures | Script |
| --- | --- | --- |
| Full pipeline | Paired box AP, ground-truth-box mask mIoU and end-to-end mask AP | [pipeline_accuracy.py](pipeline_accuracy.py) |
| Full pipeline | Image-to-masks latency, stage times, detections and prompt cache hits | [pipeline_latency.py](pipeline_latency.py) |
| CLIP | Text encoding latency, weight size, embedding similarity and detection agreement | [clip_text_latency.py](clip_text_latency.py) |
| YOLO | COCO box AP and AP50 for baseline and XNNPACK INT8 on compatible images | [yolo_evaluate.py](../models/yolo_world_v2_small/xnnpack_int8/yolo_evaluate.py) |
| YOLO ONNX | FP32 and INT8 inference latency, model size and detection accuracy | [yolo_onnx_latency.py](../models/yolo_world_v2_small/int8/yolo_onnx_latency.py), [yolo_onnx_evaluate.py](../models/yolo_world_v2_small/int8/yolo_onnx_evaluate.py) |
| SAM | Image encoding and single-mask decoding latency across three backends | [sam_single_object_latency.py](experiments/sam_single_object_latency.py) |
| SAM on COCO | Mean mask IoU by object size using ground-truth boxes | [sam_coco_evaluate.py](../models/efficientvit_sam_l0/evaluation/sam_coco_evaluate.py) |
| SAM pruning | Mask IoU changes and confidence intervals across pruned checkpoints | [sam_pruning_evaluate.py](../models/efficientvit_sam_l0/pruned/sam_pruning_evaluate.py) |
| Moonshine | Word error rate, transcription latency, real-time factor and load time | [moonshine_speech_evaluate.py](../models/moonshine_tiny_streaming_en/evaluation/moonshine_speech_evaluate.py) |

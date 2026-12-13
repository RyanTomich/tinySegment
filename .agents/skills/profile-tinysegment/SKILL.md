---
name: profile-tinysegment
description: Collect and interpret TinySegment CPU latency measurements for the full image-to-masks pipeline, individual stages, and the fixed three-backend first-mask comparison. Use for profiling requests and questions about saved timing data.
---

# Profile TinySegment

For an existing run, read the supplied data file directly. For a new run, use the commands below from the checkout root. Both CSV runners load the models before timing, use one CPU thread, and write each sample after the timed request. [Environment and weight setup](../../../AGENTS.md)

## Profile the pipeline and its components

Use the all-mask profiler for a user-supplied image and prompt, or for ordinary requests about pipeline latency. Each request opens and orients the image, obtains the prompt embedding, detects boxes, and returns all full-resolution masks and their union. [Profiler](../../../benchmarks/pipeline_latency.py)

```sh
.runtime/stage4-env/bin/python -m benchmarks.pipeline_latency tests/fixtures/bus.jpg person
```

Append `--next-image PATH` for each additional frame in order. Each run starts with an empty CLIP cache. Later frames in that run reuse the embedding. The profiler warms up once before both passes. Use `--samples` to change the default of 15 measured sequences per pass. The summary reports median latency per position, per stage, and for the full sequence. Use `--output PATH` for a new CSV at a chosen path. Otherwise the runner prints a fresh `outputs/benchmarks/latency-*/measurements.csv` path. The defaults are `pruned_xnnpack_int8` CLIP, the XNNPACK INT8 detector and prune50 SAM with INT8 stage 3 and 4 entry blocks. Supply `--next-request IMAGE QUERY` to change the prompt within a run. Text inputs skip speech recognition. Select `--clip-variant baseline --detector-variant baseline --segmenter-variant baseline` for a baseline-only run.

- Read `total_ns` from `pass=total` for end-to-end latency.
- Read `image_ns`, `clip_ns`, `detector_ns`, `sam_image_ns`, and `sam_mask_ns` from `pass=stages`. Mask decoding sums the calls for all boxes in that request. Check `detections` when comparing runs. Zero detections gives zero for both SAM timings. An empty timing field means the pass did not measure it.

## Compare three CPU backends on a fixed workload

Use the single-object experiment to compare three backends on the same pruned SAM checkpoint. All three receive the same resident RGB arrays and pinned COCO boxes. [Runner](../../../benchmarks/experiments/sam_single_object_latency.py) · [Fixture manifest](../../../benchmarks/experiments/sam_single_object_latency.json)

```sh
.runtime/stage4-env/bin/python -m benchmarks.experiments.sam_single_object_latency
```

Append `--pruned-checkpoint PATH` to select a checkpoint for all three backends, with matching INT8 programs in the active weights root. The default is `efficientvit_sam_l0/pruned/prune50/best/model.pt`. Each backend gets one warmup and six rounds per image per pass. The summary gives median SAM latency, stage medians, and speedup over PyTorch FP32. A complete run writes 108 rows to the printed CSV path. The adjacent `run.json` identifies the CPU, versions, fixtures, checkpoint, and compiled programs.

- Read `total_ns` from `pass=total` for SAM image encoding through the first mask.
- Read `sam_image_ns` and `sam_mask_ns` from `pass=profile`. For paired comparisons, match backends by `pass`, `image_id`, and `round`. Older files containing `jpeg_ns`, `clip_ns`, and `detector_ns` timed a different workload starting from the JPEG.

## Use saved measurements

Return the CSV path when asked to collect timings. When asked for a summary, select the pass for the requested metric, group comparable samples, and divide nanoseconds by 1,000,000 for milliseconds. Identify the model, workload, timing boundary, and sample count with the result. The total and component passes measure separate requests.

For an older SAM research `report.json`, inspect its own schema and units. Resident first-mask reports store end-to-end timings in `summary_ms` under `encode_prompt.total`, with stage measurements under `profiled_encode_prompt`. Stage 4 operator reports use `original_profile_median_ms`; use the separately timed intact block for whole-block latency.

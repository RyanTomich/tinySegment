---
name: profile-tinysegment
description: Collect and interpret TinySegment CPU latency measurements for the full image-to-masks pipeline, individual stages, and the fixed three-backend first-mask comparison. Use for profiling requests and questions about saved timing data.
---

# Profile TinySegment

For an existing run, read the supplied data file directly. For a new run, use the commands below from the checkout root. Both CSV runners load the models before timing, use one CPU thread, and write each sample after the timed request. [Environment and weight setup](../../../AGENTS.md)

## Profile the pipeline and its components

Use the all-mask profiler for a user-supplied image and prompt, or for ordinary requests about pipeline latency. Each request opens and orients the image, obtains the prompt embedding, detects boxes, and returns all full-resolution masks and their union. [Profiler](../../../benchmarks/latency.py)

```sh
.runtime/stage4-env/bin/python -m benchmarks.latency tests/fixtures/bus.jpg person
```

Append `--next-image PATH` for each additional frame in order. Each run starts with an empty CLIP cache. Later frames in that run reuse the embedding. Use `--warmups` and `--samples` to change the defaults of five warmup sequences and three measured sequences per pass. The summary gives per-position medians, stage rankings, and the median sequence total. Use `--output PATH` for a new CSV at a chosen path. Otherwise the runner prints a fresh `outputs/benchmarks/latency-*/measurements.csv` path. The defaults are baseline CLIP, the XNNPACK INT8 detector and prune50 SAM with INT8 stage 3 and 4 entry blocks. Supply `--next-request IMAGE QUERY` to change the prompt within a run. Text inputs skip speech recognition. Select `--detector-variant baseline --segmenter-variant baseline` for a baseline-only run.

- Read `total_ns` from `pass=total` for end-to-end latency.
- Read `image_ns`, `clip_ns`, `detector_ns`, `sam_image_ns`, and `sam_mask_ns` from `pass=stages`. Mask decoding sums the calls for all boxes in that request. Check `detections` when comparing runs. Zero detections gives zero for both SAM timings. An empty timing field means the pass did not measure it.

## Compare three CPU backends on a fixed workload

Use the single-object experiment for a repeatable PyTorch FP32, XNNPACK FP32, and XNNPACK INT8 comparison. It prepares missing fixtures, weights, and compiled programs. The fixture manifest pins three bird JPEGs. The runner uses the first-mask helper and requires one detection per request. [Runner](../../../benchmarks/experiments/single_object.py) · [Fixture manifest](../../../benchmarks/experiments/single_object.json) · [First-mask helper](../../../benchmarks/experiments/first_mask.py)

```sh
.runtime/stage4-env/bin/python -m benchmarks.experiments.single_object
```

Append `--pruned-checkpoint PATH` to use pruned SAM in the INT8 configuration. Each backend gets one warmup and six rounds per image per pass. A complete run writes 108 rows to the printed CSV path. The adjacent `run.json` identifies the CPU, versions, fixtures, checkpoints, and compiled programs.

- Read `total_ns` from `pass=total` for independent JPEG-to-first-mask latency. The `total_ns` on `pass=profile` rows includes the stage timers.
- Read `jpeg_ns`, `clip_ns`, `detector_ns`, `sam_image_ns`, and `sam_mask_ns` from `pass=profile`. For paired comparisons, match backends by `pass`, `image_id`, and `round`.

## Use saved measurements

Return the CSV path when asked to collect timings. When asked for a summary, select the pass for the requested metric, group comparable samples, and divide nanoseconds by 1,000,000 for milliseconds. Identify the model, workload, timing boundary, and sample count with the result. The total and component passes measure separate requests.

For an older SAM research `report.json`, inspect its own schema and units. Resident first-mask reports store end-to-end timings in `summary_ms` under `encode_prompt.total`, with stage measurements under `profiled_encode_prompt`. Stage 4 operator reports use `original_profile_median_ms`; use the separately timed intact block for whole-block latency.

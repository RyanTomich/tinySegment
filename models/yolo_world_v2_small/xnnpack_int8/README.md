# YOLO-World v2 Small with an XNNPACK INT8 backbone

After [installation](../../../README.md#installation), build from the repository root with the original detector checkpoint. Skip the build if you installed the v1 bundle.

```sh
tinysegment setup-weights
python -m models.yolo_world_v2_small.xnnpack_int8.build --coco-root .runtime/coco
```

The builder fetches or reuses the [16 pinned COCO images](calibration.json) in `.runtime/coco/val2017/` and verifies their SHA-256 hashes. For a custom calibration set, supply JPEGs as positional arguments instead of `--coco-root`. Use a fresh weights directory for a different build.

The loader checks both compiled programs and the original weights used by the PyTorch detection head. The website and latency benchmark use 640 × 480 inputs (height × width after letterboxing). The second program supports 320 × 256.

Older installations can reuse both programs and their manifest by moving the contents of `yolo_world_v2_small/int8/artifacts/xnnpack/` into `yolo_world_v2_small/xnnpack_int8/artifacts/`. The [ONNX experiment](../int8/) has separate evaluation scripts.

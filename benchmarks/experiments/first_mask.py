"""Measure resident CPU latency from opening a JPEG to the first full-resolution mask."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

from tinysegment.pipeline import VARIANTS, load_models


def first_mask(text, detector, sam, image_path, labels, *, stage_ends=None, require_single_box=False):
    """Optionally append one monotonic timestamp after each of the five stages."""
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
    if stage_ends is not None:
        stage_ends.append(perf_counter_ns())
    embeddings = text.encode(labels)
    if stage_ends is not None:
        stage_ends.append(perf_counter_ns())
    boxes = detector.detect(image, embeddings, labels, confidence=.25, iou=.7, image_size=640)['boxes']
    if stage_ends is not None:
        stage_ends.append(perf_counter_ns())
    if require_single_box and len(boxes) != 1:
        raise ValueError(f'{image_path}: expected one detection, got {len(boxes)}')
    if not boxes:
        raise ValueError('No detections for this image and prompt. First-mask latency is undefined.')
    sam.predictor.set_image(np.asarray(image))
    if stage_ends is not None:
        stage_ends.append(perf_counter_ns())
    result = sam.predictor.predict(box=np.asarray(boxes[0], dtype=np.float32), multimask_output=False)
    if stage_ends is not None:
        stage_ends.append(perf_counter_ns())
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('prompt')
    for stage in ('detector', 'segmenter'):
        parser.add_argument(f'--{stage}-variant', choices=VARIANTS[stage], default='baseline')
    parser.add_argument('--weights-dir', type=Path)
    parser.add_argument('--warmups', type=int, default=5)
    parser.add_argument('--samples', type=int, default=30)
    args = parser.parse_args(argv)
    if args.warmups < 0 or args.samples < 1:
        parser.error('warmups must be nonnegative and samples must be positive')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    if args.detector_variant == 'xnnpack_int8' or args.segmenter_variant == 'int8_stage3_stage4':
        from executorch.extension.pybindings.portable_lib import _unsafe_reset_threadpool
        _unsafe_reset_threadpool(1)
    stages = load_models(weights_dir=args.weights_dir, detector_variant=args.detector_variant,
                         segmenter_variant=args.segmenter_variant, device='cpu')
    labels = [args.prompt]
    samples_ms = []
    with torch.inference_mode():
        for _ in range(args.warmups):
            first_mask(*stages, args.image, labels)
        for _ in range(args.samples):
            start = perf_counter_ns()
            result = first_mask(*stages, args.image, labels)
            samples_ms.append((perf_counter_ns() - start) / 1e6)
            del result
    print(json.dumps(dict(detector=args.detector_variant, segmenter=args.segmenter_variant,
                          image=str(args.image), prompt=args.prompt, threads=1, warmups=args.warmups,
                          samples_ms=samples_ms, median_ms=np.median(samples_ms),
                          p95_ms=np.percentile(samples_ms, 95)), indent=2))


if __name__ == '__main__':
    main()

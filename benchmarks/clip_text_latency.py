"""Compare CLIP text encoders on one CPU thread.

The timed region is ``text.encode``. JPEG-to-mask timing stays on ``python -m benchmarks.pipeline_latency``.
Accuracy is the cosine of each prompt with original CLIP and the bus-fixture detections
that those embeddings produce. TinyCLIP embeddings do not yield a person box on that
fixture at the benchmark's confidence, so the end-to-end boundary is undefined for it.
"""
import argparse
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns

if __name__ == '__main__':
    for variable in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[variable] = '1'

import numpy as np
import torch

from tinysegment.pipeline import VARIANTS as PIPELINE_VARIANTS, load_stage

VARIANTS = ('baseline', 'tinyclip', 'int16', 'int8', 'xnnpack_int8', 'pruned', 'pruned_int8', 'pruned_xnnpack_int8')
COMPILED = {'tinyclip_int8', 'xnnpack_int8', 'pruned_xnnpack_int8'}
LABELS = ('person', 'bus', 'car')


def order(names, index):
    names = tuple(names)
    shift = index % len(names)
    return names[shift:] + names[:shift]


def collect(encoders, labels, warmups, samples):
    names = tuple(encoders)
    samples_ms = {name: [] for name in names}
    with torch.inference_mode():
        for index in range(warmups):
            for name in order(names, index):
                encoders[name].encode(labels)
        for index in range(samples):
            for name in order(names, index):
                start = perf_counter_ns()
                encoders[name].encode(labels)
                samples_ms[name].append((perf_counter_ns() - start) / 1e6)
    return samples_ms


def summary(samples_ms):
    return {'samples_ms': samples_ms, 'median_ms': float(np.median(samples_ms)),
            'p95_ms': float(np.percentile(samples_ms, 95))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path, nargs='?', default=Path('tests/fixtures/bus.jpg'))
    parser.add_argument('prompt', nargs='?', default='person')
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS))
    parser.add_argument('--weights-dir', type=Path)
    parser.add_argument('--warmups', type=int, default=5)
    parser.add_argument('--samples', type=int, default=30)
    args = parser.parse_args(argv)
    if args.warmups < 0 or args.samples < 1:
        parser.error('warmups must be nonnegative and samples must be positive')
    if not args.image.is_file():
        parser.error(f'Image not found: {args.image}')
    unknown = [name for name in args.variants if name not in PIPELINE_VARIANTS['clip']]
    if unknown or len(args.variants) != len(set(args.variants)):
        parser.error(f'variants must be distinct clip variants, not {args.variants}')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if any(name in COMPILED for name in args.variants):
        from executorch.extension.pybindings.portable_lib import _unsafe_reset_threadpool
        _unsafe_reset_threadpool(1)
    labels = [args.prompt]
    selected = tuple(args.variants)
    encoders = {name: load_stage('clip', name, weights_dir=args.weights_dir, device='cpu') for name in selected}
    samples = collect(encoders, labels, args.warmups, args.samples)
    paired = {}
    if 'baseline' in encoders:
        for name in selected:
            if name == 'baseline':
                continue
            paired[f'baseline_minus_{name}_ms'] = summary([
                base - other for base, other in zip(samples['baseline'], samples[name], strict=True)])
    report = {
        'boundary': 'text.encode',
        'image': str(args.image),
        'prompt': args.prompt,
        'threads': 1,
        'warmups': args.warmups,
        'cpu': platform.processor() or platform.machine(),
        'platform': platform.platform(),
        'variants': {name: summary(samples[name]) for name in selected},
        'paired': paired,
        **accuracy(encoders, args.image),
    }
    print(json.dumps(report, indent=2))


def text_parameter_bytes(model):
    """FP32 bytes of text parameters. Vision weights and the logit scale are excluded."""
    total = 0
    for name, param in model.named_parameters():
        if name.startswith('visual.') or name.startswith('_image_encoder') or 'logit_scale' in name:
            continue
        total += param.numel() * param.element_size()
    return total


def weight_bytes(stage):
    """Artifact size on disk and resident weight bytes for one encoder."""
    metadata = stage.metadata
    if 'resident_bytes' in metadata:
        resident = metadata['resident_bytes']
    else:
        resident = text_parameter_bytes(stage.model)
    if 'artifact_bytes' in metadata:
        artifact = metadata['artifact_bytes']
    elif 'programs' in metadata:
        artifact = sum(item['bytes'] for item in metadata['programs'].values())
    else:
        artifact = Path(stage.checkpoint).stat().st_size
    return {'artifact_bytes': artifact, 'resident_bytes': resident}


def accuracy(encoders, image_path):
    """Untimed embedding agreement and bus-fixture detections. Not part of the latency samples."""
    from PIL import Image, ImageOps
    cosine = {}
    for label in LABELS:
        features = {name: stage.encode([label])[0, 0] for name, stage in encoders.items()}
        if 'baseline' not in features:
            continue
        cosine[label] = {
            name: float(torch.dot(features['baseline'], vector))
            for name, vector in features.items() if name != 'baseline'}
    detector = load_stage('detector', device='cpu')
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
    detections = {}
    for label in LABELS:
        detections[label] = {}
        for name, stage in encoders.items():
            found = detector.detect(image, stage.encode([label]), [label], confidence=.25, iou=.7, image_size=640)
            scores = found['scores']
            detections[label][name] = {'count': len(found['boxes']), 'top_score': scores[0] if scores else None}
    return {'bytes': {name: weight_bytes(stage) for name, stage in encoders.items()},
            'embedding_cosine': cosine, 'detections': detections}


if __name__ == '__main__':
    main()

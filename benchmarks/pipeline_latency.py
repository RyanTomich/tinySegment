"""Profile a resident TinySegment CPU request from opening an image to all masks."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
import os
from pathlib import Path
from statistics import median
from tempfile import mkdtemp
from time import perf_counter_ns
from unittest.mock import patch

# The numerical libraries read these limits at import time.
if __name__ == '__main__':
    for variable in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[variable] = '1'

import cv2
from PIL import Image, ImageOps
import torch

from models.efficientvit_sam_l0.int8_stage3_stage4 import INT8_VARIANT, PRUNED_INT8_VARIANT
from models.storage import validate_output_path
from tinysegment.pipeline import PIPELINE_VARIANTS, VARIANTS, cached_text_encoder, load_models, segment_image

STAGE_NAMES = {
    'image_ns': 'Image loading', 'clip_ns': 'CLIP text encoding', 'detector_ns': 'YOLO detection',
    'sam_image_ns': 'SAM image encoding', 'sam_mask_ns': 'SAM mask decoding',
}
STAGES = tuple(STAGE_NAMES)


def read_image(path):
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert('RGB')


@torch.inference_mode()
def profile(models, image, prompt, *, image_size, warmups, samples, write_row, next_images=(), next_requests=()):
    text, detector, sam = models
    encode = cached_text_encoder(text)

    requests = [(image, (prompt,))]
    requests.extend((path, (prompt,)) for path in next_images)
    requests.extend((path, (query,)) for path, query in next_requests)

    def request(path, labels, decode):
        rgb = decode(path)
        embeddings = encode(labels)
        return segment_image(rgb, labels, embeddings, detector, sam, image_size=image_size)

    for _ in range(warmups):
        encode.cache_clear()
        for path, labels in requests:
            request(path, labels, read_image)

    # Sum repeated predictor calls within a request. Skipped SAM calls take zero time.
    def timed(function, field):
        def measure(*args, **kwargs):
            start = perf_counter_ns()
            result = function(*args, **kwargs)
            durations[field] += perf_counter_ns() - start
            return result
        return measure

    for mode in ('total', 'stages'):
        with ExitStack() as stack:
            decode = read_image
            if mode == 'stages':
                decode = timed(read_image, 'image_ns')
                for obj, method, field in ((text, 'encode', 'clip_ns'), (detector, 'detect', 'detector_ns'),
                                           (sam.predictor, 'set_image', 'sam_image_ns'),
                                           (sam.predictor, 'predict', 'sam_mask_ns')):
                    stack.enter_context(patch.object(obj, method, timed(getattr(obj, method), field)))

            for sample in range(1, samples + 1):
                encode.cache_clear()
                for position, (path, labels) in enumerate(requests, start=1):
                    hits = encode.cache_info().hits
                    if mode == 'total':
                        start = perf_counter_ns()
                        detections, masks = request(path, labels, decode)
                        durations = {'total_ns': perf_counter_ns() - start}
                    else:
                        durations = dict.fromkeys(STAGES, 0)
                        detections, masks = request(path, labels, decode)
                    write_row({'pass': mode, 'sample': sample, 'image_position': position, 'image': path, 'prompt': labels[0],
                               'detections': len(detections['boxes']), 'clip_cache_hit': encode.cache_info().hits > hits,
                               **durations})
                    del detections, masks


def print_summary(rows):
    totals = defaultdict(list)
    stages = defaultdict(list)
    sequences = defaultdict(int)
    for row in rows:
        position = int(row['image_position'])
        if row['pass'] == 'total':
            totals[position].append(row)
            sequences[row['sample']] += int(row['total_ns'])
        else:
            stages[position].append(row)

    print(f'Median latency over {len(sequences)} runs (ms)')
    for position, requests in totals.items():
        total_ms = median(int(row['total_ns']) for row in requests) / 1e6
        counts = sorted({int(row['detections']) for row in requests})
        hits = sum(row['clip_cache_hit'] == 'True' for row in requests)
        print(f"\n{position}. {requests[0]['image']}  ({requests[0]['prompt']})    {total_ms:.2f} ms    "
              f"detections {', '.join(map(str, counts))}    CLIP hits {hits}/{len(requests)}")
        medians = {field: median(int(row[field]) for row in stages[position]) for field in STAGES}
        print(f"{'Stage':<20}  {'Median (ms)':>12}")
        for field in sorted(medians, key=medians.get, reverse=True):
            print(f'{STAGE_NAMES[field]:<20}  {medians[field] / 1e6:12.2f}')
    if len(totals) > 1:
        print(f'\nMedian sequence total    {median(sequences.values()) / 1e6:.2f} ms')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('prompt')
    parser.add_argument('--next-image', dest='sequence', metavar='PATH', nargs=1, action='append', default=[],
                        help='append an image for the same prompt (repeatable, processed in order)')
    parser.add_argument('--next-request', dest='sequence', nargs=2, metavar=('IMAGE', 'QUERY'), action='append',
                        help='append an image with a new text query (repeatable)')
    parser.add_argument('--warmups', type=int, default=5, help='untimed sequence runs')
    parser.add_argument('--samples', type=int, default=3, help='measured sequence runs per pass (default: 3)')
    parser.add_argument('--output', type=Path, help='new CSV path (default: a fresh directory under outputs/benchmarks)')
    parser.add_argument('--weights-dir', type=Path)
    parser.add_argument('--segmenter-program-dir', type=Path)
    for stage, variants in VARIANTS.items():
        parser.add_argument(f'--{stage}-variant', choices=variants, default=PIPELINE_VARIANTS[stage])
        parser.add_argument(f'--{stage}-checkpoint', type=Path)
    args = parser.parse_args(argv)
    if args.warmups < 0 or args.samples < 1 or not args.prompt.strip():
        parser.error('Provide a nonempty prompt, nonnegative warmups, and at least one sample')

    next_requests = []
    prompt = args.prompt.strip()
    for item in args.sequence:
        if len(item) == 2:
            prompt = item[1].strip()
        if not prompt:
            parser.error('Every request needs a nonempty prompt')
        next_requests.append((Path(item[0]), prompt))

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    compiled = args.clip_variant == 'xnnpack_int8' or args.detector_variant == 'xnnpack_int8'
    if compiled or args.segmenter_variant in (INT8_VARIANT, PRUNED_INT8_VARIANT):
        from executorch.extension.pybindings.portable_lib import _unsafe_reset_threadpool
        _unsafe_reset_threadpool(1)
    variants = {f'{stage}_variant': getattr(args, f'{stage}_variant') for stage in VARIANTS}
    checkpoints = {f'{stage}_checkpoint': getattr(args, f'{stage}_checkpoint') for stage in VARIANTS}
    models = load_models(device='cpu', weights_dir=args.weights_dir, segmenter_program_dir=args.segmenter_program_dir,
                         **variants, **checkpoints)
    path = args.output
    if path is None:
        root = Path(__file__).resolve().parents[1] / 'outputs/benchmarks'
        root.mkdir(parents=True, exist_ok=True)
        path = Path(mkdtemp(prefix='latency-', dir=root)) / 'measurements.csv'
    else:
        images = [args.image, *(path for path, _ in next_requests)]
        path = validate_output_path(path, weights_dir=args.weights_dir, inputs=[*images, *checkpoints.values()])
        path.parent.mkdir(parents=True, exist_ok=True)

    sam = models[2]
    context = {**variants, 'segmenter_checkpoint': str(sam.checkpoint),
               'pruned_checkpoint_sha256': sam.metadata.get('pruned', {}).get('sha256', '')}
    fields = ['pass', 'sample', 'image_position', 'image', 'prompt', *context, 'detections', 'clip_cache_hit', 'total_ns', *STAGES]
    with path.open('x', newline='', buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        profile(models, args.image, args.prompt.strip(), image_size=None,
                warmups=args.warmups, samples=args.samples, next_requests=next_requests,
                write_row=lambda row: writer.writerow(context | row))
    with path.open(newline='') as stream:
        print_summary(csv.DictReader(stream))
    print(path)


if __name__ == '__main__':
    main()

"""Profile a resident TinySegment CPU request from opening an image to all masks."""
import argparse
from contextlib import ExitStack
import csv
import os
from pathlib import Path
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
from tinysegment.pipeline import VARIANTS, load_models, segment_image

STAGES = ('image_ns', 'clip_ns', 'detector_ns', 'sam_image_ns', 'sam_mask_ns')


def read_image(path):
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert('RGB')


@torch.inference_mode()
def profile(models, image, prompt, *, image_size, warmups, samples, write_row):
    text, detector, sam = models
    labels = [prompt]

    def request(decode):
        rgb = decode(image)
        embeddings = text.encode(labels)
        return segment_image(rgb, labels, embeddings, detector, sam, image_size=image_size)

    for _ in range(warmups):
        request(read_image)

    for sample in range(1, samples + 1):
        start = perf_counter_ns()
        detections, masks = request(read_image)
        elapsed = perf_counter_ns() - start
        write_row({'pass': 'total', 'sample': sample, 'detections': len(detections['boxes']), 'total_ns': elapsed})
        del detections, masks

    # Sum repeated predictor calls within a request. Skipped SAM calls take zero time.
    def timed(function, field):
        def measure(*args, **kwargs):
            start = perf_counter_ns()
            result = function(*args, **kwargs)
            durations[field] += perf_counter_ns() - start
            return result
        return measure

    decode = timed(read_image, 'image_ns')
    with ExitStack() as stack:
        for obj, method, field in ((text, 'encode', 'clip_ns'), (detector, 'detect', 'detector_ns'),
                                   (sam.predictor, 'set_image', 'sam_image_ns'),
                                   (sam.predictor, 'predict', 'sam_mask_ns')):
            stack.enter_context(patch.object(obj, method, timed(getattr(obj, method), field)))
        for sample in range(1, samples + 1):
            durations = dict.fromkeys(STAGES, 0)
            detections, masks = request(decode)
            write_row({'pass': 'stages', 'sample': sample, 'detections': len(detections['boxes']), **durations})
            del detections, masks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('prompt')
    parser.add_argument('--warmups', type=int, default=5)
    parser.add_argument('--samples', type=int, default=30, help='measured requests per pass')
    parser.add_argument('--output', type=Path, help='new CSV path (default: a fresh directory under outputs/benchmarks)')
    parser.add_argument('--weights-dir', type=Path)
    parser.add_argument('--segmenter-program-dir', type=Path)
    for stage, variants in VARIANTS.items():
        parser.add_argument(f'--{stage}-variant', choices=variants, default='baseline')
        parser.add_argument(f'--{stage}-checkpoint', type=Path)
    args = parser.parse_args(argv)
    if args.warmups < 0 or args.samples < 1 or not args.prompt.strip():
        parser.error('Provide a nonempty prompt, nonnegative warmups, and at least one sample')

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    compiled_detector = args.detector_variant == 'xnnpack_int8'
    if compiled_detector or args.segmenter_variant in (INT8_VARIANT, PRUNED_INT8_VARIANT):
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
        path = validate_output_path(path, weights_dir=args.weights_dir, inputs=[args.image, *checkpoints.values()])
        path.parent.mkdir(parents=True, exist_ok=True)

    context = {'image': args.image, 'prompt': args.prompt.strip(), **variants}
    fields = ['pass', 'sample', *context, 'detections', 'total_ns', *STAGES]
    with path.open('x', newline='', buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        profile(models, args.image, context['prompt'], image_size=(640, 480) if compiled_detector else 640,
                warmups=args.warmups, samples=args.samples, write_row=lambda row: writer.writerow(context | row))
    print(path)


if __name__ == '__main__':
    main()

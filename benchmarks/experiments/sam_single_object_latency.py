"""Benchmark three backends for pruned SAM on resident RGB images and fixed COCO boxes."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
from itertools import pairwise, permutations
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter_ns

# Accelerate and OpenMP read their limits when the numerical libraries load.
if __name__ == '__main__':
    for variable in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[variable] = '1'

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

from models.coco import BASE_URL, download, prepare_file
from models.efficientvit_sam_l0.int8_stage3_stage4 import PRUNED_INT8_VARIANT, build as sam_build
from models.efficientvit_sam_l0.int8_stage3_stage4.calibration import CALIBRATION as SAM_CALIBRATION
from models.efficientvit_sam_l0.int8_stage3_stage4.loader import RuntimeBlock, program_paths
from models.storage import sha256, verify_download
from tinysegment.pipeline import default_pruned_checkpoint, load_stage

if __package__:
    from .sam_first_mask import first_mask
else:  # Also support running this file directly.
    from sam_first_mask import first_mask

ROOT = Path(__file__).resolve().parents[2]
COCO = ROOT / '.runtime/coco'
CACHE = ROOT / '.runtime/single-object'
OUTPUT = ROOT / 'outputs/benchmarks'
MANIFEST_PATH = Path(__file__).with_suffix('.json')
STAGES = ('sam_image_ns', 'sam_mask_ns')
FIELDS = ['pass', 'round', 'backend_position', 'image_id', 'backend', *STAGES, 'total_ns']
SEED = 42
WARMUPS = 1
ROUNDS = 6  # All permutations of three backends.


def prepare_jpeg(entry):
    path = COCO / 'val2017' / entry['file']
    prepare_file(path, lambda stream: download(f'{BASE_URL}/val2017/{path.name}', stream),
                 lambda candidate: verify_download(candidate, entry))
    return path


def export_fp32(module, example, path):
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import to_edge_transform_and_lower

    exported = torch.export.export(module.eval(), (example,))
    edge = to_edge_transform_and_lower(exported, partitioner=[XnnpackPartitioner()])
    with path.open('wb') as stream:
        edge.to_executorch().write_to_file(stream)


@torch.no_grad()
def fp32_bundle(sam, fixture, versions):
    recipe = ['pruned-sam-fp32-v1', versions, sam.metadata['pruned']['sha256'],
              sha256(__file__), sha256(sam_build.__file__)]
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]
    directory = CACHE / f'fp32-{key}'
    filenames = ['stage3-fp32.pte', 'stage4-fp32.pte']
    if not directory.exists():
        print('Building XNNPACK FP32 pruned SAM programs…', flush=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=CACHE) as temporary:
            bundle = Path(temporary) / 'bundle'
            bundle.mkdir()
            for index in (3, 4):
                example, _ = sam_build.capture(sam, fixture, index)
                block = sam_build.folded_block(sam_build.entry(sam, index))
                export_fp32(block, example, bundle / f'stage{index}-fp32.pte')
            hashes = {name: sha256(bundle / name) for name in filenames}
            (bundle / 'sha256.json').write_text(json.dumps(hashes))
            try:
                bundle.rename(directory)
            except OSError:
                if not directory.is_dir():
                    raise
    hashes = {name: sha256(directory / name) for name in filenames}
    if hashes != json.loads((directory / 'sha256.json').read_text()):
        raise ValueError(f'FP32 program checksum mismatch in {directory}')
    return directory, hashes


def prepare_models(fixture, versions, checkpoint):
    sam = load_stage('segmenter', 'pruned', checkpoint=checkpoint)
    fp32_dir, fp32_hashes = fp32_bundle(sam, fixture, versions)
    fp32_sam = load_stage('segmenter', 'pruned', checkpoint=checkpoint)
    for index in (3, 4):
        fp32_sam.model.image_encoder.backbone.stages[index].op_list[0] = RuntimeBlock(
            fp32_dir / f'stage{index}-fp32.pte').eval()

    programs = program_paths(variant=PRUNED_INT8_VARIANT)
    if not all(path.is_file() for path in programs.values()):
        sam_build.build(COCO, pruned_checkpoint=checkpoint)
    int8_sam = load_stage('segmenter', PRUNED_INT8_VARIANT, checkpoint=checkpoint)
    int8_hashes = {path.name: int8_sam.metadata[f'stage{index}_program']['sha256']
                   for index, path in programs.items()}
    models = {'pytorch_fp32': sam, 'xnnpack_fp32': fp32_sam, 'xnnpack_int8': int8_sam}
    return models, {'xnnpack_fp32': fp32_hashes, 'xnnpack_int8': int8_hashes}


def schedule(images, backends):
    rng = random.Random(SEED)
    orders = list(permutations(backends))
    by_image = {image: rng.sample(orders, ROUNDS) for image in images}
    for index in range(ROUNDS):
        for image in rng.sample(list(images), len(images)):
            for position, backend in enumerate(by_image[image][index], start=1):
                yield index + 1, position, image, backend


@torch.inference_mode()
def measure(models, inputs, write_row):
    warmup_image, warmup_box = next(iter(inputs.values()))
    for sam in models.values():
        for _ in range(WARMUPS):
            first_mask(sam, warmup_image, warmup_box)

    for mode in ('profile', 'total'):
        for repeat, position, image, backend in schedule(inputs, models):
            ends = [] if mode == 'profile' else None
            sam = models[backend]
            rgb, box = inputs[image]
            start = perf_counter_ns()
            result = first_mask(sam, rgb, box, stage_ends=ends)
            elapsed = perf_counter_ns() - start
            del result
            row = {'pass': mode, 'round': repeat, 'backend_position': position,
                   'image_id': image, 'backend': backend, 'total_ns': elapsed}
            if ends is not None:
                durations = (b - a for a, b in pairwise([start, *ends]))
                row.update(zip(STAGES, durations, strict=True))
            write_row(row)


def print_summary(rows):
    totals = defaultdict(list)
    profiles = defaultdict(list)
    for row in rows:
        if row['pass'] == 'total':
            totals[row['backend']].append(int(row['total_ns']))
        else:
            profiles[row['backend']].append(row)

    baseline = median(totals['pytorch_fp32'])
    print('Median pruned SAM latency from RGB image and box to first mask (ms)')
    print(f"{'Backend':<16} {'Total':>8} {'Speedup':>8} {'SAM image':>10} {'SAM mask':>9}")
    for backend in sorted(totals):
        total = median(totals[backend])
        image_ms, mask_ms = [median(int(row[field]) for row in profiles[backend]) / 1e6 for field in STAGES]
        print(f'{backend:<16} {total / 1e6:8.2f} {baseline / total:7.2f}x {image_ms:10.2f} {mask_ms:9.2f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pruned-checkpoint', type=Path, metavar='PATH', default=default_pruned_checkpoint(),
                        help='pruned SAM checkpoint for all three backends (default: prune50/best/model.pt)')
    args = parser.parse_args()

    from executorch.extension.pybindings.portable_lib import _unsafe_reset_threadpool

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    _unsafe_reset_threadpool(1)
    manifest = json.loads(MANIFEST_PATH.read_text())
    inputs = {}
    for entry in manifest['fixtures']:
        path = prepare_jpeg(entry)
        with Image.open(path) as source:
            rgb = np.asarray(ImageOps.exif_transpose(source).convert('RGB'))
        inputs[path.stem] = (rgb, np.asarray(entry['box_xyxy'], dtype=np.float32))
    versions = {name: version(name) for name in ('torch', 'torchvision', 'executorch', 'torchao',
                                                  'numpy', 'pillow', 'opencv-python')}
    models, programs = prepare_models(next(iter(inputs.values()))[0], versions, args.pruned_checkpoint)

    cpu = platform.processor() or platform.machine()
    if platform.system() == 'Darwin':
        hardware = subprocess.run(['system_profiler', 'SPHardwareDataType', '-json'], capture_output=True)
        if hardware.returncode == 0:
            cpu = json.loads(hardware.stdout)['SPHardwareDataType'][0].get('chip_type', cpu)
    metadata = dict(cpu=cpu, platform=platform.platform(), python=platform.python_version(), versions=versions,
                    threads=1, warmups_per_backend=WARMUPS, rounds=ROUNDS, seed=SEED,
                    workload='sam_rgb_and_box_to_first_mask', inputs=manifest,
                    sam_calibration=SAM_CALIBRATION, benchmark_sha256=sha256(__file__),
                    first_mask_sha256=sha256(Path(__file__).with_name('sam_first_mask.py')),
                    compiled_modules=['SAM backbone stage 3 and 4 entry blocks'],
                    int8_segmenter_variant=PRUNED_INT8_VARIANT, programs=programs,
                    checkpoints={'pruned_segmenter': models['pytorch_fp32'].metadata['pruned']['sha256']},
                    pruned_checkpoint_path=str(models['pytorch_fp32'].checkpoint))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-')
    directory = Path(mkdtemp(prefix=prefix, dir=OUTPUT))
    (directory / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
    csv_path = directory / 'measurements.csv'
    with csv_path.open('x', newline='', buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        measure(models, inputs, writer.writerow)
    with csv_path.open(newline='') as stream:
        print_summary(csv.DictReader(stream))
    print(csv_path)


if __name__ == '__main__':
    main()

"""Benchmark three resident CPU pipelines on the same three single-bird JPEGs."""
import argparse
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

from models.efficientvit_sam_l0.evaluation.coco_data import BASE_URL, download, prepare_file
from models.efficientvit_sam_l0.int8_stage3_stage4 import INT8_VARIANT, PRUNED_INT8_VARIANT, build as sam_build
from models.efficientvit_sam_l0.int8_stage3_stage4.calibration import CALIBRATION as SAM_CALIBRATION
from models.efficientvit_sam_l0.int8_stage3_stage4.loader import RuntimeBlock, program_paths
from models.storage import MANIFEST, default_weights_dir, setup_weights, sha256, verify_download
from models.yolo_world_v2_small.xnnpack_int8 import loader as yolo
from tinysegment.pipeline import load_stage

if __package__:
    from .first_mask import first_mask
else:  # Also support running this file directly.
    from first_mask import first_mask

ROOT = Path(__file__).resolve().parents[2]
COCO = ROOT / '.runtime/coco'
CACHE = ROOT / '.runtime/single-object'
OUTPUT = ROOT / 'outputs/benchmarks'
MANIFEST_PATH = Path(__file__).with_suffix('.json')
PRUNED_BACKEND = 'xnnpack_int8_pruned_sam'
STAGES = ('jpeg_ns', 'clip_ns', 'detector_ns', 'sam_image_ns', 'sam_mask_ns')
FIELDS = ['pass', 'round', 'backend_position', 'image_id', 'prompt', 'backend', *STAGES, 'total_ns']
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
def fp32_bundle(detector, sam, fixture, versions):
    from models.yolo_world_v2_small.xnnpack_int8 import build as yolo_build

    # A different checkpoint, exporter or toolchain gets its own cached programs.
    recipe = ['fp32-v1', versions, MANIFEST['detector']['sha256'], MANIFEST['segmenter']['sha256'],
              sha256(yolo_build.__file__), sha256(yolo.__file__), sha256(sam_build.__file__)]
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]
    directory = CACHE / f'fp32-{key}'
    filenames = [*yolo.PROGRAMS.values(), 'stage3-fp32.pte', 'stage4-fp32.pte']
    if not directory.exists():
        print('Building XNNPACK FP32 detector and SAM programs…', flush=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=CACHE) as temporary:
            bundle = Path(temporary) / 'bundle'
            bundle.mkdir()
            backbone = yolo_build.Backbone(detector.model)
            for (height, width), filename in yolo.PROGRAMS.items():
                export_fp32(backbone, torch.zeros(1, 3, height, width), bundle / filename)
            with Image.open(fixture) as source:
                rgb = ImageOps.exif_transpose(source).convert('RGB')
            for index in (3, 4):
                example, _ = sam_build.capture(sam, rgb, index)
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


def prepare_detector(calibration, weights):
    from models.yolo_world_v2_small.xnnpack_int8.build import build as build_detector

    directory = yolo.program_dir(weights)
    if (directory / 'manifest.json').is_file():
        manifest = yolo.read_manifest(directory)
        if manifest['calibration_images'] == calibration:
            return load_stage('detector', 'xnnpack_int8', weights_dir=weights), manifest
    # Keep separately calibrated builds in the checkout available to their original callers.
    key = hashlib.sha256(json.dumps(calibration, sort_keys=True).encode()).hexdigest()[:16]
    private_root = CACHE / f'detector-{key}'
    if not yolo.program_dir(private_root).exists():
        checkpoint = MANIFEST['detector']
        source = weights / checkpoint['file']
        prepare_file(private_root / checkpoint['file'], lambda stream: stream.write(source.read_bytes()),
                     lambda path: verify_download(path, checkpoint))
        build_detector([prepare_jpeg(entry) for entry in calibration], private_root)
    manifest = yolo.read_manifest(yolo.program_dir(private_root))
    if manifest['calibration_images'] != calibration:
        raise ValueError(f'Calibration mismatch in benchmark detector cache {private_root}')
    return load_stage('detector', 'xnnpack_int8', weights_dir=private_root), manifest


def prepare_models(manifest, fixture, versions, pruned_checkpoint=None):
    weights = default_weights_dir()
    if any(not (weights / entry['file']).is_file() for entry in MANIFEST.values()):
        setup_weights(weights)
    int8_detector, detector_manifest = prepare_detector(manifest['detector_calibration'], weights)
    variant = PRUNED_INT8_VARIANT if pruned_checkpoint is not None else INT8_VARIANT
    int8_backend = PRUNED_BACKEND if pruned_checkpoint is not None else 'xnnpack_int8'
    if not all(path.is_file() for path in program_paths(variant=variant).values()):
        sam_build.build(COCO, pruned_checkpoint=pruned_checkpoint)
    int8_sam = load_stage('segmenter', variant, checkpoint=pruned_checkpoint)

    text = load_stage('clip')
    detector, sam = load_stage('detector'), load_stage('segmenter')
    fp32_dir, fp32_hashes = fp32_bundle(detector, sam, fixture, versions)
    native = load_stage('detector')
    compiled = yolo.BackboneAndHead(yolo.CompiledBackbone(fp32_dir), native.model)
    fp32_detector = yolo.XnnpackDetector(compiled, native.checkpoint, 'detector')
    fp32_sam = load_stage('segmenter')
    for index in (3, 4):
        fp32_sam.model.image_encoder.backbone.stages[index].op_list[0] = RuntimeBlock(
            fp32_dir / f'stage{index}-fp32.pte').eval()
    models = {
        'pytorch_fp32': (text, detector, sam),
        'xnnpack_fp32': (text, fp32_detector, fp32_sam),
        int8_backend: (text, int8_detector, int8_sam),
    }
    int8_hashes = {name: item['sha256'] for name, item in detector_manifest['programs'].items()}
    for index, path in program_paths(variant=variant).items():
        int8_hashes[path.name] = int8_sam.metadata[f'stage{index}_program']['sha256']
    return models, {'xnnpack_fp32': fp32_hashes, int8_backend: int8_hashes}


def schedule(images, backends):
    rng = random.Random(SEED)
    orders = list(permutations(backends))
    by_image = {image: rng.sample(orders, ROUNDS) for image in images}
    for index in range(ROUNDS):
        for image in rng.sample(list(images), len(images)):
            for position, backend in enumerate(by_image[image][index], start=1):
                yield index + 1, position, image, backend


@torch.inference_mode()
def measure(models, paths, labels, write_row):
    warmup_image = next(iter(paths.values()))
    for stages in models.values():
        for _ in range(WARMUPS):
            first_mask(*stages, warmup_image, labels, require_single_box=True)

    for mode in ('profile', 'total'):
        for repeat, position, image, backend in schedule(paths, models):
            ends = [] if mode == 'profile' else None
            stages, path = models[backend], paths[image]
            start = perf_counter_ns()
            result = first_mask(*stages, path, labels, stage_ends=ends, require_single_box=True)
            elapsed = perf_counter_ns() - start
            del result
            row = {'pass': mode, 'round': repeat, 'backend_position': position,
                   'image_id': image, 'prompt': labels[0], 'backend': backend, 'total_ns': elapsed}
            if ends is not None:
                durations = (b - a for a, b in pairwise([start, *ends]))
                row.update(zip(STAGES, durations, strict=True))
            write_row(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pruned-checkpoint', type=Path, metavar='PATH',
                        help='use this pruned SAM checkpoint with INT8 stage 3 and 4 entry blocks')
    args = parser.parse_args()

    from executorch.extension.pybindings.portable_lib import _unsafe_reset_threadpool

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    _unsafe_reset_threadpool(1)
    manifest = json.loads(MANIFEST_PATH.read_text())
    paths = {Path(entry['file']).stem: prepare_jpeg(entry) for entry in manifest['fixtures']}
    versions = {name: version(name) for name in ('torch', 'torchvision', 'executorch', 'torchao',
                                                  'numpy', 'pillow', 'opencv-python')}
    models, programs = prepare_models(manifest, next(iter(paths.values())), versions, args.pruned_checkpoint)

    cpu = platform.processor() or platform.machine()
    if platform.system() == 'Darwin':
        hardware = subprocess.run(['system_profiler', 'SPHardwareDataType', '-json'], capture_output=True)
        if hardware.returncode == 0:
            cpu = json.loads(hardware.stdout)['SPHardwareDataType'][0].get('chip_type', cpu)
    metadata = dict(cpu=cpu, platform=platform.platform(), python=platform.python_version(), versions=versions,
                    threads=1, warmups_per_backend=WARMUPS, rounds=ROUNDS, seed=SEED,
                    detector_settings=dict(image_size=640, confidence=.25, iou=.7), inputs=manifest,
                    sam_calibration=SAM_CALIBRATION,
                    benchmark_sha256=sha256(__file__),
                    first_mask_sha256=sha256(Path(__file__).with_name('first_mask.py')),
                    compiled_modules=['YOLO layers 0–9', 'SAM backbone stage 3 and 4 entry blocks'],
                    checkpoints={stage: entry['sha256'] for stage, entry in MANIFEST.items()}, programs=programs)
    metadata['int8_segmenter_variant'] = PRUNED_INT8_VARIANT if args.pruned_checkpoint else INT8_VARIANT
    if args.pruned_checkpoint:
        pruned_sam = models[PRUNED_BACKEND][2]
        metadata['checkpoints']['pruned_segmenter'] = pruned_sam.metadata['pruned']['sha256']
        metadata['pruned_checkpoint_path'] = str(pruned_sam.checkpoint)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-')
    directory = Path(mkdtemp(prefix=prefix, dir=OUTPUT))
    (directory / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
    csv_path = directory / 'measurements.csv'
    with csv_path.open('x', newline='', buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        measure(models, paths, [manifest['prompt']], writer.writerow)
    print(csv_path)


if __name__ == '__main__':
    main()

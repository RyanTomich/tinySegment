"""Prepare COCO validation splits and benchmark box-prompted SAM mask accuracy."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
from tempfile import TemporaryFile, mkdtemp
from zipfile import ZipFile

import numpy as np
from tqdm import tqdm

from models.coco import BASE_URL, data_root, download, eligible, prepare_file, read_image
from models.storage import sha256


DIRECTORY = Path(__file__).resolve().parent
CACHE = data_root()
ANNOTATIONS = Path('annotations/instances_val2017.json')
ANNOTATIONS_SHA256 = 'e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f'
MANIFESTS = {'legacy100': DIRECTORY / 'coco_val2017_100.json',
             'fixed1000': DIRECTORY / 'coco_val2017_1000.json'}
SPLITS = (*MANIFESTS, 'full-held-out')


def held_out_annotations(coco):
    calibration = DIRECTORY.parent / 'int8_stage3_stage4' / 'calibration.json'
    excluded = {int(Path(name).stem) for name in json.loads(calibration.read_text())}
    selected = {}
    for image_id in sorted(coco.imgs.keys() - excluded):
        ids = sorted(a['id'] for a in coco.imgToAnns[image_id] if eligible(a))
        if ids:
            selected[image_id] = ids
    return selected


def verify_annotations(path):
    if sha256(path) != ANNOTATIONS_SHA256:
        raise ValueError(f'Expected official COCO val2017 instance annotations at {path} (SHA-256 mismatch)')


@dataclass
class Dataset:
    root: Path
    coco: object
    split: str
    selection: dict[int, list[int]]
    manifest_sha256: str


def load_dataset(root=CACHE, split='fixed1000'):
    """Open a prepared dataset offline and validate its image and annotation selection."""
    try:
        from pycocotools.coco import COCO
    except ImportError as exc:
        raise RuntimeError("Install the eval extra with python -m pip install -e '.[eval]'") from exc
    root = Path(root).expanduser()
    annotations = root / ANNOTATIONS
    if not annotations.is_file():
        raise FileNotFoundError(f'Missing {annotations}. Run the COCO setup command first.')
    verify_annotations(annotations)
    coco = COCO(str(annotations))
    selection = held_out_annotations(coco)
    if split == 'full-held-out':
        digest = hashlib.sha256(json.dumps(selection, separators=(',', ':')).encode()).hexdigest()
    else:
        if split not in MANIFESTS:
            raise ValueError(f'Unknown COCO split {split!r}')
        manifest = MANIFESTS[split]
        pinned = {int(k): v for k, v in json.loads(manifest.read_text()).items()}
        for image_id, ids in pinned.items():
            if ids != selection.get(image_id):
                raise ValueError(f'{split}: ineligible image or annotation mismatch for image {image_id}')
        selection = pinned
        digest = sha256(manifest)
    return Dataset(root, coco, split, selection, digest)


def download_annotations(destination):
    with TemporaryFile() as archive:
        download(f'{BASE_URL}/annotations/annotations_trainval2017.zip', archive)
        with ZipFile(archive) as bundle, bundle.open(ANNOTATIONS.as_posix()) as source:
            shutil.copyfileobj(source, destination)


def setup_dataset(root=CACHE, split='fixed1000'):
    root = Path(root).expanduser()
    prepare_file(root / ANNOTATIONS, download_annotations, verify_annotations)
    dataset = load_dataset(root, split)

    def prepare_image(image_id):
        info = dataset.coco.imgs[image_id]
        name = info['file_name']
        try:
            prepare_file(root / 'val2017' / name,
                         lambda stream: download(f'{BASE_URL}/val2017/{name}', stream),
                         lambda path: read_image(path, info))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f'COCO setup failed for image {image_id} ({name}): {exc}') from exc

    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in tqdm(pool.map(prepare_image, dataset.selection), total=len(dataset.selection),
                      desc=f'Setup {split}', unit='image'):
            pass
    return dataset


def score_segmenter(segmenter, dataset, *, name='segmenter'):
    """Score a loaded segment(image, boxes) implementation on a prepared Dataset."""
    groups = {group: [] for group in ('all', 'small', 'medium', 'large')}
    instance_ious = {}
    for image_id, ids in tqdm(dataset.selection.items(), desc=name, unit='image'):
        info = dataset.coco.imgs[image_id]
        try:
            image = read_image(dataset.root / 'val2017' / info['file_name'], info)
            anns = [dataset.coco.anns[i] for i in ids]
            boxes = []
            for ann in anns:
                x, y, w, h = ann['bbox']
                boxes.append([x, y, x + w, y + h])
            prediction = segmenter.segment(image, boxes)
            masks = np.asarray(prediction['masks'])
            scores = np.asarray(prediction['scores'])
            if masks.shape != (len(ids), image.height, image.width) or masks.dtype != np.bool_:
                raise ValueError(f'Expected one boolean mask per box, got {masks.shape} {masks.dtype}')
            if scores.shape != (len(ids),) or not np.isfinite(scores).all():
                raise ValueError('Expected one finite score per box')
            for ann, mask in zip(anns, masks, strict=True):
                truth = dataset.coco.annToMask(ann).astype(bool)
                if truth.shape != mask.shape:
                    raise ValueError(f'Ground-truth mask dimensions differ for annotation {ann["id"]}')
                union = np.count_nonzero(mask | truth)
                iou = np.count_nonzero(mask & truth) / union if union else 1.0
                area = ann['area']
                group = 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'
                groups[group].append(iou)
                groups['all'].append(iou)
                instance_ious[ann['id']] = iou
        except Exception as exc:
            raise RuntimeError(f'{name}, COCO image {image_id} ({info["file_name"]}): {exc}') from exc
    if not instance_ious:
        raise ValueError('No eligible COCO instances')
    summary = {key: {'instances': len(values), 'miou_pct': 100 * np.mean(values) if values else None}
               for key, values in groups.items()}
    return {'groups': summary, 'instance_iou': instance_ious}


def validate_segmenter(segmenter, *, coco_root=None, split='full-held-out', name='segmenter'):
    """Validate an existing segment(image, boxes) object offline, without looking up its loader."""
    import torch

    dataset = load_dataset(coco_root or data_root(), split)
    with torch.inference_mode():
        result = score_segmenter(segmenter, dataset, name=name)
    return {'split': dataset.split, 'images': len(dataset.selection),
            'manifest_sha256': dataset.manifest_sha256, 'annotations_sha256': ANNOTATIONS_SHA256,
            'variants': {name: result}}


def compare_to_baseline(results):
    if 'baseline' in results:
        reference = results['baseline']['groups']
        for result in results.values():
            for group, row in result['groups'].items():
                if row['instances']:
                    row['delta_points'] = row['miou_pct'] - reference[group]['miou_pct']


def print_summary(report):
    print(f"COCO val2017 {report['split']} | {report['images']} images | mean mask IoU (%)")
    print(f"{'variant':24} {'size':8} {'instances':>9} {'mIoU (%)':>9} {'delta (pp)':>11}")
    for name, result in report['variants'].items():
        for group, row in result['groups'].items():
            score = '—' if row['miou_pct'] is None else f"{row['miou_pct']:.2f}"
            delta = f"{row['delta_points']:+.2f}" if 'delta_points' in row else '—'
            print(f"{name:24} {group:8} {row['instances']:9} {score:>9} {delta:>11}")


def run(args, names):
    import torch
    from tinysegment.pipeline import load_stage

    dataset = load_dataset(args.coco_root, args.split)
    torch.set_num_threads(args.threads)
    results = {}
    with torch.inference_mode():
        for name in names:
            if name == 'fine_tuned' and args.bundle:
                from models.efficientvit_sam_l0.finetuning import load_bundle
                stage = load_bundle(args.bundle)
            else:
                stage = load_stage('segmenter', name, device='cpu', weights_dir=args.weights_dir,
                                   checkpoint=getattr(args, 'checkpoints', {}).get(name))
            result = score_segmenter(stage, dataset, name=name)
            result.update(checkpoint_sha256=sha256(stage.checkpoint), metadata=stage.metadata)
            results[name] = result
            del stage
    compare_to_baseline(results)
    report = {'split': dataset.split, 'images': len(dataset.selection),
              'manifest_sha256': dataset.manifest_sha256, 'annotations_sha256': ANNOTATIONS_SHA256,
              'device': 'cpu', 'threads': args.threads, 'torch': torch.__version__,
              'pycocotools': version('pycocotools'), 'variants': results}
    root = Path('runs/sam')
    root.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + f'-coco-{args.split}-'
    path = Path(mkdtemp(prefix=prefix, dir=root)) / 'quality.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)
    print_summary(report)
    print(f'Report: {path.resolve()}')


def main():
    from tinysegment.pipeline import CHECKPOINT_REQUIRED, VARIANTS

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    setup = commands.add_parser('setup', help='Fetch and verify the selected dataset')
    evaluate = commands.add_parser('run', help='Score selected segmenters offline')
    for command in (setup, evaluate):
        command.add_argument('--split', choices=SPLITS, default='fixed1000')
        command.add_argument('--coco-root', type=Path, default=CACHE)
    variants = evaluate.add_mutually_exclusive_group()
    variants.add_argument('--variant', action='append', choices=VARIANTS['segmenter'],
                          help='Registered segmenter, repeat to compare (default: baseline)')
    variants.add_argument('--all-variants', action='store_true')
    evaluate.add_argument('--checkpoint', action='append', default=[], metavar='VARIANT=PATH',
                          help='Weights for one selected variant, e.g. pruned=runs/pruning/models/NAME/model.pt')
    evaluate.add_argument('--bundle', type=Path, help='Also evaluate a fine-tuned SAM bundle directory')
    evaluate.add_argument('--weights-dir', type=Path)
    evaluate.add_argument('--threads', type=int, default=1, help='CPU inference threads (default: 1)')
    args = parser.parse_args()
    try:
        if args.command == 'setup':
            dataset = setup_dataset(args.coco_root, args.split)
            print(f'Prepared {len(dataset.selection)} images for {args.split} at {dataset.root}')
        else:
            if args.threads < 1:
                parser.error('--threads must be positive')
            names = VARIANTS['segmenter'] if args.all_variants else dict.fromkeys(args.variant or ['baseline'])
            args.checkpoints = {}
            for item in args.checkpoint:
                name, separator, path = item.partition('=')
                if not separator or name not in VARIANTS['segmenter'] or not path:
                    parser.error(f'--checkpoint expects VARIANT=PATH with a registered variant, got {item!r}')
                args.checkpoints[name] = Path(path)
            unused = set(args.checkpoints) - set(names)
            if unused:
                parser.error(f'--checkpoint names unselected variants: {sorted(unused)}')
            missing = [n for n in names if ('segmenter', n) in CHECKPOINT_REQUIRED and n not in args.checkpoints]
            if missing and not args.all_variants:
                parser.error(f'{", ".join(missing)} needs --checkpoint {missing[0]}=PATH')
            for name in missing:
                print(f'Skipping {name}: pass --checkpoint {name}=PATH to include it')
            names = [n for n in names if n not in missing]
            if args.bundle:
                if not args.variant and not args.all_variants:
                    names = []
                names.append('fine_tuned')
            run(args, names)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()

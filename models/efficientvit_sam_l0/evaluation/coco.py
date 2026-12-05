"""Benchmark box-prompted EfficientViT-SAM L0 segmenters against COCO masks."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from tqdm import tqdm

from models.storage import sha256
from .coco_data import (ANNOTATIONS_SHA256, CACHE, SPLITS, load_dataset, read_image,
                        setup_dataset)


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
    from models.coco import data_root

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

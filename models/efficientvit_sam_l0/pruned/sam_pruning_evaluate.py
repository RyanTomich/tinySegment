"""Score pruned EfficientViT-SAM L0 checkpoints on the shared box-prompted COCO benchmark.

This is a thin layer over ``models.efficientvit_sam_l0.evaluation``: the splits, the dataset checks
and the scorer (``sam_coco_evaluate.load_dataset`` and ``sam_coco_evaluate.score_segmenter``) are the benchmark's own, so
the numbers are directly comparable with ``python -m models.efficientvit_sam_l0.evaluation.sam_coco_evaluate run``.
What this module adds is what that CLI cannot do for an unregistered checkpoint:

* load any number of ``model.pt`` files written by ``surgery.save_pruned`` (``--model``, repeatable);
* reuse a saved baseline score instead of rescoring the baseline every time (``--reference``). Any
  ``quality.json`` with a ``baseline`` entry works, including one written by ``evaluation.sam_coco_evaluate run``.
  Its split, manifest and annotation hashes must match the dataset;
* a paired comparison against the baseline per size group: the mean IoU difference in points and its
  95% normal-approximation confidence interval over the shared annotations.

Usage (from the repository root, after ``python -m models.efficientvit_sam_l0.evaluation.sam_coco_evaluate setup``)::

    python -m models.efficientvit_sam_l0.pruned.sam_pruning_evaluate --baseline --out runs/pruning/eval/baseline--fixed1000
    python -m models.efficientvit_sam_l0.pruned.sam_pruning_evaluate --model runs/pruning/models/NAME/model.pt \\
        --reference runs/pruning/eval/baseline--fixed1000/quality.json

The report is ``quality.json`` in the benchmark's format (``split``, ``images``, hashes, runtime
settings and ``variants`` with ``groups`` and ``instance_iou``), plus ``reference`` and a
``comparison`` entry per scored model.
"""
import argparse
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
from tempfile import mkdtemp

from models.efficientvit_sam_l0.evaluation.sam_coco_evaluate import (
    ANNOTATIONS_SHA256, CACHE, SPLITS, compare_to_baseline, load_dataset, print_summary, score_segmenter,
)
from models.storage import sha256

ROOT = Path(__file__).resolve().parents[3]
EVAL_ROOT = Path('runs') / 'pruning' / 'eval'
BASELINE = 'baseline'
GROUPS = ('all', 'small', 'medium', 'large')


def eval_dir(name, split):
    """Where ``run_design`` and ``sweep`` keep the report of one model on one split."""
    return EVAL_ROOT / f'{name}--{split}'


def size_group(area):
    return 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'


def paired_comparison(dataset, candidate, reference):
    """Per size group: mean IoU difference (points) and its 95% CI over the annotations both scored."""
    shared = sorted(set(candidate) & set(reference))
    if len(shared) != len(candidate) or len(shared) != len(reference):
        raise ValueError('The candidate and the reference scored different annotations')
    differences = {group: [] for group in GROUPS}
    for ann_id in shared:
        value = 100 * (candidate[ann_id] - reference[ann_id])
        differences['all'].append(value)
        differences[size_group(dataset.coco.anns[ann_id]['area'])].append(value)
    result = {}
    for group, values in differences.items():
        n = len(values)
        if not n:
            result[group] = {'instances': 0, 'delta_points': None, 'ci95': None}
            continue
        mean = sum(values) / n
        spread = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
        half = 1.96 * spread / math.sqrt(n)
        result[group] = {'instances': n, 'delta_points': mean, 'ci95': [mean - half, mean + half]}
    return result


def read_reference(path, dataset):
    """The ``baseline`` result of a saved report, checked against ``dataset``."""
    path = Path(path)
    report = json.loads(path.read_text())
    expected = {'split': dataset.split, 'manifest_sha256': dataset.manifest_sha256,
                'annotations_sha256': ANNOTATIONS_SHA256}
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f'Reference {path} has {key}={report.get(key)!r}, the dataset has {value!r}')
    if BASELINE not in report.get('variants', {}):
        raise ValueError(f'Reference {path} has no {BASELINE!r} result')
    result = report['variants'][BASELINE]
    selected = {ann_id for ids in dataset.selection.values() for ann_id in ids}
    instance_iou = {int(key): value for key, value in result['instance_iou'].items()}
    if set(instance_iou) != selected:
        raise ValueError(f'Reference {path} scored other annotations than split {dataset.split}')
    return {'groups': result['groups'], 'instance_iou': instance_iou, 'checkpoint_sha256': result.get('checkpoint_sha256'),
            'threads': report.get('threads'), 'torch': report.get('torch')}


def model_name(path):
    """``runs/pruning/models/NAME/model.pt`` -> ``NAME``."""
    path = Path(path)
    return path.parent.name if path.name == 'model.pt' else path.stem


def output_path(out, split):
    if out is None:
        root = ROOT / EVAL_ROOT
        root.mkdir(parents=True, exist_ok=True)
        prefix = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + f'-coco-{split}-'
        return Path(mkdtemp(prefix=prefix, dir=root)) / 'quality.json'
    path = Path(out) / 'quality.json'
    if path.exists():
        raise FileExistsError(f'{path} exists; reports are never overwritten')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def evaluate(models=(), *, baseline=False, reference=None, split='fixed1000', coco_root=CACHE, threads=1,
             weights_dir=None, out=None):
    """Score ``models`` (pruned ``model.pt`` paths) and optionally the baseline; return the report path."""
    import torch
    from models.efficientvit_sam_l0.pruned.loader import load_segmenter as load_pruned
    from tinysegment.pipeline import load_stage

    if baseline and reference is not None:
        raise ValueError('Use either --baseline (score it now) or --reference (reuse a saved score)')
    if not models and not baseline:
        raise ValueError('Nothing to score: pass --model PATH and/or --baseline')
    names = [model_name(path) for path in models]
    if len(set(names)) != len(names) or BASELINE in names:
        raise ValueError(f'Model names must be unique and not {BASELINE!r}: {names}')
    if threads < 1:
        raise ValueError('threads must be positive')
    dataset = load_dataset(coco_root, split)
    reference_result = read_reference(reference, dataset) if reference is not None else None
    path = output_path(out, split)
    torch.set_num_threads(threads)

    results = {}
    with torch.inference_mode():
        if baseline:
            stage = load_stage('segmenter', BASELINE, device='cpu', weights_dir=weights_dir)
            results[BASELINE] = score_segmenter(stage, dataset, name=BASELINE)
            results[BASELINE].update(checkpoint_sha256=sha256(stage.checkpoint), metadata=stage.metadata)
            del stage
        for name, model in zip(names, models, strict=True):
            stage = load_pruned(checkpoint=model, device='cpu')
            result = score_segmenter(stage, dataset, name=name)
            result.update(checkpoint_sha256=sha256(stage.checkpoint), metadata=stage.metadata)
            results[name] = result
            del stage

    base = results.get(BASELINE) or reference_result
    if reference_result is not None:
        # The benchmark's delta_points and summary need the baseline beside the candidates. Keep the
        # reference's groups only; its per-annotation IoUs stay in the reference report.
        results = {BASELINE: {'groups': reference_result['groups'], 'reference': str(Path(reference).resolve())},
                   **results}
    compare_to_baseline(results)
    if base is not None:
        for name in names:
            results[name]['comparison'] = paired_comparison(dataset, results[name]['instance_iou'],
                                                            base['instance_iou'])
    try:
        pycocotools = version('pycocotools')
    except PackageNotFoundError:
        pycocotools = None
    report = {'split': dataset.split, 'images': len(dataset.selection),
              'manifest_sha256': dataset.manifest_sha256, 'annotations_sha256': ANNOTATIONS_SHA256,
              'device': 'cpu', 'threads': threads, 'torch': torch.__version__, 'pycocotools': pycocotools,
              'reference': None if reference is None else {
                  'path': str(Path(reference).resolve()), 'sha256': sha256(reference),
                  'threads': reference_result['threads'], 'torch': reference_result['torch']},
              'variants': results}
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)
    print_summary(report)
    for name in names:
        row = results[name].get('comparison', {}).get('all')
        if row and row['ci95']:
            low, high = row['ci95']
            print(f'{name}: paired delta {row["delta_points"]:+.3f} pp, 95% CI [{low:+.3f}, {high:+.3f}]')
    print(f'Report: {path.resolve()}')
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', action='append', default=[], type=Path,
                        help='Pruned model.pt written by save_pruned; repeat to compare several')
    parser.add_argument('--baseline', action='store_true', help='Also score the unpruned baseline now')
    parser.add_argument('--reference', type=Path, help='Saved quality.json whose baseline result to compare against')
    parser.add_argument('--split', choices=SPLITS, default='fixed1000')
    parser.add_argument('--coco-root', type=Path, default=CACHE,
                        help='COCO root prepared by evaluation.sam_coco_evaluate setup (default: %(default)s)')
    parser.add_argument('--weights-dir', type=Path, help='Alternate store for the baseline checkpoint')
    parser.add_argument('--threads', type=int, default=1, help='CPU inference threads (default: 1)')
    parser.add_argument('--out', type=Path, help='Report directory (default: a new runs/pruning/eval/<run>/)')
    args = parser.parse_args(argv)
    try:
        evaluate(args.model, baseline=args.baseline, reference=args.reference, split=args.split,
                 coco_root=args.coco_root, threads=args.threads, weights_dir=args.weights_dir, out=args.out)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()

"""Compute (or reuse) importance scores into the build's score cache, without building a model.

Usage (from the repository root)::

    python -m models.efficientvit_sam_l0.pruned.scores --need units:ablation --need units:block_influence \
        [--need hidden:act_centered] [--need heads:taylor] [--taylor-loss task|relative] \
        [--scores 256] [--ablation 64] [--coco-root DIR] [--threads 6]

The cache keys, image counts and calibration images are exactly those the build CLI uses, so a later
build with the same settings reuses these files. Prints one line per score file and, for unit
scores, the per-unit values sorted from least to most important.
"""
import argparse
from pathlib import Path

from models.efficientvit_sam_l0.pruned import build as build_module


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--need', action='append', required=True, help='kind:criterion, e.g. units:ablation')
    parser.add_argument('--coco-root', default=None, help='default: $COCO_ROOT, else ~/.cache/tinysegment/coco')
    parser.add_argument('--scores-dir', default=str(build_module.DEFAULT_SCORES_DIR))
    parser.add_argument('--scores', type=int, default=256)
    parser.add_argument('--ablation', type=int, default=64)
    parser.add_argument('--max-boxes', type=int, default=4)
    parser.add_argument('--taylor-loss', default='task', choices=['task', 'relative'])
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()
    needs = [tuple(item.split(':', 1)) for item in args.need]

    from models.efficientvit_sam_l0.pruned.build import configure_threads
    print('Compute:', configure_threads(args.threads), flush=True)
    from models.efficientvit_sam_l0.pruned.calibration import CalibrationSet
    from models.storage import MANIFEST
    from tinysegment import load_segmenter

    baseline = load_segmenter().model.eval()
    counts = {'scores': args.scores, 'ablation': args.ablation}
    calib = CalibrationSet(args.coco_root, 'calib', limit=max(counts.values()), max_boxes=args.max_boxes)
    results = build_module.ensure_scores(baseline, calib, needs, args.scores_dir, MANIFEST['segmenter']['sha256'],
                                         counts=counts, max_boxes=args.max_boxes, taylor_loss=args.taylor_loss)
    for (kind, criterion), entry in results.items():
        print(f'{kind}:{criterion} -> {entry["file"]} (cached={entry["cached"]})')
        if kind == 'units':
            # Ablation scores are the nmse metric; block influence scores are 1 - cosine.
            values = {path: float(score) for path, score in entry['scores'].items()}
            for path, value in sorted(values.items(), key=lambda item: item[1]):
                print(f'  {value:12.6f}  {path}')


if __name__ == '__main__':
    main()

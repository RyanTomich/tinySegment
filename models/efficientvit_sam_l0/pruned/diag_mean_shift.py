"""Diagnostic: why do pruned-only channel cuts collapse, and does a mean correction fix it?

For one uniform hidden-channel ratio, builds the cut in memory (nothing is saved) with each of two
criteria, then measures the encoder embedding against the unpruned baseline on held-out TRAIN images
(normalized MSE and cosine), plain and after ``reconstruct.mean_shift`` (the same routine as the
build's ``recovery.mean_shift`` / ``run_design`` 'mean' row). Scores use the build's calibration
images (the first ``--score-images`` calib images), so the act_centered cut equals the built
``mlp-r{ratio}`` model's cut when ``--score-images 256``.

Usage (from the repository root)::

    python -m models.efficientvit_sam_l0.pruned.diag_mean_shift --keep 0.85 --out runs/pruning/logs/diag_mean_shift_r15.json
"""
import argparse
import copy
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--keep', type=float, default=0.85)
    parser.add_argument('--score-images', type=int, default=256)
    parser.add_argument('--mean-images', type=int, default=128)
    parser.add_argument('--heldout', type=int, default=32)
    parser.add_argument('--criteria', default='act_centered,act_norm')
    parser.add_argument('--coco-root', default=None, help='default: $COCO_ROOT, else ~/.cache/tinysegment/coco')
    parser.add_argument('--out', required=True)
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()

    from models.efficientvit_sam_l0.pruned.build import configure_threads
    compute = configure_threads(args.threads)
    import torch
    from models.efficientvit_sam_l0.pruned import allocate, importance, reconstruct, surgery
    from models.efficientvit_sam_l0.pruned.calibration import CalibrationSet
    from tinysegment import load_segmenter

    criteria = [c.strip() for c in args.criteria.split(',') if c.strip()]
    baseline = load_segmenter().model.eval()
    calib = CalibrationSet(args.coco_root, 'calib', limit=max(args.score_images, args.mean_images))
    scores = importance.score_pass(baseline, calib.head(args.score_images, masks=False), hidden=tuple(criteria))['hidden']
    held = list(CalibrationSet(args.coco_root, 'heldout', limit=args.heldout).head(args.heldout, masks=False))
    with torch.no_grad():
        references = [baseline.image_encoder(r['x']) for r in held]
    groups = surgery.enumerate_groups(baseline)['hidden']
    widths = allocate.uniform_widths(groups, args.keep)

    def measure(model):
        with torch.no_grad():
            outputs = [model.image_encoder(r['x']) for r in held]
        nmse = float(torch.stack([importance.embedding_nmse(o, t) for o, t in zip(outputs, references)]).mean())
        cosine = float(torch.stack([torch.nn.functional.cosine_similarity(o.flatten(), t.flatten(), dim=0)
                                    for o, t in zip(outputs, references)]).mean())
        return {'embedding_nmse': nmse, 'embedding_cosine': cosine}

    results = {}
    for criterion in criteria:
        model = copy.deepcopy(baseline)
        for path, width in widths.items():
            surgery.prune_hidden(model, path, allocate.top_indices(scores[criterion][path], width), original=True)
        results[criterion] = {'plain': measure(model)}
        reconstruct.mean_shift(model, baseline, calib.head(args.mean_images, masks=False), args.mean_images)
        results[criterion]['mean_shift'] = measure(model)
        print(criterion, json.dumps(results[criterion]), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'format': 'tinysegment-diag-mean-shift/v1', 'keep': args.keep, 'ratio': round(1 - args.keep, 4),
                               'score_images': args.score_images, 'score_role': 'calib', 'mean_images': args.mean_images,
                               'heldout_images': len(held), 'heldout_role': 'heldout (train2017 subset)',
                               'mean_shift_routine': 'models.efficientvit_sam_l0.pruned.reconstruct.mean_shift',
                               'compute': compute, 'results': results}, indent=1) + '\n')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()

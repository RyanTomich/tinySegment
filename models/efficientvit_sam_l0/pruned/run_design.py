"""Build and score every recovery row of one pruned design from a single structure recipe.

A *design* is one pruning cut: the removed units, the hidden widths with their kept channels, and the
kept heads. Its *rows* differ only in the closed-form recovery applied after the cut:

* ``pruned``   - no refit, no BatchNorm recalibration (the headline "pruned only" row)
* ``bn``       - BatchNorm recalibration only
* ``refit_bn`` - least-squares refit, then BatchNorm recalibration
* ``mean``     - mean-shift correction only: each dropped channel's calibration mean contribution is
                 folded into the next BatchNorm's running mean (no weight or variance change; not
                 applicable to designs that only remove units)

The study requires the same cut in every row, so the recipe must name its criteria explicitly
(``hidden.criterion``, ``heads.criterion``, ``remove.score``/``remove.metric``); an omitted hidden
criterion would otherwise resolve differently with and without recovery. After building, every row's
``spec.json`` must be identical, or the run stops before scoring.

Scoring uses the shared box-prompted COCO val2017 benchmark (``models.efficientvit_sam_l0.evaluation``)
through ``sam_pruning_evaluate.py``. Prepare both data sets once (they share one root)::

    python -m models.efficientvit_sam_l0.evaluation.sam_coco_evaluate setup --split fixed1000
    python -m models.efficientvit_sam_l0.pruned.calibration setup

Usage (from the repository root)::

    python -m models.efficientvit_sam_l0.pruned.run_design --design NAME --config RECIPE.json \
        [--rows pruned,bn,refit_bn] [--splits fixed1000] [--coco-root DIR] [--threads 6]

Builds go to ``runs/pruning/models/<design>--<row>/`` and scores to
``runs/pruning/eval/<design>--<row>--<split>/quality.json``. The baseline is scored once per split into
``runs/pruning/eval/baseline--<split>/`` and every row is compared against it. The summary goes to
``runs/pruning/designs/<design>.json``. Existing builds and scores are reused, never overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from models.efficientvit_sam_l0.evaluation.sam_coco_evaluate import SPLITS
from models.efficientvit_sam_l0.pruned.sam_pruning_evaluate import BASELINE, eval_dir

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / 'runs' / 'pruning'
ROWS = {
    'pruned': {'refit': False, 'bn': False, 'mean_shift': False, 'linear_replace': False},
    'bn': {'refit': False, 'bn': True, 'mean_shift': False, 'linear_replace': False},
    'refit_bn': {'refit': True, 'bn': True, 'mean_shift': False, 'linear_replace': False},
    'mean': {'refit': False, 'bn': False, 'mean_shift': True, 'linear_replace': False},
}
# Builds made before the mean_shift option existed have no such key; it was off.
MISSING_MEANS_OFF = {'mean_shift': False}


def check_recipe(recipe):
    if 'recovery' in recipe:
        raise ValueError('The structure recipe must not set "recovery"; rows supply it')
    hidden, heads, remove = recipe.get('hidden'), recipe.get('heads'), recipe.get('remove')
    if hidden is not None and not hidden.get('criterion'):
        raise ValueError('hidden.criterion must be explicit so every row makes the same cut')
    if heads is not None and not heads.get('criterion'):
        raise ValueError('heads.criterion must be explicit so every row makes the same cut')
    if remove is not None and 'count' in remove and not (remove.get('score') and remove.get('metric', 'nmse')):
        raise ValueError('remove.score must be explicit so every row makes the same cut')
    if not (hidden or heads or remove):
        raise ValueError('The recipe prunes nothing')


def run(command):
    print('$', ' '.join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], cwd=ROOT, check=True)


def spec_digest(model_dir):
    spec = json.loads((model_dir / 'spec.json').read_text())
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(), spec


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--design', required=True)
    parser.add_argument('--config', required=True, help='JSON file or inline JSON with the structure recipe')
    parser.add_argument('--rows', default='pruned,bn,refit_bn')
    parser.add_argument('--splits', default='fixed1000', help=f'comma-separated COCO splits from {SPLITS}')
    parser.add_argument('--coco-root', default=None,
                        help='root holding both the val2017 benchmark and the calibration subset '
                             '(default: $COCO_ROOT, else ~/.cache/tinysegment/coco)')
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--ratio', type=float, default=None,
                        help='nominal pruning ratio of this sweep point, recorded in the summary')
    args = parser.parse_args()

    text = args.config if args.config.lstrip().startswith('{') else Path(args.config).read_text()
    recipe = json.loads(text)
    check_recipe(recipe)
    rows = [row.strip() for row in args.rows.split(',') if row.strip()]
    unknown = [row for row in rows if row not in ROWS]
    if unknown:
        parser.error(f'Unknown rows: {unknown}; choose from {sorted(ROWS)}')
    splits = [s.strip() for s in args.splits.split(',') if s.strip()]
    unknown = [split for split in splits if split not in SPLITS]
    if unknown:
        parser.error(f'Unknown splits: {unknown}; choose from {list(SPLITS)}')
    python = sys.executable
    if args.coco_root is None:
        from models.efficientvit_sam_l0.pruned.calibration import default_coco_root
        args.coco_root = str(default_coco_root())

    summary = {'design': args.design, 'ratio': args.ratio, 'recipe': recipe, 'rows': {}}
    digests = {}
    for row in rows:
        name = f'{args.design}--{row}'
        model_dir = RUNS / 'models' / name
        config = dict(recipe, recovery=ROWS[row])
        if not (model_dir / 'model.pt').exists():
            run([python, '-m', 'models.efficientvit_sam_l0.pruned.build', '--name', name,
                 '--config', json.dumps(config), '--coco-root', args.coco_root, '--threads', args.threads])
        digests[row], spec = spec_digest(model_dir)
        build = json.loads((model_dir / 'build.json').read_text())
        resolved = build['meta']['resolved_config']['recovery']
        for key, value in ROWS[row].items():
            if resolved.get(key, MISSING_MEANS_OFF.get(key)) != value:
                raise RuntimeError(f'{name}: build used recovery.{key}={resolved.get(key)}, expected {value}')
        summary['rows'][row] = {'model': str(model_dir / 'model.pt'), 'spec_sha256': digests[row], 'evals': {}}
    if len(set(digests.values())) != 1:
        raise RuntimeError(f'Rows of design {args.design} do not share one cut: {digests}')
    summary['spec_sha256'] = next(iter(digests.values()))

    evaluate = [python, '-m', 'models.efficientvit_sam_l0.pruned.sam_pruning_evaluate', '--coco-root', args.coco_root,
                '--threads', args.threads]
    for split in splits:
        reference = ROOT / eval_dir(BASELINE, split)
        if not (reference / 'quality.json').exists():
            run([*evaluate, '--baseline', '--split', split, '--out', reference])
        for row in rows:
            name = f'{args.design}--{row}'
            out = ROOT / eval_dir(name, split)
            if not (out / 'quality.json').exists():
                run([*evaluate, '--model', RUNS / 'models' / name / 'model.pt', '--split', split,
                     '--reference', reference / 'quality.json', '--out', out])
            summary['rows'][row]['evals'][split] = str(out / 'quality.json')

    target = RUNS / 'designs' / f'{args.design}.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=1) + '\n')
    print(f'Design summary: {target}')


if __name__ == '__main__':
    main()

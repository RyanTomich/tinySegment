"""Ratio sweep for one pruning technique, with the user's stopping rule.

Ratios run in increasing order (0.15, 0.30, 0.45, 0.60, 0.75). Each ratio is one design built and
scored by ``run_design`` on one shared cut, with the shared box-prompted COCO val2017 benchmark
(``evaluation/``, split ``--split``, default ``fixed1000``: 1,000 images, 7,585 instances). After each
ratio, the mean instance IoU (all sizes) of every row is compared with the limit: ``--limit`` if
given, else the baseline's measured mIoU on the same split minus ``--max-drop`` (default 2 points).
The sweep stops at the first ratio where EVERY row is below the limit; that ratio stays in the
results. A ratio where only some rows are below it continues (user decision, 2026-11-30).

Techniques and their natural ratio:

* ``mlp``: fraction of each hidden group's channels removed (uniform, round_to 16, act_centered cut);
  rows pruned and refit_bn.
* ``heads``: heads removed per stage-4 LiteMLA out of 16 (2, 5, 7, 10, 12), cut by ``--head-criterion``;
  rows pruned and refit_bn.
* ``layer``: removable residual units out of 19 (3, 6, 9, 11, 14), the prefixes of the greedy
  latency-aware order in ``--greedy`` (``greedy_units.py``); rows pruned and bn (the refit has no
  pruned group to fit when units are only removed).

Usage::

    python -m models.efficientvit_sam_l0.pruned.sweep --technique mlp
    python -m models.efficientvit_sam_l0.pruned.sweep --technique layer --greedy runs/pruning/greedy/units.json
    python -m models.efficientvit_sam_l0.pruned.sweep --technique heads --split legacy100
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from models.efficientvit_sam_l0.evaluation.sam_coco_evaluate import SPLITS
from models.efficientvit_sam_l0.pruned.sam_pruning_evaluate import BASELINE, eval_dir

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / 'runs' / 'pruning'
RATIOS = [0.15, 0.30, 0.45, 0.60, 0.75]
HEADS_REMOVED = {0.15: 2, 0.30: 5, 0.45: 7, 0.60: 10, 0.75: 12}
UNITS_REMOVED = {0.15: 3, 0.30: 6, 0.45: 9, 0.60: 11, 0.75: 14}
ROWS = {'mlp': 'pruned,refit_bn', 'heads': 'pruned,refit_bn', 'layer': 'pruned,bn'}


def recipe(technique, ratio, args):
    if technique == 'mlp':
        return {'hidden': {'mode': 'uniform', 'keep': round(1 - ratio, 4), 'scope': 'all',
                           'criterion': 'act_centered', 'round_to': 16}}
    if technique == 'heads':
        return {'heads': {'keep': (16 - HEADS_REMOVED[ratio]) / 16, 'scope': 'all', 'criterion': args.head_criterion},
                'taylor_loss': args.taylor_loss}
    order = json.loads(Path(args.greedy).read_text())['order']
    count = UNITS_REMOVED[ratio]
    if count > len(order):
        raise ValueError(f'The greedy order has {len(order)} units; ratio {ratio} needs {count}')
    return {'remove': {'units': order[:count]}}


def report(name, split):
    return json.loads((ROOT / eval_dir(name, split) / 'quality.json').read_text())


def baseline_miou(split):
    return report(BASELINE, split)['variants'][BASELINE]['groups']['all']['miou_pct']


def row_miou(design, row, split):
    """All-instance mIoU (%) of one row and the 95% CI of its paired difference from the baseline."""
    name = f'{design}--{row}'
    result = report(name, split)['variants'][name]
    return result['groups']['all']['miou_pct'], result['comparison']['all']['ci95']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--technique', required=True, choices=sorted(ROWS))
    parser.add_argument('--split', choices=SPLITS, default='fixed1000', help='COCO benchmark split')
    parser.add_argument('--limit', type=float, default=None,
                        help='mIoU (%%) stopping limit (default: measured baseline minus --max-drop)')
    parser.add_argument('--max-drop', type=float, default=2.0, help='points below the baseline (default 2)')
    parser.add_argument('--coco-root', default=None, help='passed to run_design')
    parser.add_argument('--threads', type=int, default=6, help='passed to run_design')
    parser.add_argument('--greedy', default=str(RUNS / 'greedy' / 'units.json'))
    parser.add_argument('--head-criterion', default='ablation', choices=['ablation', 'taylor'])
    parser.add_argument('--taylor-loss', default='task', choices=['task', 'relative'])
    parser.add_argument('--wait-for', default=None, help='wait until this file exists before starting')
    parser.add_argument('--ratios', default=','.join(f'{r:.2f}' for r in RATIOS))
    parser.add_argument('--log-name', default=None,
                        help='sweep log file stem under runs/pruning/sweeps (default: the technique), e.g. a second '
                             'threshold band such as layer-limit74')
    args = parser.parse_args()
    if args.wait_for:
        while not Path(args.wait_for).exists():
            time.sleep(20)
    ratios = [float(r) for r in args.ratios.split(',')]
    log = {'technique': args.technique, 'split': args.split, 'limit': args.limit, 'baseline': None, 'points': [],
           'stopped_at': None, 'rule': 'stop at the first ratio where every row is below the limit (kept in results)'}
    target = RUNS / 'sweeps' / f'{args.log_name or args.technique}.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    for ratio in ratios:
        design = f'{args.technique}-r{round(ratio * 100):02d}'
        config = recipe(args.technique, ratio, args)
        command = [sys.executable, '-m', 'models.efficientvit_sam_l0.pruned.run_design', '--design', design,
                   '--ratio', str(ratio), '--config', json.dumps(config), '--rows', ROWS[args.technique],
                   '--splits', args.split, '--threads', str(args.threads)]
        if args.coco_root:
            command += ['--coco-root', args.coco_root]
        print(f'== {design}: {json.dumps(config)}', flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        if log['baseline'] is None:
            log['baseline'] = baseline_miou(args.split)
            if log['limit'] is None:
                log['limit'] = log['baseline'] - args.max_drop
            print(f'   baseline {log["baseline"]:.2f}, limit {log["limit"]:.2f}', flush=True)
        base, limit = log['baseline'], log['limit']
        rows = {}
        for row in ROWS[args.technique].split(','):
            miou, ci = row_miou(design, row, args.split)
            low, high = base + ci[0], base + ci[1]
            rows[row] = {'miou': miou, 'delta': miou - base, 'delta_ci95': ci,
                         'below_limit': miou < limit, 'ci_straddles_limit': low < limit < high}
            print(f'   {row}: {miou:.2f} ({miou - base:+.2f}), below limit {rows[row]["below_limit"]}', flush=True)
        log['points'].append({'ratio': ratio, 'design': design, 'recipe': config, 'rows': rows})
        target.write_text(json.dumps(log, indent=1) + '\n')
        if all(r['below_limit'] for r in rows.values()):
            log['stopped_at'] = ratio
            target.write_text(json.dumps(log, indent=1) + '\n')
            print(f'Stopping: every row is below {limit:.2f} at ratio {ratio}', flush=True)
            break
    print(f'Sweep log: {target}')


if __name__ == '__main__':
    main()

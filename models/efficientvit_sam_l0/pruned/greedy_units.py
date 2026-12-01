"""Greedy, latency-aware order for removing residual units (layer pruning).

At each step every remaining candidate unit is removed alone from the current (already pruned)
model, and the encoder output is compared with the ORIGINAL baseline's on the first ``--images``
calibration images (normalized embedding MSE). The unit with the smallest increase in that error per
unit of cost it saves is removed, and the search repeats.

Unit costs are, by default, each unit's analytic encoder GMACs (``allocate.mac_costs`` on the
baseline, the same count the build records). With ``--parts PATH``, they are instead the measured
per-unit milliseconds of a parts profile: JSON holding ``{"valid": true, "parts": {unit path:
median_ms | {"median_ms": ...}}}``. This repository ships no profiler that writes one.

No weights change and no recovery runs here, so the order serves the "pruned only" rows; the same
cut is then used for every recovery row of a design.

Usage (from the repository root)::

    python -m models.efficientvit_sam_l0.pruned.greedy_units --steps 14 --images 64 \
        --out runs/pruning/greedy/units.json
"""
import argparse
import copy
import json
from pathlib import Path
import time

DEFAULT_EXCLUDE_ABOVE = 0.2  # Single-unit ablation NMSE above which a unit is not a candidate.


def parts_costs(path):
    payload = json.loads(Path(path).read_text())

    def find(node):
        if isinstance(node, dict):
            if 'parts' in node:
                return node
            for value in node.values():
                found = find(value)
                if found:
                    return found
        return None

    profile = find(payload)
    if profile is None or not payload.get('valid', profile.get('valid', False)):
        raise ValueError(f'{path} is not a valid parts profile')
    return {name: float(value['median_ms'] if isinstance(value, dict) else value)
            for name, value in profile['parts'].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--parts', default=None,
                        help='measured parts profile (ms per unit); default: analytic GMACs per unit')
    parser.add_argument('--steps', type=int, default=14, help='units to order (the layer sweep uses up to 14)')
    parser.add_argument('--images', type=int, default=64)
    parser.add_argument('--exclude-above', type=float, default=DEFAULT_EXCLUDE_ABOVE,
                        help='skip units whose single-unit ablation NMSE on the baseline exceeds this')
    parser.add_argument('--coco-root', default=None, help='default: $COCO_ROOT, else ~/.cache/tinysegment/coco')
    parser.add_argument('--out', required=True)
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        parser.error(f'{out} exists; choose another --out')

    from models.efficientvit_sam_l0.pruned.build import configure_threads
    compute = configure_threads(args.threads)
    import torch
    from efficientvit.models.nn.ops import IdentityLayer
    from models.efficientvit_sam_l0.pruned import importance, surgery
    from models.efficientvit_sam_l0.pruned.calibration import CalibrationSet
    from tinysegment import load_segmenter

    baseline = load_segmenter().model.eval()
    if args.parts:
        costs, cost_unit = parts_costs(args.parts), 'ms'
    else:
        from models.efficientvit_sam_l0.pruned.allocate import mac_costs
        costs, cost_unit = {u: macs / 1e9 for u, macs in mac_costs(baseline)['units'].items()}, 'GMAC'
    data = CalibrationSet(args.coco_root, 'calib', limit=args.images).head(args.images, masks=False)
    records = list(data)
    with torch.no_grad():
        references = [baseline.image_encoder(r['x']) for r in records]

    units = surgery.enumerate_groups(baseline)['units']
    single = importance.unit_ablation(baseline, records, units)['nmse']
    candidates = [u for u in units if float(single[u]) <= args.exclude_above]
    excluded = {u: float(single[u]) for u in units if u not in candidates}
    missing = [u for u in candidates if u not in costs]
    if missing:
        raise ValueError(f'No cost for {missing}')
    print(f'{len(candidates)} candidates; excluded (single NMSE > {args.exclude_above}): {excluded}', flush=True)

    current = copy.deepcopy(baseline)
    removed, steps, current_nmse = [], [], 0.0
    started = time.perf_counter()
    for step in range(1, min(args.steps, len(candidates)) + 1):
        remaining = [u for u in candidates if u not in removed]
        totals = {u: 0.0 for u in remaining}
        encoder = current.image_encoder
        with torch.no_grad():
            for record, reference in zip(records, references):
                feats = encoder.backbone(record['x'])
                for unit in remaining:
                    with importance.swapped(current, unit, IdentityLayer()):
                        output = importance.encode_from(encoder, feats, importance.unit_stage(current, unit))
                    totals[unit] += float(importance.embedding_nmse(output, reference).sum())
        nmse = {u: totals[u] / len(records) for u in remaining}
        ratio = {u: (nmse[u] - current_nmse) / costs[u] for u in remaining}
        best = min(remaining, key=lambda u: (ratio[u], u))
        surgery.remove_unit(current, best)
        removed.append(best)
        current_nmse = nmse[best]
        saved = sum(costs[u] for u in removed)
        steps.append({'step': step, 'removed': best, 'nmse_after': current_nmse, 'unit_cost': costs[best],
                      'saved_cost_cumulative': saved, 'candidates': {u: {'nmse': nmse[u], 'per_cost': ratio[u]}
                                                                     for u in remaining}})
        print(f'step {step}: remove {best} (+{costs[best]:.3f} {cost_unit}, total {saved:.3f} {cost_unit} saved) '
              f'-> NMSE {current_nmse:.4f}  [{time.perf_counter() - started:.0f} s]', flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'format': 'tinysegment-greedy-units/v1', 'parts': str(Path(args.parts).resolve()) if args.parts else None,
                               'cost_unit': cost_unit,
                               'images': len(records), 'calibration': data.describe(), 'exclude_above': args.exclude_above,
                               'single_unit_nmse': {u: float(v) for u, v in single.items()}, 'excluded': excluded,
                               'order': removed, 'steps': steps, 'compute': compute}, indent=1) + '\n')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()

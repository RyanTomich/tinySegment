"""Build a pruned EfficientViT-SAM L0 from a JSON recipe (scores, allocation, surgery, recovery).

Usage (from the repository root)::

    python -m models.efficientvit_sam_l0.pruned.build --name NAME --config CONFIG.json \\
        [--coco-root DIR] [--out-root runs/pruning/models]

Steps: load the baseline -> importance scores on the calibration images (cached under
``--scores-dir``, keyed by a digest of the baseline hash, the criterion and the exact data: ordered
image ids and file hashes, annotation hash and box count where boxes matter, BN images for unit
ablation, see ``score_identity``; so sweeps reuse them and a changed manifest never does) -> remove
(or linearly replace) units -> prune heads -> allocate and prune hidden widths ->
least-squares refit -> BatchNorm recalibration -> held-out diagnostic and analytic size -> save
``model.pt``, ``spec.json`` and ``build.json`` in ``OUT_ROOT/NAME/``. The model directory is
assembled under a temporary name and renamed at the end, after a reload check; an existing
directory is never overwritten. The config schema is in README.md ("Build recipes").

The calibration images come from ``calibration.py`` (``python -m
models.efficientvit_sam_l0.pruned.calibration setup``). Score the result on COCO val2017 with
``sam_pruning_evaluate.py``, which uses the shared ``models.efficientvit_sam_l0.evaluation`` benchmark.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_ROOT = Path('runs') / 'pruning' / 'models'
DEFAULT_SCORES_DIR = Path('runs') / 'pruning' / 'scores'
SCORES_FORMAT = 'tinysegment-pruning-scores/v1'
SCORES_VERSION = 2  # 2: file names and payloads carry the data identity digest.
NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')

DEFAULTS = {
    'remove': None,
    'hidden': None,
    'heads': None,
    'recovery': {'refit': True, 'bn': True, 'mean_shift': False, 'linear_replace': False, 'ridge': [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
                 'ridge_mode': 'mean', 'check_every': 4, 'keep_if_worse': True, 'schedule': 'group',
                 'cache_mib': 1024, 'max_positions': 2048, 'bn_batch': 4},
    'calib_images': {'scores': 256, 'refit': 128, 'bn': 512, 'ablation': 64, 'heldout': 32, 'mean': 128},
    'max_boxes': 4,
    'taylor_loss': 'task',
    'allow_unpruned': False,
    'seed': 0,
}
# criterion None: 'act_centered' when the refit or the BN recalibration is on (both absorb a dropped
# channel's mean), else 'act_norm'.
HIDDEN_DEFAULTS = {'mode': 'uniform', 'keep': None, 'target_gmac': None, 'scope': 'all', 'criterion': None,
                   'max_prune': 0.75, 'round_to': 16, 'min_width': 16, 'measure': 'macs', 'normalize': 'mean',
                   'cost_power': 1.0}
HEAD_DEFAULTS = {'keep': 0.5, 'scope': 'all', 'criterion': 'taylor'}
REMOVE_DEFAULTS = {'units': None, 'count': None, 'score': 'block_influence', 'cost': None, 'metric': 'nmse',
                   'scope': 'all', 'bn_images': 0}
CALIB_LIMITS = {'scores': 512, 'refit': 512, 'bn': 512, 'ablation': 512, 'heldout': 256, 'mean': 512}
# Mirrors of importance/allocate/reconstruct constants, so validation runs before torch is imported
# (tests check that they agree).
HIDDEN_CRITERIA = ('act_norm', 'act_centered', 'taylor', 'taylor_centered', 'l1')
HEAD_CRITERIA = ('taylor', 'ablation')
UNIT_CRITERIA = ('block_influence', 'ablation')
UNIT_METRICS = ('nmse', 'task', 'task_delta')
TAYLOR_LOSSES = ('task', 'relative')
SCHEDULES = ('group', 'stage')
MEASURES = ('macs', 'channels')
NORMALIZATIONS = ('mean', 'sum', 'none')
HOOK_CRITERIA = ('act_norm', 'act_centered', 'taylor', 'taylor_centered', 'block_influence')
TAYLOR_CRITERIA = ('taylor', 'taylor_centered')


# Config

def _merge(given, defaults, what):
    if not isinstance(given, dict):
        raise ValueError(f'{what} must be an object')
    unknown = set(given) - set(defaults)
    if unknown:
        raise ValueError(f'Unknown {what} keys: {sorted(unknown)}; allowed: {sorted(defaults)}')
    return {**defaults, **given}


def _fraction(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise ValueError(f'{what} must be a number in (0, 1]')
    return float(value)


def _count(value, what, low=0, high=None):
    if isinstance(value, bool) or not isinstance(value, int) or value < low or (high is not None and value > high):
        raise ValueError(f'{what} must be an integer in [{low}, {high if high is not None else "inf"}]')
    return value


def _scope(value, what):
    if isinstance(value, str) or (isinstance(value, list) and value and all(isinstance(v, str) for v in value)):
        return value
    raise ValueError(f'{what} must be a scope name or a non-empty list of paths and scope names')


def resolve_config(config):
    """Validate a recipe and return it with every default filled in."""
    resolved = _merge(config, DEFAULTS, 'config')
    resolved['recovery'] = _merge(config.get('recovery') or {}, DEFAULTS['recovery'], 'recovery')
    resolved['calib_images'] = _merge(config.get('calib_images') or {}, DEFAULTS['calib_images'], 'calib_images')
    for key, limit in CALIB_LIMITS.items():
        _count(resolved['calib_images'][key], f'calib_images.{key}', 1, limit)
    _count(resolved['max_boxes'], 'max_boxes', 1)
    _count(resolved['seed'], 'seed', 0)
    if resolved['taylor_loss'] not in TAYLOR_LOSSES:
        raise ValueError(f'taylor_loss must be one of {TAYLOR_LOSSES}')
    if not isinstance(resolved['allow_unpruned'], bool):
        raise ValueError('allow_unpruned must be true or false')
    recovery = resolved['recovery']
    for key in ('refit', 'bn', 'mean_shift', 'linear_replace', 'keep_if_worse'):
        if not isinstance(recovery[key], bool):
            raise ValueError(f'recovery.{key} must be true or false')
    if recovery['ridge_mode'] not in ('mean', 'standardized'):
        raise ValueError('recovery.ridge_mode must be "mean" or "standardized"')
    _count(recovery['check_every'], 'recovery.check_every', 2)
    if recovery['schedule'] not in SCHEDULES:
        raise ValueError(f'recovery.schedule must be one of {SCHEDULES}')
    ridges = recovery['ridge'] if isinstance(recovery['ridge'], list) else [recovery['ridge']]
    if not ridges or any(isinstance(r, bool) or not isinstance(r, (int, float)) or r < 0 for r in ridges):
        raise ValueError('recovery.ridge must be a non-negative number or a non-empty list of them')
    _count(recovery['max_positions'], 'recovery.max_positions', 1)
    _count(recovery['cache_mib'], 'recovery.cache_mib', 0)
    _count(recovery['bn_batch'], 'recovery.bn_batch', 1)

    if resolved['remove'] is not None:
        remove = _merge(resolved['remove'], REMOVE_DEFAULTS, 'remove')
        if (remove['units'] is None) == (remove['count'] is None):
            raise ValueError('remove needs exactly one of "units" (a list) and "count"')
        if remove['units'] is not None:
            if not isinstance(remove['units'], list) or not all(isinstance(u, str) for u in remove['units']):
                raise ValueError('remove.units must be a list of unit paths')
        else:
            _count(remove['count'], 'remove.count', 0, 19)
            if remove['score'] not in UNIT_CRITERIA:
                raise ValueError(f'remove.score must be one of {UNIT_CRITERIA}')
            if remove['cost'] not in (None, 'mac'):
                raise ValueError('remove.cost must be null or "mac"')
            if remove['metric'] not in UNIT_METRICS:
                raise ValueError(f'remove.metric must be one of {UNIT_METRICS}')
            if remove['metric'] != 'nmse' and remove['score'] != 'ablation':
                raise ValueError('remove.metric task/task_delta needs score "ablation"')
            _scope(remove['scope'], 'remove.scope')
            _count(remove['bn_images'], 'remove.bn_images', 0, 512)
        resolved['remove'] = remove
    if resolved['hidden'] is not None:
        hidden = _merge(resolved['hidden'], HIDDEN_DEFAULTS, 'hidden')
        if hidden['mode'] not in ('uniform', 'global'):
            raise ValueError('hidden.mode must be "uniform" or "global"')
        if hidden['criterion'] is None:
            hidden['criterion'] = 'act_centered' if recovery['refit'] or recovery['bn'] else 'act_norm'
        if hidden['criterion'] not in HIDDEN_CRITERIA:
            raise ValueError(f'hidden.criterion must be one of {HIDDEN_CRITERIA}')
        if hidden['mode'] == 'uniform':
            if hidden['keep'] is None or hidden['target_gmac'] is not None:
                raise ValueError('uniform hidden pruning needs "keep" (and no "target_gmac")')
        elif (hidden['keep'] is None) == (hidden['target_gmac'] is None):
            raise ValueError('global hidden pruning needs exactly one of "keep" and "target_gmac"')
        if hidden['keep'] is not None:
            _fraction(hidden['keep'], 'hidden.keep')
        if hidden['target_gmac'] is not None and (isinstance(hidden['target_gmac'], bool) or not isinstance(
                hidden['target_gmac'], (int, float)) or hidden['target_gmac'] <= 0):
            raise ValueError('hidden.target_gmac must be a positive number')
        if not 0 <= hidden['max_prune'] < 1:
            raise ValueError('hidden.max_prune must lie in [0, 1)')
        _count(hidden['round_to'], 'hidden.round_to', 1)
        _count(hidden['min_width'], 'hidden.min_width', 1)
        if hidden['measure'] not in MEASURES:
            raise ValueError(f'hidden.measure must be one of {MEASURES}')
        if hidden['target_gmac'] is not None and hidden['measure'] != 'macs':
            raise ValueError('hidden.target_gmac needs measure "macs"')
        if hidden['normalize'] not in NORMALIZATIONS:
            raise ValueError(f'hidden.normalize must be one of {NORMALIZATIONS}')
        cost_power = hidden['cost_power']
        if isinstance(cost_power, bool) or not isinstance(cost_power, (int, float)) or not 0 <= cost_power <= 1:
            raise ValueError('hidden.cost_power must be a number in [0, 1]')
        _scope(hidden['scope'], 'hidden.scope')
        resolved['hidden'] = hidden
    if resolved['heads'] is not None:
        heads = _merge(resolved['heads'], HEAD_DEFAULTS, 'heads')
        _fraction(heads['keep'], 'heads.keep')
        if heads['criterion'] not in HEAD_CRITERIA:
            raise ValueError(f'heads.criterion must be one of {HEAD_CRITERIA}')
        _scope(heads['scope'], 'heads.scope')
        resolved['heads'] = heads
    if recovery['linear_replace'] and resolved['remove'] is None:
        raise ValueError('recovery.linear_replace needs a "remove" step')
    return resolved


def read_config(value):
    """A JSON file path, or inline JSON when ``value`` starts with ``{``."""
    text = value if value.lstrip().startswith('{') else Path(value).read_text(encoding='utf-8')
    config = json.loads(text)
    if not isinstance(config, dict):
        raise ValueError('The config must be a JSON object')
    return config


def configure_threads(threads):
    """Set the CPU threads, as the COCO benchmark's ``--threads`` does, and return the setting."""
    import torch
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError('threads must be a positive integer')
    torch.set_num_threads(threads)
    return {'device': 'cpu', 'threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads()}


# Logging

class Log:
    def __init__(self, quiet=False):
        self.quiet = quiet

    def __call__(self, message):
        if not self.quiet:
            print(message, file=sys.stderr, flush=True)

    def progress(self, label, total=None, every=None):
        state = {'last': 0}
        step = every or max(1, (total or 64) // 8)

        def report(done, *_):
            if done - state['last'] >= step or (total and done == total):
                state['last'] = done
                self(f'  {label}: {done}/{total if total else "?"}')
        return report


# Scores

def _atomic_json(path, data):
    from models.efficientvit_sam_l0.pruned.surgery import _atomic_write
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(path, lambda stream: stream.write(json.dumps(data, indent=1) + '\n'), text=True)


def _needs_boxes(kind, criterion):
    """Whether a score depends on the boxes and targets (the annotation file and ``max_boxes``)."""
    return criterion in TAYLOR_CRITERIA or (kind == 'units' and criterion == 'ablation')


def score_identity(baseline_sha, kind, criterion, data=None, *, bn_data=None, bn_batch=None, taylor_loss='task'):
    """Everything a cached score depends on: the baseline, the criterion and the exact data.

    ``data`` and ``bn_data`` are CalibrationSets (``None`` for the data-free ``l1``). The data part
    is ``CalibrationSet.fingerprint``: the ordered image ids and file hashes, plus the annotation
    hash and ``max_boxes`` for box-based criteria. Unit ablation with BN recalibration adds the BN
    images and batch size; Taylor criteria add ``taylor_loss``.
    """
    identity = {'baseline_sha256': baseline_sha, 'kind': kind, 'criterion': criterion,
                'data': data.fingerprint(masks=_needs_boxes(kind, criterion)) if data is not None else None}
    if bn_data is not None:
        identity['bn'] = dict(bn_data.fingerprint(masks=False), batch_size=bn_batch)
    if criterion in TAYLOR_CRITERIA:
        identity['taylor_loss'] = taylor_loss
    return identity


def identity_digest(identity):
    text = json.dumps(identity, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]


def score_file(scores_dir, identity):
    """``<sha16>-<kind>-<criterion>[-calib<n>][-b<boxes>][-bn<k>][-rel]-<digest>-v<version>.json``.

    The readable parts are for people; the 12-hex digest of ``score_identity`` is what keys it.
    """
    parts = [identity['baseline_sha256'][:16], identity['kind'], identity['criterion']]
    data = identity['data']
    if data is not None:
        parts.append(f'calib{data["count"]}')
        if 'max_boxes' in data:
            parts.append(f'b{data["max_boxes"]}')
    if identity.get('bn'):
        parts.append(f'bn{identity["bn"]["count"]}')
    if identity.get('taylor_loss') == 'relative':
        parts.append('rel')
    parts += [identity_digest(identity), f'v{SCORES_VERSION}']
    return Path(scores_dir) / ('-'.join(parts) + '.json')


def ensure_scores(baseline, calib, needs, scores_dir, baseline_sha, *, counts, max_boxes=None, recompute=False,
                  log=None, bn_images=0, bn_batch=4, taylor_loss='task'):
    """Return ``{(kind, criterion): {'scores': {path: tensor}, 'file', 'cached', 'payload'}}``.

    ``needs``: (kind, criterion) pairs with kind hidden/heads/units. Scores use the first
    ``counts['scores']`` (``counts['ablation']`` for ablation) images of ``calib``, whose
    ``max_boxes`` sets the boxes (``max_boxes``, if given, must agree). A cached file is reused only
    when its stored identity equals the requested one (``score_identity``); a file whose content
    does not match its name raises ValueError. Hook-based criteria that are missing are computed
    together in one pass.
    """
    from models.efficientvit_sam_l0.pruned import importance
    log = log or Log(True)
    if max_boxes is not None and max_boxes != calib.max_boxes:
        raise ValueError(f'max_boxes {max_boxes} differs from the calibration set\'s {calib.max_boxes}')
    results, missing = {}, []
    for kind, criterion in dict.fromkeys(needs):
        bn_data = None
        if criterion == 'l1':
            data = None
        elif criterion == 'ablation':
            data = calib.head(counts['ablation'], masks=_needs_boxes(kind, criterion))
            if kind == 'units' and bn_images:
                bn_data = calib.head(bn_images, masks=False)
        else:
            data = calib.head(counts['scores'], masks=_needs_boxes(kind, criterion))
        identity = score_identity(baseline_sha, kind, criterion, data, bn_data=bn_data, bn_batch=bn_batch,
                                  taylor_loss=taylor_loss)
        path = score_file(scores_dir, identity)
        if path.is_file() and not recompute:
            payload = json.loads(path.read_text(encoding='utf-8'))
            if payload.get('format') != SCORES_FORMAT or payload.get('baseline_sha256') != baseline_sha:
                raise ValueError(f'{path} is not a score cache of this baseline')
            if payload.get('identity') != identity:
                raise ValueError(f'{path} holds scores of other data than its name says; '
                                 'rerun with --recompute-scores to overwrite it')
            results[(kind, criterion)] = {'scores': importance.from_json(payload['scores']), 'file': str(path),
                                          'cached': True, 'payload': payload}
        else:
            missing.append({'kind': kind, 'criterion': criterion, 'data': data, 'bn_data': bn_data,
                            'identity': identity, 'path': path})
    hook_based = [m for m in missing if m['criterion'] in HOOK_CRITERIA]
    if hook_based:
        images = counts['scores']
        data = calib.head(images, masks=any(_needs_boxes(m['kind'], m['criterion']) for m in hook_based))
        names = ', '.join(f'{m["kind"]}/{m["criterion"]}' for m in hook_based)
        log(f'scores: {names} on {images} calibration images')
        started = time.perf_counter()
        result = importance.score_pass(
            baseline, data,
            hidden=[m['criterion'] for m in hook_based if m['kind'] == 'hidden'] or None,
            heads=[m['criterion'] for m in hook_based if m['kind'] == 'heads'] or None,
            units=[m['criterion'] for m in hook_based if m['kind'] == 'units'] or None,
            taylor_loss=taylor_loss, progress=log.progress('score pass', images))
        wall = time.perf_counter() - started
        for m in hook_based:
            scores = result[m['kind']][m['criterion']]
            details = {'mean_task_loss': result['mean_loss'], 'taylor_images': result['taylor_images']}
            payload = _score_payload(m, scores, data, wall, details)
            _atomic_json(m['path'], payload)
            results[(m['kind'], m['criterion'])] = {'scores': scores, 'file': str(m['path']), 'cached': False,
                                                    'payload': payload}
    for m in missing:
        kind, criterion, data = m['kind'], m['criterion'], m['data']
        if (kind, criterion) in results:
            continue
        started = time.perf_counter()
        details = {}
        if criterion == 'l1':
            log('scores: hidden/l1 (weights only)')
            scores = importance.l1_scores(baseline)
        elif kind == 'heads':
            log(f'scores: heads/ablation on {len(data)} calibration images')
            scores = importance.head_ablation(baseline, data, progress=log.progress('head ablation', len(data)))
        elif kind == 'units':
            log(f'scores: units/ablation on {len(data)} calibration images')
            result = importance.unit_ablation(baseline, data, bn_data=m['bn_data'], bn_images=bn_images,
                                              bn_batch=bn_batch, progress=log.progress('unit ablation', len(data)))
            scores = result['nmse']
            details = {'metrics': {metric: importance.to_json(result[metric])
                                   for metric in ('nmse', 'task', 'task_delta')},
                       'base_task_loss': result['base_task'], 'bn_images': bn_images,
                       'bn_batch': bn_batch if bn_images else None}
        else:
            raise ValueError(f'No scorer for {kind}/{criterion}')
        wall = time.perf_counter() - started
        payload = _score_payload(m, scores, data, wall, details)
        _atomic_json(m['path'], payload)
        results[(kind, criterion)] = {'scores': scores, 'file': str(m['path']), 'cached': False, 'payload': payload}
    return results


def _score_payload(entry, scores, data, wall, details):
    from models.efficientvit_sam_l0.pruned import importance
    identity = entry['identity']
    return {'format': SCORES_FORMAT, 'version': SCORES_VERSION, 'kind': entry['kind'],
            'criterion': entry['criterion'], 'baseline_sha256': identity['baseline_sha256'],
            'identity': identity, 'digest': identity_digest(identity),
            'data': data.describe() if data is not None else None,
            'max_boxes': (identity['data'] or {}).get('max_boxes'), 'wall_s': wall, **details,
            'scores': importance.to_json(scores)}


def unit_metric(entry, metric):
    """Unit ablation scores for ``metric`` from a score cache entry."""
    from models.efficientvit_sam_l0.pruned import importance
    if metric == 'nmse':
        return entry['scores']
    return importance.from_json(entry['payload']['metrics'][metric])


# Build

def _git_head():
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT, capture_output=True, text=True,
                                timeout=10)
        return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def heldout_diagnostic(model, baseline, data):
    """Normalized embedding MSE and cosine vs the baseline, and the task loss of both, on ``data``."""
    import torch
    import torch.nn.functional as F
    from models.efficientvit_sam_l0.pruned.importance import embedding_nmse, evaluating, record_loss
    nmse, cosine, loss_model, loss_base, images, boxed = 0.0, 0.0, 0.0, 0.0, 0, 0
    with evaluating(model), evaluating(baseline), torch.no_grad():
        for record in data:
            reference = baseline.image_encoder(record['x'])
            output = model.image_encoder(record['x'])
            nmse += float(embedding_nmse(output, reference).sum())
            cosine += float(F.cosine_similarity(output.flatten(2), reference.flatten(2), dim=1).mean())
            if len(record['boxes']):
                loss_model += float(record_loss(model, output, record))
                loss_base += float(record_loss(baseline, reference, record))
                boxed += 1
            images += 1
    return {'images': images, 'role': data.role, 'embedding_nmse': nmse / images, 'embedding_cosine': cosine / images,
            'task_loss': loss_model / boxed if boxed else None,
            'baseline_task_loss': loss_base / boxed if boxed else None, 'max_boxes': data.max_boxes}


def heldout_nmse(model, baseline, data):
    """Mean normalized embedding MSE of ``model`` against ``baseline`` on ``data`` (images only)."""
    import torch
    from models.efficientvit_sam_l0.pruned.importance import embedding_nmse, evaluating
    total, images = 0.0, 0
    with evaluating(model), evaluating(baseline), torch.no_grad():
        for x in data.images():
            total += float(embedding_nmse(model.image_encoder(x), baseline.image_encoder(x)).sum())
            images += x.shape[0]
    return total / images


def structurally_pruned(spec, original_groups):
    """Whether ``spec`` removes a unit or keeps fewer channels or heads than ``original_groups``."""
    return bool(spec['removed']) or any(
        len(kept) < original_groups[kind][path] for kind in ('hidden', 'heads') for path, kept in spec[kind].items())


def build(name, config, *, coco_root=None, out_root=DEFAULT_OUT_ROOT, scores_dir=DEFAULT_SCORES_DIR, threads=6,
          recompute_scores=False, log=None, configure=True):
    """Run a recipe and return the published model directory. See the module docstring."""
    log = log or Log()
    if not NAME.match(name):
        raise ValueError(f'Invalid model name {name!r}: use letters, digits, ".", "_" and "-"')
    resolved = resolve_config(config)
    out_root = Path(out_root)
    final = out_root / name
    if final.exists():
        raise FileExistsError(f'{final} already exists; choose another --name (models are never overwritten)')
    compute_info = None
    if configure:
        compute_info = configure_threads(threads)
    import torch
    from models.efficientvit_sam_l0.pruned import allocate, importance, reconstruct, surgery
    from models.efficientvit_sam_l0.pruned.calibration import CalibrationSet, cached_sha256
    from models.efficientvit_sam_l0.pruned.loader import load_pruned_model
    from models.storage import MANIFEST
    from tinysegment import load_segmenter

    wall, started_all = {}, time.perf_counter()

    def timed(step):
        class Timer:
            def __enter__(self):
                self.start = time.perf_counter()
                log(f'[{step}]')

            def __exit__(self, *exc):
                wall[step] = wall.get(step, 0.0) + time.perf_counter() - self.start
        return Timer()

    counts, boxes, seed = resolved['calib_images'], resolved['max_boxes'], resolved['seed']
    recovery = resolved['recovery']
    needs, remove, hidden, heads = [], resolved['remove'], resolved['hidden'], resolved['heads']
    unit_bn_images = remove['bn_images'] if remove and remove['count'] and remove['score'] == 'ablation' else 0
    with timed('load'):
        stage = load_segmenter()
        baseline = stage.model.eval()
        baseline_sha = MANIFEST['segmenter']['sha256']
        needed = max(counts['scores'], counts['refit'], counts['bn'], counts['ablation'], counts['mean'],
                     unit_bn_images)
        calib = CalibrationSet(coco_root, 'calib', limit=needed, max_boxes=boxes)
        heldout = CalibrationSet(coco_root, 'heldout', limit=counts['heldout'], max_boxes=boxes)
        baseline_costs = allocate.mac_costs(baseline)

    if remove is not None and remove['count'] is not None and remove['count'] > 0:
        needs.append(('units', remove['score']))
    if hidden is not None:
        needs.append(('hidden', hidden['criterion']))
    if heads is not None:
        needs.append(('heads', heads['criterion']))
    with timed('scores'):
        scores = ensure_scores(baseline, calib, needs, scores_dir, baseline_sha, counts=counts, max_boxes=boxes,
                               recompute=recompute_scores, log=log, bn_images=unit_bn_images,
                               bn_batch=recovery['bn_batch'], taylor_loss=resolved['taylor_loss'])

    pruned = copy.deepcopy(baseline)
    allocation = {}
    with timed('surgery'):
        units = []
        if remove is not None:
            available = surgery.enumerate_groups(baseline)['units']
            if remove['units'] is not None:
                unknown = [u for u in remove['units'] if u not in available]
                if unknown:
                    raise ValueError(f'Unknown units {unknown}')
                units = [u for u in available if u in remove['units']]
            elif remove['count']:
                entry = scores[('units', remove['score'])]
                unit_scores = entry['scores'] if remove['score'] != 'ablation' else unit_metric(entry, remove['metric'])
                candidates = {u: unit_scores[u] for u in allocate.scope_groups(available, remove['scope'])}
                costs = baseline_costs['units'] if remove['cost'] == 'mac' else None
                units = allocate.choose_units(candidates, remove['count'], costs)
            for unit in units:
                if recovery['linear_replace']:
                    surgery.replace_unit(pruned, unit)
                else:
                    surgery.remove_unit(pruned, unit)
            allocation['units'] = {'removed': units, 'replaced': bool(recovery['linear_replace'])}
        if heads is not None:
            counts_now = surgery.enumerate_groups(pruned)['heads']
            scoped = allocate.scope_groups(counts_now, heads['scope'])
            head_scores = scores[('heads', heads['criterion'])]['scores']
            kept = allocate.head_allocation({p: counts_now[p] for p in scoped}, head_scores, heads['keep'])
            for path, indices in kept.items():
                surgery.prune_heads(pruned, path, indices, original=True)
            allocation['heads'] = {'scope': heads['scope'], 'kept': kept}
        if hidden is not None:
            costs = allocate.mac_costs(pruned)
            widths_now = costs['widths']
            scoped = allocate.scope_groups(widths_now, hidden['scope'])
            groups = {p: widths_now[p] for p in scoped}
            hidden_scores = scores[('hidden', hidden['criterion'])]['scores']
            info = {}
            if hidden['mode'] == 'uniform':
                widths = allocate.uniform_widths(groups, hidden['keep'], round_to=hidden['round_to'],
                                                 min_width=hidden['min_width'])
            else:
                widths, info = allocate.global_allocation(
                    groups, {p: hidden_scores[p] for p in groups}, costs['hidden'], keep=hidden['keep'],
                    target_macs=None if hidden['target_gmac'] is None else hidden['target_gmac'] * 1e9,
                    total_macs=costs['total'], measure=hidden['measure'], max_prune=hidden['max_prune'],
                    round_to=hidden['round_to'], min_width=hidden['min_width'], normalize=hidden['normalize'],
                    cost_power=hidden['cost_power'])
            for path, width in widths.items():
                if width < groups[path]:
                    surgery.prune_hidden(pruned, path, allocate.top_indices(hidden_scores[path], width), original=True)
            allocation['hidden'] = {'mode': hidden['mode'], 'scope': hidden['scope'],
                                    'widths': {p: [widths[p], groups[p]] for p in groups}, 'info': info}
    original_groups = surgery.enumerate_groups(baseline)
    if not resolved['allow_unpruned'] and not structurally_pruned(surgery.current_spec(pruned), original_groups):
        raise ValueError('The recipe prunes nothing (no unit removed, every scoped group kept at full width); '
                         'set "allow_unpruned": true to build a recovery-only control')

    report = {}
    pre_bn = None
    refit_data = calib.head(counts['refit'], masks=False)
    options = {'ridge': recovery['ridge'], 'ridge_mode': recovery['ridge_mode'],
               'check_every': recovery['check_every'], 'keep_if_worse': recovery['keep_if_worse'],
               'max_positions_per_image': recovery['max_positions'], 'schedule': recovery['schedule'],
               'cache_mib': recovery['cache_mib'], 'seed': seed}
    if recovery['mean_shift']:
        # Zero-cost constant correction for the dropped channels' mean (user decision 2026-11-30: a
        # separate 'mean-correction only' row). Runs first; a later refit or BN step overrides it.
        with timed('mean_shift'):
            report['mean_shift'] = reconstruct.mean_shift(pruned, baseline, calib.head(counts['mean'], masks=False),
                                                          counts['mean'],
                                                          progress=log.progress('mean shift', counts['mean']))
        if not report['mean_shift']['groups']:
            raise ValueError('recovery.mean_shift needs pruned hidden channels or heads; removed units get no '
                             'mean correction')
    if recovery['refit']:
        with timed('refit'):
            report['refit'] = reconstruct.refit_consumers(
                pruned, baseline, refit_data, progress=_pass_progress(log, counts['refit']), **options)
    elif recovery['linear_replace'] and units:
        with timed('linear_replace'):
            report['refit'] = reconstruct.fit_linear_replacements(
                pruned, baseline, refit_data, progress=_pass_progress(log, counts['refit']), **options)
    if recovery['bn']:
        with timed('diagnostic'):  # Shows whether the recalibration below helped.
            pre_bn = heldout_nmse(pruned, baseline, heldout)
        with timed('bn'):
            report['bn'] = reconstruct.recalibrate_bn(pruned, calib.head(counts['bn'], masks=False), counts['bn'],
                                                      batch_size=recovery['bn_batch'],
                                                      progress=log.progress('bn recalibration', counts['bn']))

    with timed('diagnostic'):
        diagnostic = heldout_diagnostic(pruned, baseline, heldout)
        diagnostic['embedding_nmse_before_bn'] = pre_bn
        pruned_costs = allocate.mac_costs(pruned)

    spec = surgery.current_spec(pruned)
    summary = {
        'removed': spec['removed'], 'replaced': spec.get('replaced', {}),
        'hidden': {p: [len(v), original_groups['hidden'][p]] for p, v in spec['hidden'].items()},
        'heads': {p: [len(v), original_groups['heads'][p]] for p, v in spec['heads'].items()},
        'parameters': sum(p.numel() for p in pruned.parameters()),
        'baseline_parameters': sum(p.numel() for p in baseline.parameters()),
        'image_encoder_parameters': sum(p.numel() for p in pruned.image_encoder.parameters()),
        'baseline_image_encoder_parameters': sum(p.numel() for p in baseline.image_encoder.parameters()),
        'encoder_gmac_analytic': pruned_costs['total'] / 1e9,
        'baseline_encoder_gmac_analytic': baseline_costs['total'] / 1e9,
    }
    meta = {
        'name': name, 'config': config, 'resolved_config': resolved,
        'baseline': {'sha256': baseline_sha, 'checkpoint': str(stage.checkpoint)},
        'calibration': {'calib': calib.describe(), 'heldout': heldout.describe(),
                        'annotations_sha256': cached_sha256(calib.annotation_path), 'images': counts},
        'scores': {f'{k}/{c}': {'file': v['file'], 'cached': v['cached'], 'digest': v['payload']['digest'],
                                'images': (v['payload'].get('data') or {}).get('images')}
                   for (k, c), v in scores.items()},
        'allocation': allocation, 'recovery': report, 'summary': summary,
        'diagnostic': diagnostic, 'compute': compute_info, 'git_head': _git_head(),
        'torch': str(torch.__version__), 'wall_s': dict(wall),
    }

    out_root.mkdir(parents=True, exist_ok=True)
    staging = out_root / f'.{name}.building'
    if staging.exists():
        raise FileExistsError(f'{staging} is left from an earlier build of {name}; remove it first')
    staging.mkdir()
    with timed('save'):
        model_path = surgery.save_pruned(pruned, staging / 'model.pt', meta=meta)
        reloaded = load_pruned_model(model_path)
        probe = heldout[0]['x']
        with torch.no_grad():
            difference = float((reloaded.image_encoder(probe) - pruned.image_encoder(probe)).abs().max())
        if difference > 1e-5:
            raise RuntimeError(f'Reloaded model differs from the built one by {difference}; kept {staging}')
    build_json = staging / 'build.json'
    record = json.loads(build_json.read_text(encoding='utf-8'))
    record['reload_check'] = {'max_abs_encoder_difference': difference, 'image': heldout.entries[0]['file_name']}
    record['wall_s'] = {**wall, 'total': time.perf_counter() - started_all}
    _atomic_json(build_json, record)
    staging.rename(final)
    log(f'built {final}')
    return final


def _pass_progress(log, images):
    def report(number, passes, done):
        if done == images:
            log(f'  refit pass {number + 1}/{passes}: {done} images')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description='Build a pruned EfficientViT-SAM L0 from a JSON recipe.')
    parser.add_argument('--name', required=True, help='Model name; the output is OUT_ROOT/NAME/model.pt')
    parser.add_argument('--config', required=True, help='Recipe JSON file, or inline JSON starting with {')
    parser.add_argument('--coco-root', default=None,
                        help='COCO root with train2017_subset/ and annotations/ (default: $COCO_ROOT, else the '
                             'evaluation cache ~/.cache/tinysegment/coco)')
    parser.add_argument('--out-root', default=str(DEFAULT_OUT_ROOT))
    parser.add_argument('--scores-dir', default=str(DEFAULT_SCORES_DIR), help='Importance score cache')
    parser.add_argument('--threads', type=int, default=6, help='CPU threads (default 6)')
    parser.add_argument('--recompute-scores', action='store_true', help='Ignore cached scores')
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args(argv)
    try:
        config = read_config(args.config)
        resolve_config(config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if (Path(args.out_root) / args.name).exists():
        parser.error(f'{Path(args.out_root) / args.name} already exists; models are never overwritten')
    path = build(args.name, config, coco_root=args.coco_root, out_root=args.out_root, scores_dir=args.scores_dir,
                 threads=args.threads, recompute_scores=args.recompute_scores,
                 log=Log(args.quiet))
    print(path / 'model.pt')
    return 0


if __name__ == '__main__':
    sys.exit(main())

"""Closed-form recovery after structural pruning (no gradient training).

``refit_consumers`` (least-squares refit). For every pruned hidden group the consumer convolution
(the 1x1 ``point_conv`` of MBConv/FusedMBConv, the 3x3 ``conv2`` of ResBlock), for every pruned
LiteMLA its 1x1 ``proj``, and for every unit replaced by ``surgery.LinearUnit`` its 1x1 conv, is
refit so that its pre-norm output on the PRUNED model's actual input matches the ORIGINAL model's
pre-norm output at the same location (for a ``LinearUnit``: ``x + conv(x)`` matches the original
unit's output). Per item, over calibration images and sampled output positions, the normal
equations of ``y ~ W z + b`` are accumulated in float64 (``sum z``, ``sum y``, ``sum z z^T``,
``sum z y^T``, ``sum y^2``); ``z`` is the conv input (an unfolded patch for a k x k conv). The
solution is the centered ridge solve ``(C_zz + lambda I) W^T = C_zy``, ``b = mean_y - W mean_z``
with ``lambda = ridge * trace(C_zz) / D`` (relative ridge, intercept not penalized). The best ridge
depends on the layer and the sample count (L0's stage-3/4 activations vary little within an image,
so the effective sample size is closer to the image count than to the position count), so by
default it is chosen per item from ``RIDGE_GRID`` on held-out calibration images (every
``check_every``-th image): each candidate is solved on the rest and scored on them, the winner is
re-solved on all images, and an item none of whose candidates beats its current weights on the
held-out images is left as it is. The weights are written back in the model dtype; the intercept
goes into the conv bias if it has one, else it is folded into the following BatchNorm (``BN(y + b) == BN'(y)`` with ``running_mean' =
running_mean - b``, exact in eval mode; the running statistics are taken from the ORIGINAL model's
BatchNorm, because the fit reproduces the original pre-norm output, so a refit after a BN
recalibration is still consistent), else a bias is added. Every L0 consumer is bias-free and
followed by a BatchNorm, so the saved architecture does not change.

Order: items run in forward (module) order. With ``schedule='group'`` (default) each item is fitted
after every item before it, so every fit sees all upstream refits. With ``schedule='stage'`` all
items of one backbone stage (or of the neck) share one pass and do not see the refits of earlier
items in the same stage. That is cheaper but clearly worse when many groups are pruned: on a model
with every hidden group at half width (8 calibration images, 8 held-out images), the held-out
normalized embedding MSE was 1.94 without recovery, 2.44 with ``stage`` and 0.21 with ``group``.

Cost. The ``group`` schedule splits the encoder into segments (each backbone op, the neck input
merge, each neck middle op, the neck output and norm) and keeps every calibration image's
activations at the current segment boundary for both models (the "frontier", plus the stage
outputs the neck still needs), so an item only re-runs its own segment, truncated right after the
item, and the frontier is advanced once per segment. Caching starts at the first boundary from
which the frontier of all images fits in ``cache_mib`` (default 1024 MiB). With 128 images that is
the input of the stage-1 body (``stages.1.op_list.1``), 4 MiB per image and model, and the frontier
never grows after it. It is advanced in place, image by image, so the cache peaks at ``cache_mib``
plus one image's pair (1 GiB + 8 MiB here); the float64 normal equations of the item being fitted
and one image's segment activations come on top. Only the stage-0 body and the stage-1 entry
before it run truncated full forwards. When all 23 groups of L0 are pruned, the original model's
share is 1.98 full encoder passes per image, against 12.2 with truncated full forwards for every
item (MAC counts). The pruned model's share is the same or less, in proportion to its MACs.
``cache_mib=0`` disables the cache (the fits are the same). ``stage`` runs at most six truncated
full forwards per model and image (2.7 full passes of the original model). Accumulating ``z z^T``
costs ``D^2 P`` float64 MACs per image (D = kept inputs, P = sampled positions, at most
``max_positions_per_image``).
Positions are drawn per image and item with a seeded generator and are the same in both models.

``recalibrate_bn``: AdaBN-style re-estimation of every encoder BatchNorm's running statistics
(reset, cumulative average with ``momentum=None``, BN layers alone in train mode, ``no_grad``
forwards in batches), after which the model is back in eval mode with the original momenta. Only
BN buffers change. In the fewer-norm blocks (stage-3 bodies, stage-4 local MBConvs) and LiteMLA
only the last conv of the block has a BatchNorm. The variance estimate is the mean of per-batch
variances, so larger batches capture more of the between-image spread.
"""
import torch
from torch import nn

from efficientvit.models.nn.ops import ConvLayer, LiteMLA
from efficientvit.models.utils import list_sum
from models.efficientvit_sam_l0.pruned import surgery
from models.efficientvit_sam_l0.pruned.importance import evaluating, hooked, unit_stage

SCHEDULES = ('group', 'stage')


class _Stop(Exception):
    """Raised by a hook to end a truncated forward pass."""


# Item discovery

def pruned_items(pruned, original):
    """Paths of the hidden groups and LiteMLAs narrower than in ``original``, and replaced units."""
    now, then = surgery.enumerate_groups(pruned), surgery.enumerate_groups(original)
    paths = [p for p, w in now['hidden'].items() if w < then['hidden'].get(p, w)]
    paths += [p for p, h in now['heads'].items() if h < then['heads'].get(p, h)]
    paths += list(surgery.current_spec(pruned).get('replaced', {}))
    return _ordered(pruned, paths)


def _ordered(model, paths):
    order = {name: index for index, (name, _) in enumerate(model.named_modules())}
    missing = [p for p in paths if p not in order]
    if missing:
        raise ValueError(f'No module at {missing}')
    return sorted(dict.fromkeys(paths), key=order.__getitem__)


class _Item:
    """One least-squares fit: where to read z (pruned) and y (original) and what to write."""

    def __init__(self, pruned, original, path):
        self.path = path
        module = pruned.get_submodule(path)
        if isinstance(module, surgery.LinearUnit):
            self.kind = 'replace'
            self.conv, self.norm, self.layer = module.conv, None, module
            self.reference, self.reference_norm = original.get_submodule(path), None
            if not surgery.is_unit(self.reference):
                raise ValueError(f'{path} is not a unit in the original model')
        else:
            if isinstance(module, LiteMLA):
                self.kind, layer = 'heads', module.proj
                reference = original.get_submodule(path).proj
            elif isinstance(module, surgery.HIDDEN_TYPES):
                self.kind, layer = 'hidden', surgery.hidden_parts(module)[1]
                reference = surgery.hidden_parts(original.get_submodule(path))[1]
            else:
                raise TypeError(f'{path} is a {type(module).__name__}, not a hidden group, LiteMLA or LinearUnit')
            if not isinstance(layer, ConvLayer):
                raise TypeError(f'{path}: the consumer is not a ConvLayer')
            self.conv, self.norm, self.layer = layer.conv, layer.norm, layer.conv
            self.reference, self.reference_norm = reference.conv, reference.norm
            if self.reference.out_channels != self.conv.out_channels:
                raise ValueError(f'{path}: consumer outputs differ between the models')
        if self.conv.groups != 1 or self.conv.padding_mode != 'zeros' or isinstance(self.conv.padding, str):
            raise NotImplementedError(f'{path}: only dense zero-padded convolutions can be refit')
        self.inputs = self.conv.in_channels * self.conv.kernel_size[0] * self.conv.kernel_size[1]
        self.outputs = self.conv.out_channels
        self.fit, self.check = _Stats(self.inputs, self.outputs), _Stats(self.inputs, self.outputs)

    def accumulate(self, z, y, check=False):
        (self.check if check else self.fit).add(z, y)


class _Stats:
    """Float64 sums for the normal equations of ``y ~ W z + b``."""

    def __init__(self, inputs, outputs):
        self.n = 0
        self.sz = torch.zeros(inputs, dtype=torch.float64)
        self.sy = torch.zeros(outputs, dtype=torch.float64)
        self.szz = torch.zeros(inputs, inputs, dtype=torch.float64)
        self.szy = torch.zeros(inputs, outputs, dtype=torch.float64)
        self.syy = torch.zeros(outputs, dtype=torch.float64)

    def add(self, z, y):
        z, y = z.double(), y.double()
        self.n += z.shape[0]
        self.sz += z.sum(0)
        self.sy += y.sum(0)
        self.szz += z.T @ z
        self.szy += z.T @ y
        self.syy += y.pow(2).sum(0)

    def __add__(self, other):
        total = _Stats(len(self.sz), len(self.sy))
        for name in ('n', 'sz', 'sy', 'szz', 'szy', 'syy'):
            setattr(total, name, getattr(self, name) + getattr(other, name))
        return total


def _positions(height, width, count, seed):
    total = height * width
    if count is None or count >= total:
        flat = torch.arange(total)
    else:
        generator = torch.Generator().manual_seed(seed)
        flat = torch.randperm(total, generator=generator)[:count].sort().values
    return flat // width, flat % width


def _gather(tensor, rows, cols):
    """(1, C, H, W) -> (P, C) at the given positions."""
    return tensor[0][:, rows, cols].T


def _patches(a, conv, rows, cols):
    """Unfolded input patches (P, C * kh * kw) of ``conv`` at output positions, weight order."""
    kh, kw = conv.kernel_size
    if (kh, kw) == (1, 1) and conv.stride == (1, 1) and conv.padding == (0, 0):
        return _gather(a, rows, cols)
    ph, pw = conv.padding
    padded = torch.nn.functional.pad(a, (pw, pw, ph, ph))
    iy = rows[:, None] * conv.stride[0] + torch.arange(kh)[None] * conv.dilation[0]
    ix = cols[:, None] * conv.stride[1] + torch.arange(kw)[None] * conv.dilation[1]
    patch = padded[0][:, iy[:, :, None], ix[:, None, :]]  # (C, P, kh, kw)
    return patch.permute(1, 0, 2, 3).reshape(len(rows), -1)


# Solving

def _solve(stats, ridge, ridge_mode='mean'):
    n = stats.n
    if n == 0:
        raise ValueError('No samples were collected')
    mz, my = stats.sz / n, stats.sy / n
    czz = stats.szz / n - torch.outer(mz, mz)
    czy = stats.szy / n - torch.outer(mz, my)
    czz = (czz + czz.T) / 2
    if ridge_mode == 'standardized':
        # Ridge on the correlation matrix: every input is penalized relative to its own variance.
        std = czz.diagonal().clamp_min(0).sqrt()
        floor = float(std.max()) * 1e-6 if float(std.max()) > 0 else 1.0
        std = std.clamp_min(floor)
        czz = czz / torch.outer(std, std)
        czy = czy / std[:, None]
        lam = ridge
    else:
        std = None
        scale = float(torch.trace(czz)) / czz.shape[0]
        lam = ridge * scale if scale > 0 else ridge
    system = czz + lam * torch.eye(czz.shape[0], dtype=czz.dtype)
    factor, info = torch.linalg.cholesky_ex(system)
    if int(info) == 0:
        wt = torch.cholesky_solve(czy, factor)
    else:
        wt = torch.linalg.lstsq(system, czy, driver='gelsd').solution
    if std is not None:
        wt = wt / std[:, None]
    weight = wt.T.contiguous()               # (O, D)
    bias = my - weight @ mz                  # (O,)
    return weight, bias, lam


def _error(stats, weight, bias):
    """Mean squared error of ``y ~ W z + b`` on the accumulated samples, and the variance of y."""
    n = stats.n
    mzz, mzy, mz, my, eyy = stats.szz / n, stats.szy / n, stats.sz / n, stats.sy / n, stats.syy / n
    err = (eyy.sum() - 2 * (weight * mzy.T).sum() - 2 * bias @ my + ((weight @ mzz) * weight).sum()
           + 2 * bias @ (weight @ mz) + bias @ bias)
    variance = eyy.sum() - my @ my
    return max(float(err), 0.0), float(variance)


def _bn_pair(item):
    """(pruned BN, original BN) when the consumer conv is followed by matching eval BatchNorms."""
    norm, reference = item.norm, item.reference_norm
    if (isinstance(norm, nn.BatchNorm2d) and isinstance(reference, nn.BatchNorm2d)
            and norm.running_mean is not None and reference.running_mean is not None):
        return norm, reference
    return None


def _current_map(item):
    """The affine map the item computes now, in the target's terms (the original pre-norm output).

    When the consumer's BatchNorm statistics differ from the original's (after a BN recalibration,
    say), the map is rescaled so that the original BatchNorm applied to it gives the current
    post-norm output (both norms share their affine parameters, which pruning never changes).
    """
    weight = item.conv.weight.detach().double().reshape(item.outputs, -1).cpu()
    bias = (item.conv.bias.detach().double().cpu() if item.conv.bias is not None
            else torch.zeros(item.outputs, dtype=torch.float64))
    pair = _bn_pair(item)
    if pair is not None:
        norm, reference = pair
        mean, var = norm.running_mean.double().cpu(), norm.running_var.double().cpu()
        ref_mean, ref_var = reference.running_mean.double().cpu(), reference.running_var.double().cpu()
        scale = ((ref_var + reference.eps) / (var + norm.eps)).sqrt()
        weight = weight * scale[:, None]
        bias = (bias - mean) * scale + ref_mean
    return weight, bias


def _write(item, weight, bias):
    conv = item.conv
    with torch.no_grad():
        conv.weight.copy_(weight.reshape(conv.weight.shape).to(conv.weight))
        if conv.bias is not None:
            conv.bias.copy_(bias.to(conv.bias))
            return 'bias'
        pair = _bn_pair(item)
        if pair is not None:
            # The fit reproduces the original pre-norm output, so the original statistics apply:
            # BN_original(W z + b) == BN'(W z) with running_mean' = mean_original - b.
            norm, reference = pair
            norm.running_mean.copy_(reference.running_mean - bias.to(reference.running_mean))
            norm.running_var.copy_(reference.running_var)
            return 'bn_running_mean'
        if isinstance(item.norm, nn.BatchNorm2d) and item.norm.running_mean is not None:
            item.norm.running_mean.sub_(bias.to(item.norm.running_mean))
            return 'bn_running_mean'
        if item.norm is None:
            conv.bias = nn.Parameter(bias.to(conv.weight), requires_grad=conv.weight.requires_grad)
            return 'added_bias'
    raise NotImplementedError(f'{item.path}: cannot place an intercept before a {type(item.norm).__name__}')


# Refit

RIDGE_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
CHECK_EVERY = 4


def refit_consumers(pruned, original, data, groups=None, *, ridge=RIDGE_GRID, ridge_mode='mean',
                    check_every=CHECK_EVERY, keep_if_worse=True, max_positions_per_image=2048, schedule='group',
                    seed=0, cache_mib=1024, progress=None):
    """Least-squares refit of pruned consumers (see the module docstring). Returns a report.

    ``groups``: hidden group, LiteMLA or replaced-unit paths; default ``pruned_items``. ``data``:
    records (or tensors) of single images, iterated once per pass. ``original`` is not modified.

    ``ridge`` is one relative ridge or a grid. With a grid, every ``check_every``-th image is held
    out: each candidate is solved on the other images and scored on the held-out ones, the best is
    re-solved on all images, and with ``keep_if_worse`` an item whose best candidate does not beat
    its current weights on the held-out images is left unchanged. Without held-out images (fewer
    than ``check_every`` images) the first grid value is used. ``ridge_mode='standardized'``
    penalizes each input relative to its own variance instead of the mean variance.
    ``cache_mib`` bounds the activation cache of the ``group`` schedule (0 disables it).
    ``progress(pass_index, passes, images)`` is called after every image.
    """
    if schedule not in SCHEDULES:
        raise ValueError(f'schedule must be one of {SCHEDULES}')
    grid = [float(ridge)] if isinstance(ridge, (int, float)) else [float(r) for r in ridge]
    if not grid or any(r < 0 for r in grid):
        raise ValueError('ridge must be a non-negative number or a non-empty list of them')
    if ridge_mode not in ('mean', 'standardized'):
        raise ValueError('ridge_mode must be "mean" or "standardized"')
    selecting = len(grid) > 1
    paths = pruned_items(pruned, original) if groups is None else _ordered(pruned, groups)
    report = {'schedule': schedule, 'ridge': grid if selecting else grid[0], 'ridge_mode': ridge_mode,
              'check_every': check_every if selecting else None, 'keep_if_worse': keep_if_worse,
              'max_positions_per_image': max_positions_per_image, 'seed': seed, 'passes': 0, 'images': 0,
              'items': {}}
    if not paths:
        return report
    options = (grid, ridge_mode, keep_if_worse, max_positions_per_image, seed, check_every if selecting else None)
    if schedule == 'group':
        with evaluating(pruned), evaluating(original), torch.no_grad():
            _refit_sequential(pruned, original, data, paths, options, cache_mib, progress, report)
        return report
    else:
        passes = []
        for path in paths:
            stage = unit_stage(pruned, path)
            if passes and passes[-1][0] == stage:
                passes[-1][1].append(path)
            else:
                passes.append((stage, [path]))
        passes = [members for _, members in passes]
    with evaluating(pruned), evaluating(original), torch.no_grad():
        for number, members in enumerate(passes):
            items = [_Item(pruned, original, path) for path in members]
            images = _accumulate(pruned, original, _full_sources(pruned, original, data), items,
                                 max_positions_per_image, seed, check_every if selecting else None,
                                 lambda count: progress(number, len(passes), count) if progress else None)
            for item in items:
                report['items'][item.path] = _fit(item, grid, ridge_mode, keep_if_worse, number)
            report['passes'] += 1
            report['images'] = images
    return report


def _fit(item, grid, ridge_mode, keep_if_worse, number):
    stats = item.fit + item.check
    current = _current_map(item)
    before = _error(stats, *current)
    entry = {'kind': item.kind, 'inputs': item.inputs, 'outputs': item.outputs, 'samples': stats.n,
             'held_out_samples': item.check.n, 'pass': number}
    chosen, kept = grid[0], False
    if len(grid) > 1 and item.check.n and item.fit.n:
        variance = max(_error(item.check, *current)[1], 1e-30)
        baseline = _error(item.check, *current)[0] / variance
        scores = {r: _error(item.check, *_solve(item.fit, r, ridge_mode)[:2])[0] / variance for r in grid}
        chosen = min(grid, key=lambda r: (scores[r], r))
        kept = keep_if_worse and scores[chosen] >= baseline
        entry['held_out'] = {'rel_error_current': baseline, 'rel_error_by_ridge': {str(r): v for r, v in scores.items()}}
    entry['ridge'] = chosen
    variance = max(before[1], 1e-30)
    entry['rel_error_before'] = before[0] / variance
    if kept:
        entry.update(intercept=None, rel_error_after=entry['rel_error_before'], kept_current=True)
        return entry
    weight, bias, lam = _solve(stats, chosen, ridge_mode)
    after = _error(stats, weight, bias)
    entry.update(intercept=_write(item, weight, bias), rel_error_after=after[0] / variance, kept_current=False,
                 **{'lambda': lam})
    return entry


def _full_sources(pruned, original, data):
    """Per image, forwards of both full encoders (to be truncated by the item hooks)."""
    for record in data:
        x = record['x'] if isinstance(record, dict) else record
        yield (lambda: original.image_encoder(x)), (lambda: pruned.image_encoder(x))


def _accumulate(pruned, original, sources, items, max_positions, seed, check_every, progress):
    last = items[-1]
    targets, positions = {}, {}
    image = {'index': 0}

    def reference_hook(index, item):
        def hook(module, args, output):
            if output.shape[0] != 1:
                raise ValueError('Refit expects one image per record')
            rows, cols = _positions(output.shape[-2], output.shape[-1], max_positions,
                                    _seed(seed, image['index'], item.path))
            positions[index] = (rows, cols)
            targets[index] = _gather(output, rows, cols)
            if item is last:
                raise _Stop
        return hook

    def input_hook(index, item):
        def hook(module, args):
            rows, cols = positions[index]
            a = args[0]
            check = bool(check_every) and image['index'] % check_every == check_every - 1
            if item.kind == 'replace':
                z = _gather(a, rows, cols)
                item.accumulate(z, targets[index] - z, check)
            else:
                item.accumulate(_patches(a, item.conv, rows, cols), targets[index], check)
            if item is last:
                raise _Stop
        return hook

    count = 0
    with hooked() as handles:
        for index, item in enumerate(items):
            handles.append(item.reference.register_forward_hook(reference_hook(index, item)))
            handles.append(item.layer.register_forward_pre_hook(input_hook(index, item)))
        for run_original, run_pruned in sources:
            image['index'] = count
            targets.clear()
            positions.clear()
            for run in (run_original, run_pruned):
                try:
                    run()
                except _Stop:
                    pass
            if len(targets) != len(items):
                raise RuntimeError('A refit item was not reached in the forward pass')
            count += 1
            if progress is not None:
                progress(count)
    if not count:
        raise ValueError('refit_consumers needs at least one image')
    return count


def _refit_sequential(pruned, original, data, paths, options, cache_mib, progress, report):
    """The ``group`` schedule: one item at a time, re-running only its segment from cached inputs."""
    grid, ridge_mode, keep_if_worse, max_positions, seed, check_every = options
    segments = encoder_segments(original)
    where = {path: _segment_of(segments, path) for path in paths}
    count = len(data) if hasattr(data, '__len__') else sum(1 for _ in data)
    sizes = _frontier_bytes(original, segments, next(iter(data)))
    budget = cache_mib * 2 ** 20
    start = next((k for k in range(len(segments)) if budget and max(sizes[k:]) * 2 * count <= budget), None)
    report.update(cache_mib=cache_mib, cache_from=segments[start] if start is not None else None)
    done = 0

    def fit(item, sources):
        nonlocal done
        images = _accumulate(pruned, original, sources, [item], max_positions, seed, check_every,
                             lambda n: progress(done, len(paths), n) if progress else None)
        report['items'][item.path] = _fit(item, grid, ridge_mode, keep_if_worse, done)
        report['images'] = images
        done += 1
        report['passes'] = done

    late = [path for path in paths if start is not None and where[path] >= start]
    for path in paths:
        if path not in late:
            fit(_Item(pruned, original, path), _full_sources(pruned, original, data))
    if not late:
        return
    states = []
    for record in data:  # Both models up to the first cached boundary, with every earlier refit applied.
        x = record['x'] if isinstance(record, dict) else record
        pair = [{'x': x, 'feats': {}}, {'x': x, 'feats': {}}]
        for k in range(start):
            pair = [run_segment(model, segments[k], state) for model, state in zip((original, pruned), pair)]
        states.append(pair)
    last = max(where[path] for path in late)
    for k in range(start, last + 1):
        for path in (p for p in late if where[p] == k):
            sources = (((lambda s=pair[0]: run_segment(original, segments[k], s)),
                        (lambda s=pair[1]: run_segment(pruned, segments[k], s))) for pair in states)
            fit(_Item(pruned, original, path), sources)
        if k < last:  # In place, so at most one image holds both its old and its new pair.
            for index, pair in enumerate(states):
                states[index] = [run_segment(model, segments[k], state) for model, state in zip((original, pruned), pair)]


def encoder_segments(model):
    """Sequential segments of the image encoder, as module paths, in execution order.

    Each backbone op (``image_encoder.backbone.stages.S.op_list.J``), the neck input merge
    (``image_encoder.neck.input_ops``), each neck middle op and the neck output with the final norm
    (``image_encoder.neck.output_ops``). ``run_segment`` runs one of them.
    """
    encoder = model.image_encoder
    segments = [f'image_encoder.backbone.stages.{s}.op_list.{j}'
                for s, stage in enumerate(encoder.backbone.stages) for j in range(len(stage.op_list))]
    segments.append('image_encoder.neck.input_ops')
    segments += [f'image_encoder.neck.middle.op_list.{j}' for j in range(len(encoder.neck.middle.op_list))]
    segments.append('image_encoder.neck.output_ops')
    return segments


def run_segment(model, segment, state):
    """Advance ``state = {'x': tensor, 'feats': {stage outputs the neck needs}}`` through a segment."""
    encoder = model.image_encoder
    neck = encoder.neck
    x, feats = state['x'], state['feats']
    if segment == 'image_encoder.neck.input_ops':
        merged = [op(feats[key]) for key, op in zip(neck.input_keys, neck.input_ops)]
        if neck.merge == 'add':
            x = list_sum(merged)
        elif neck.merge == 'cat':
            x = torch.concat(merged, dim=1)
        else:
            raise NotImplementedError(neck.merge)
        if neck.post_input is not None:
            x = neck.post_input(x)
        return {'x': x, 'feats': {}}
    if segment == 'image_encoder.neck.output_ops':
        outputs = {key: op(x) for key, op in zip(neck.output_keys, neck.output_ops)}
        return {'x': encoder.norm(outputs['sam_encoder']), 'feats': {}}
    x = model.get_submodule(segment)(x)
    feats = dict(feats)
    if segment.startswith('image_encoder.backbone.stages.'):
        stage, op = (int(part) for part in segment.split('.')[3::2])
        key = f'stage{stage}'
        if op == len(encoder.backbone.stages[stage].op_list) - 1 and key in neck.input_keys:
            feats[key] = x
    return {'x': x, 'feats': feats}


def _segment_of(segments, path):
    for index, segment in enumerate(segments):
        if path == segment or path.startswith(segment + '.'):
            return index
    raise ValueError(f'{path} is not inside an encoder segment')


def _frontier_bytes(model, segments, record):
    """Bytes of the cached state entering each segment, for one image and one model."""
    x = record['x'] if isinstance(record, dict) else record
    state, sizes = {'x': x, 'feats': {}}, []
    with torch.no_grad():
        for segment in segments:
            tensors = {id(t): t for t in (state['x'], *state['feats'].values())}
            sizes.append(sum(t.numel() * t.element_size() for t in tensors.values()))
            state = run_segment(model, segment, state)
    return sizes


def _seed(seed, index, path):
    value = (seed * 1_000_003 + index) * 1_000_033
    for char in path:
        value = (value * 131 + ord(char)) % (2 ** 61 - 1)
    return value


# Linear replacement

def fit_linear_replacements(pruned, original, data, units=None, **options):
    """Fit every ``LinearUnit`` (or the listed ones) so ``x + conv(x)`` matches the original unit."""
    if units is None:
        units = list(surgery.current_spec(pruned).get('replaced', {}))
    return refit_consumers(pruned, original, data, units, **options)


# BatchNorm recalibration

def recalibrate_bn(model, data, n=None, *, batch_size=4, progress=None):
    """Re-estimate encoder BatchNorm statistics on ``n`` images; see the module docstring.

    ``data`` is a CalibrationSet, records or tensors. Returns ``{'images', 'layers', 'batch_size'}``.
    """
    from models.efficientvit_sam_l0.pruned.calibration import batches
    norms = [m for m in model.image_encoder.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    momenta = [m.momentum for m in norms]
    images = 0
    try:
        model.eval()
        for norm in norms:
            norm.reset_running_stats()
            norm.momentum = None
            norm.train()
        with torch.no_grad():
            for batch in batches(data, n, batch_size):
                model.image_encoder(batch)
                images += batch.shape[0]
                if progress is not None:
                    progress(images, n)
    finally:
        for norm, momentum in zip(norms, momenta):
            norm.momentum = momentum
        model.eval()
    if not images:
        raise ValueError('recalibrate_bn needs at least one image')
    return {'images': images, 'layers': len(norms), 'batch_size': batch_size}


# Mean-shift correction

def mean_shift(pruned, original, data, n=None, *, progress=None):
    """Put back the mean contribution of every dropped hidden channel and head; weights are untouched.

    Slicing a hidden group (or LiteMLA heads) removes each dropped channel's input to the consumer
    conv, including its mean, and L0's GELU activations have large positive means. For every pruned
    hidden group and LiteMLA, this averages the ORIGINAL model's consumer input per channel over all
    positions of ``n`` calibration images (each image weighted equally) and adds the dropped
    channels' mean contribution ``shift = sum_k W[:, dropped, k] @ mean[dropped]`` back as a constant:
    into the consumer conv's bias if it has one, else into its following BatchNorm's running mean
    (``BN(y + s) == BN'(y)`` with ``running_mean' = running_mean - s``, exact in eval mode). For a 3x3
    consumer (the stage-0 ResBlock's ``conv2``) the kernel taps are summed, which ignores zero padding
    at the image border. Nothing else changes: no weight matrix, no variance, no shape, so the model
    runs exactly as fast. Removed or replaced units get no correction (their residual output has no
    single consumer to absorb it).

    Returns ``{'images', 'groups': {path: {'kind', 'dropped', 'shift_norm', 'output_mean_norm', 'placed'}},
    'skipped_units': [...]}``.
    """
    paths = [p for p in pruned_items(pruned, original)
             if not isinstance(pruned.get_submodule(p), surgery.LinearUnit)]
    consumers = {}
    for path in paths:
        module = original.get_submodule(path)
        consumers[path] = module.proj if isinstance(module, LiteMLA) else surgery.hidden_parts(module)[1]
    sums = {p: torch.zeros(c.conv.in_channels, dtype=torch.float64) for p, c in consumers.items()}

    def hook_for(path):
        def hook(module, inputs):
            sums[path].add_(inputs[0].detach().double().mean(dim=(0, 2, 3)) * inputs[0].shape[0])
            return None  # Never replace the input.
        return hook

    images = 0
    with evaluating(original), hooked() as handles, torch.no_grad():
        for path, consumer in consumers.items():
            handles.append(consumer.register_forward_pre_hook(hook_for(path)))
        for record in data:
            x = record['x'] if isinstance(record, dict) else record
            original.image_encoder(x)
            images += x.shape[0]
            if progress is not None:
                progress(images, n)
            if n is not None and images >= n:
                break
    if paths and not images:
        raise ValueError('mean_shift needs at least one image')
    report = {'images': images, 'groups': {},
              'skipped_units': list(surgery.current_spec(pruned).get('removed', []))}
    for path in paths:
        module_now, module_then = pruned.get_submodule(path), original.get_submodule(path)
        if isinstance(module_now, LiteMLA):
            kind = 'heads'
            kept = set(surgery.kept_indices(pruned, path))
            dropped_heads = [h for h in range(surgery.num_heads(module_then)) if h not in kept]
            dropped = surgery.head_proj_channels(module_then, dropped_heads)
            layer = module_now.proj
        else:
            kind = 'hidden'
            kept = set(surgery.kept_indices(pruned, path))
            dropped = [c for c in range(surgery.hidden_width(module_then)) if c not in kept]
            layer = surgery.hidden_parts(module_now)[1]
        mean = sums[path] / images
        weight = consumers[path].conv.weight.detach().double().sum(dim=(2, 3))  # out x in (original numbering)
        shift = weight[:, dropped] @ mean[dropped] if dropped else torch.zeros(weight.shape[0], dtype=torch.float64)
        conv, norm = layer.conv, layer.norm
        with torch.no_grad():
            if conv.bias is not None:
                conv.bias.add_(shift.to(conv.bias))
                placed = 'bias'
            elif isinstance(norm, nn.BatchNorm2d) and norm.running_mean is not None:
                norm.running_mean.sub_(shift.to(norm.running_mean))
                placed = 'bn_running_mean'
            elif norm is None:
                conv.bias = nn.Parameter(shift.to(conv.weight), requires_grad=conv.weight.requires_grad)
                placed = 'added_bias'
            else:
                raise NotImplementedError(f'{path}: cannot place a shift before a {type(norm).__name__}')
        report['groups'][path] = {'kind': kind, 'dropped': len(dropped), 'shift_norm': float(shift.norm()),
                                  'output_mean_norm': float((weight @ mean).norm()), 'placed': placed}
    return report

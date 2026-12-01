"""Width, head and unit allocation from importance scores, with an analytic MAC model.

MAC model (``mac_costs``). One forward pass of the image encoder at 512x512 records every
convolution's output size, so costs follow the real strides and resolutions. A convolution costs
``out_h * out_w * out_channels * (in_channels / groups) * kh * kw`` MACs and LiteMLA's two
attention matmuls cost ``2 * (d + 1) * d * n`` (linear path, ``n > d``) or ``2 * d * n^2``
(quadratic path) per head and scale, the same operators and counting rule as fvcore's convolution
and matmul handles (normalization, activations and resizing are not counted). The cost of
one hidden channel is its output row in every producer (expansion conv, depthwise conv) plus its
input column in the consumer; the cost of one head is its qkv rows, its rows in every aggregation
branch, its attention matmuls in every scale and its ``proj`` columns. Costs depend only on a
block's outer widths, which pruning never changes, so they stay valid while groups shrink.

Allocation:

* ``uniform_widths``: every scoped group keeps ``round_width(width * keep)`` channels.
* ``global_allocation``: scores are divided by their group mean (``normalize='mean'``, default),
  channels are removed in blocks of ``round_to`` from the lowest normalized-score-per-MAC block
  first, never below ``max(min_width, ceil_to(width * (1 - max_prune)))``, until the scoped hidden
  MACs fall to ``keep`` of their original value (``measure='macs'``, default) or the scoped channel
  count does (``measure='channels'``), or the encoder total reaches ``target_macs``. The greedy
  stops at the first step that meets the target, so it overshoots by less than one block.
  Mean normalization gives every group an average score of 1, so between groups only the cost
  per channel is left (it spans about 143x in L0): with ``cost_power=1`` the most expensive groups
  go to their floor first whatever the scores say (``info['floor_groups']``). ``normalize='sum'``
  (each channel's share of its group) leaves the groups' total MACs, about 5x apart, as the
  between-group term; ``normalize='none'`` compares raw scores, for criteria in common units
  (Taylor, ablation); ``cost_power < 1`` weakens the cost term.
* ``top_indices``: within a group the highest-scoring channels are kept (ties to the lower index).
* ``head_allocation``: each LiteMLA keeps its ``round(heads * keep)`` best heads (at least one).
* ``choose_units``: the ``count`` units with the lowest score, or the lowest score per MAC.

Scopes: ``all``, ``backbone``, ``neck``, ``stage0`` .. ``stage4``, ``stage4_local`` (the four
stage-4 local MBConvs, as hidden groups or as units), ``stage4_context`` (the LiteMLAs, as head
groups or as units), ``entries`` (stride-2 stage entries),
``bodies`` (backbone groups that are not entries), or a list of paths and scope names (union).
"""
import heapq
import math
import re

import torch
from torch import nn

from efficientvit.models.nn.ops import LiteMLA
from models.efficientvit_sam_l0.pruned import surgery

SCOPES = ('all', 'backbone', 'neck', 'stage0', 'stage1', 'stage2', 'stage3', 'stage4', 'stage4_local',
          'stage4_context', 'entries', 'bodies')
MEASURES = ('macs', 'channels')
NORMALIZATIONS = ('mean', 'sum', 'none')
_ENTRY = re.compile(r'^image_encoder\.backbone\.stages\.\d+\.op_list\.0\.main$')
_LOCAL = re.compile(r'^image_encoder\.backbone\.stages\.4\.op_list\.\d+\.local_module(\.main)?$')
_CONTEXT = re.compile(r'^image_encoder\.backbone\.stages\.4\.op_list\.\d+\.context_module(\.main)?$')


# Scopes

def _matches(path, name):
    if name == 'all':
        return True
    if name == 'backbone':
        return path.startswith('image_encoder.backbone.')
    if name == 'neck':
        return path.startswith('image_encoder.neck.')
    if re.fullmatch(r'stage\d', name):
        return path.startswith(f'image_encoder.backbone.stages.{name[5:]}.')
    if name == 'stage4_local':
        return bool(_LOCAL.match(path))
    if name == 'stage4_context':
        return bool(_CONTEXT.match(path))
    if name == 'entries':
        return bool(_ENTRY.match(path))
    if name == 'bodies':
        return path.startswith('image_encoder.backbone.') and not _ENTRY.match(path)
    raise ValueError(f'Unknown scope {name!r}; choose from {SCOPES} or list module paths')


def scope_groups(paths, scope='all', *, allow_empty=False):
    """The ``paths`` (in their order) selected by ``scope``; listed paths must exist.

    A scope that selects nothing (for example ``'neck'`` for head groups) raises ValueError unless
    ``allow_empty``.
    """
    paths = list(paths)
    names = [scope] if isinstance(scope, str) else list(scope)
    if not names:
        raise ValueError('An explicit scope list must not be empty')
    selected = set()
    for name in names:
        if not isinstance(name, str):
            raise ValueError(f'Scope entries must be strings, not {name!r}')
        if name.startswith('image_encoder.'):
            if name not in paths:
                raise ValueError(f'Scope path {name} is not an available group')
            selected.add(name)
        else:
            selected.update(path for path in paths if _matches(path, name))
    if not selected and not allow_empty:
        raise ValueError(f'Scope {scope!r} selects none of the {len(paths)} available groups')
    return [path for path in paths if path in selected]


# MAC model

def _attention_macs(mla, hw):
    d, n = mla.dim, hw
    per_scale = 2 * (d + 1) * d * n if n > d else 2 * d * n * n
    return per_scale * (1 + len(mla.aggreg))


def mac_costs(model, image_size=512):
    """Analytic encoder MACs of ``model`` at its current widths (see the module docstring).

    Returns ``{'total', 'fixed', 'hidden': {path: MACs per channel}, 'heads': {path: MACs per head},
    'units': {path: MACs}, 'widths': {path: width}, 'head_counts': {path: heads}, 'image_size'}``.
    ``fixed`` is the part no hidden channel or head accounts for.
    """
    encoder = model.image_encoder
    convs = [m for m in encoder.modules() if isinstance(m, nn.Conv2d)]
    mlas = [m for m in encoder.modules() if isinstance(m, LiteMLA)]
    out_hw, mla_hw = {}, {}
    handles = [conv.register_forward_hook(lambda m, a, out: out_hw.__setitem__(m, out.shape[-2] * out.shape[-1]))
               for conv in convs]
    handles += [mla.proj.register_forward_pre_hook(
        lambda m, a, mla=mla: mla_hw.__setitem__(mla, a[0].shape[-2] * a[0].shape[-1])) for mla in mlas]
    sample = next(model.parameters())
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            encoder(torch.zeros(1, 3, image_size, image_size, dtype=sample.dtype, device=sample.device))
    finally:
        model.train(was_training)
        for handle in handles:
            handle.remove()

    def kernel(conv):
        return conv.kernel_size[0] * conv.kernel_size[1]

    def conv_macs(conv):
        return out_hw[conv] * conv.out_channels * (conv.in_channels // conv.groups) * kernel(conv)

    def row_macs(conv):  # One output channel.
        return out_hw[conv] * (conv.in_channels // conv.groups) * kernel(conv)

    def col_macs(conv):  # One input channel of a dense convolution.
        if conv.groups != 1:
            raise NotImplementedError('Column cost of a grouped convolution')
        return out_hw[conv] * conv.out_channels * kernel(conv)

    total = sum(conv_macs(conv) for conv in convs) + sum(_attention_macs(m, mla_hw[m]) * surgery.num_heads(m)
                                                         for m in mlas)
    groups = surgery.enumerate_groups(model)
    hidden, heads, units = {}, {}, {}
    for path in groups['hidden']:
        producers, consumer = surgery.hidden_parts(model.get_submodule(path))
        hidden[path] = sum(row_macs(layer.conv) for layer in producers) + col_macs(consumer.conv)
    for path in groups['heads']:
        mla = model.get_submodule(path)
        width = 3 * mla.dim
        cost = width * row_macs(mla.qkv.conv)
        cost += sum(width * row_macs(conv) for branch in mla.aggreg for conv in branch)
        cost += _attention_macs(mla, mla_hw[mla])
        cost += (1 + len(mla.aggreg)) * mla.dim * col_macs(mla.proj.conv)
        heads[path] = cost
    for path in groups['units']:
        unit = model.get_submodule(path)
        units[path] = (sum(conv_macs(m) for m in unit.modules() if isinstance(m, nn.Conv2d))
                       + sum(_attention_macs(m, mla_hw[m]) * surgery.num_heads(m)
                             for m in unit.modules() if isinstance(m, LiteMLA)))
    fixed = (total - sum(groups['hidden'][p] * c for p, c in hidden.items())
             - sum(groups['heads'][p] * c for p, c in heads.items()))
    return {'total': int(total), 'fixed': int(fixed), 'hidden': hidden, 'heads': heads, 'units': units,
            'widths': dict(groups['hidden']), 'head_counts': dict(groups['heads']), 'image_size': image_size}


# Hidden widths

def _lower_bound(width, max_prune, round_to, min_width):
    if not 0 <= max_prune < 1:
        raise ValueError('max_prune must lie in [0, 1)')
    floor = math.ceil(width * (1 - max_prune) / round_to - 1e-9) * round_to
    return min(width, max(min_width, floor))


def uniform_widths(groups, keep, *, round_to=16, min_width=16):
    """``{path: min(width, round_width(width * keep))}`` for ``groups = {path: width}``."""
    if not 0 < keep <= 1:
        raise ValueError('keep must lie in (0, 1]')
    return {path: min(width, surgery.round_width(width * keep, round_to, min_width))
            for path, width in groups.items()}


def global_allocation(groups, scores, costs, *, keep=None, target_macs=None, total_macs=None,
                      measure='macs', max_prune=0.75, round_to=16, min_width=16, normalize='mean',
                      cost_power=1.0):
    """MAC-aware greedy widths (see the module docstring). Returns ``(widths, info)``.

    ``groups``: ``{path: width}``; ``scores``: ``{path: per-channel scores}``; ``costs``:
    ``{path: MACs per channel}``. Give ``keep`` (fraction of the scoped groups' MACs, or channels
    with ``measure='channels'``) or ``target_macs`` (encoder total, with ``total_macs`` the
    current total). ``normalize`` ('mean', 'sum' or 'none') scales each group's scores before
    they are compared; a block's priority is its mean normalized score divided by
    ``cost ** cost_power`` (``cost`` is 1 with ``measure='channels'``). Raises ValueError if the
    constraints cannot reach the target. ``info['floor_groups']`` lists the groups that ended at
    their lower bound and ``info['untouched_groups']`` those left at full width.
    """
    if (keep is None) == (target_macs is None):
        raise ValueError('Give exactly one of keep and target_macs')
    if measure not in MEASURES:
        raise ValueError(f'measure must be one of {MEASURES}')
    if normalize not in NORMALIZATIONS:
        raise ValueError(f'normalize must be one of {NORMALIZATIONS}')
    if isinstance(cost_power, bool) or not isinstance(cost_power, (int, float)) or not 0 <= cost_power <= 1:
        raise ValueError('cost_power must be a number in [0, 1]')
    if target_macs is not None and (total_macs is None or measure != 'macs'):
        raise ValueError('target_macs needs total_macs and measure="macs"')
    weight = {p: (float(costs[p]) if measure == 'macs' else 1.0) for p in groups}
    priority_weight = {p: weight[p] ** cost_power for p in groups}
    scoped = sum(groups[p] * weight[p] for p in groups)
    if keep is not None:
        if not 0 < keep <= 1:
            raise ValueError('keep must lie in (0, 1]')
        need = scoped - keep * scoped
    else:
        need = total_macs - target_macs
    state, heap = {}, []
    for rank, (path, width) in enumerate(groups.items()):
        values = torch.as_tensor(scores[path], dtype=torch.float64).flatten()
        if len(values) != width:
            raise ValueError(f'{path}: {len(values)} scores for {width} channels')
        if normalize == 'none':
            normalized = values
        else:
            scale = float(values.mean() if normalize == 'mean' else values.sum())
            normalized = values / scale if scale > 0 else torch.full_like(values, 1.0 if normalize == 'mean'
                                                                          else 1.0 / max(1, width))
        ordered = sorted(normalized.tolist())
        state[path] = {'kept': width, 'ordered': ordered, 'rank': rank,
                       'lower': _lower_bound(width, max_prune, round_to, min_width)}
        _push(heap, path, state[path], priority_weight[path], round_to)
    removed = 0.0
    while removed < need - 1e-6 and heap:
        _, _, path, step = heapq.heappop(heap)
        entry = state[path]
        entry['kept'] -= step
        removed += step * weight[path]
        _push(heap, path, entry, priority_weight[path], round_to)
    widths = {path: entry['kept'] for path, entry in state.items()}
    reached = removed >= need - 1e-6
    info = {'measure': measure, 'normalize': normalize, 'cost_power': float(cost_power), 'scoped': scoped,
            'removed': removed, 'kept': scoped - removed, 'need': need, 'reached': reached,
            'keep_fraction': (scoped - removed) / scoped if scoped else 1.0,
            'channels_kept_fraction': sum(widths.values()) / max(1, sum(groups.values())),
            'max_block': max((round_to * weight[p] for p in groups), default=0.0),
            'floor_groups': [p for p, e in state.items() if e['kept'] == e['lower'] < groups[p]],
            'untouched_groups': [p for p in groups if widths[p] == groups[p]]}
    if target_macs is not None:
        info['total_after'] = total_macs - removed
    if not reached:
        raise ValueError(f'Global allocation cannot reach the target: removed {removed:.4g} of {need:.4g} '
                         f'within max_prune={max_prune} and min_width={min_width}')
    return widths, info


def _push(heap, path, entry, weight, round_to):
    kept, width = entry['kept'], len(entry['ordered'])
    step = kept % round_to or round_to
    if kept - step < entry['lower']:
        return
    start = width - kept
    block = entry['ordered'][start:start + step]
    priority = (sum(block) / len(block)) / weight
    heapq.heappush(heap, (priority, entry['rank'], path, step))


def top_indices(scores, count):
    """Sorted indices of the ``count`` highest scores (ties keep the lower index)."""
    values = torch.as_tensor(scores, dtype=torch.float64).flatten().tolist()
    if not 1 <= count <= len(values):
        raise ValueError(f'count {count} is outside [1, {len(values)}]')
    order = sorted(range(len(values)), key=lambda index: (-values[index], index))
    return sorted(order[:count])


def head_allocation(head_counts, scores, keep):
    """``{LiteMLA path: kept head indices}``: the ``round(heads * keep)`` best heads, at least one."""
    if not 0 < keep <= 1:
        raise ValueError('keep must lie in (0, 1]')
    result = {}
    for path, count in head_counts.items():
        kept = max(1, min(count, int(math.floor(count * keep + 0.5))))
        result[path] = top_indices(scores[path], kept)
    return result


def choose_units(scores, count, costs=None):
    """The ``count`` units with the lowest score (or score per MAC with ``costs``), in path order.

    With ``costs`` a negative score (removing the unit helps, as ``task_delta`` can say) ranks by
    ``score * cost``, so every negative score comes first and, among them, a larger benefit or a
    larger saving ranks earlier; dividing a negative score by the cost would invert that.
    """
    paths = list(scores)
    if not 0 <= count <= len(paths):
        raise ValueError(f'count {count} is outside [0, {len(paths)}]')

    def key(item):
        rank, path = item
        value = float(torch.as_tensor(scores[path]))
        if costs is not None:
            cost = float(costs[path])
            value = value * cost if value < 0 else value / cost
        return (value, rank)

    chosen = {path for _, path in sorted(enumerate(paths), key=key)[:count]}
    return [path for path in paths if path in chosen]

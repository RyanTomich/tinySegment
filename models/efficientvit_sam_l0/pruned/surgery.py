"""Structural pruning of the EfficientViT-SAM L0 image encoder.

Groups are named by dotted module paths from the ``EfficientViTSam`` root:

* hidden group: an ``MBConv``, ``FusedMBConv`` or ``ResBlock``. Its hidden channels are the
  outputs of the expansion layer(s) and the input channels of the final convolution.
* head group: a ``LiteMLA``. Head ``h`` owns qkv channels ``[3*d*h, 3*d*h + 3*d)``.
* removable unit: a ``ResidualBlock`` with an identity shortcut, replaced by ``IdentityLayer``, or
  by ``LinearUnit`` (``x + conv1x1(x)``) when the spec lists it under the optional ``replaced``.

Every operation edits the model in place and records the result in the model's pruning spec
(``current_spec(model)``) in the original, unpruned channel and head numbering, so a fresh
``build_l0_architecture()`` plus ``apply_spec`` and a strict ``load_state_dict`` reproduces a
saved pruned model exactly. See README.md in this package for the API contract.
"""
import json
import math
import operator
import os
from pathlib import Path
import tempfile

import torch
from torch import nn

from efficientvit.models.nn.ops import (
    ConvLayer, FusedMBConv, IdentityLayer, LiteMLA, MBConv, ResBlock, ResidualBlock)

__all__ = [
    'FORMAT', 'NORM_EPS', 'REPLACEMENTS', 'LinearUnit', 'apply_spec', 'build_l0_architecture',
    'current_spec', 'empty_spec', 'enumerate_groups', 'head_proj_channels', 'head_qkv_channels',
    'hidden_parts', 'hidden_width', 'is_unit', 'kept_indices', 'normalize_spec', 'num_heads',
    'path_key', 'prune_heads', 'prune_hidden', 'remove_unit', 'replace_unit', 'round_width',
    'save_pruned', 'spec_json', 'unit_channels',
]

FORMAT = 'tinysegment-pruned-efficientvit-sam-l0/v1'
NORM_EPS = 1e-6
SPEC_ATTRIBUTE = '_pruning_spec'
HIDDEN_TYPES = (MBConv, FusedMBConv, ResBlock)
_KINDS = ('hidden', 'heads')
REPLACEMENTS = ('conv1x1',)


class LinearUnit(nn.Module):
    """Linear stand-in for a removed unit: ``x + conv(x)`` with a biased 1x1 convolution.

    Created with zero weights (so it starts as the identity, like a plain removal); the recovery
    step fits ``conv`` by least squares so that ``x + conv(x)`` approximates the original unit.
    """

    def __init__(self, channels, *, device=None, dtype=None):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 1, bias=True, device=device, dtype=dtype)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.bias.zero_()

    def forward(self, x):
        return x + self.conv(x)


# Architecture

def build_l0_architecture():
    """Return a randomly initialized EfficientViT-SAM L0 in eval mode.

    Mirrors ``create_efficientvit_sam_model('efficientvit-sam-l0', pretrained=False)``:
    ``efficientvit_sam_l0()`` followed by ``set_norm_eps(model, 1e-6)``.
    """
    from efficientvit.models.efficientvit.sam import efficientvit_sam_l0
    from efficientvit.models.nn.norm import set_norm_eps
    model = efficientvit_sam_l0()
    set_norm_eps(model, NORM_EPS)
    setattr(model, SPEC_ATTRIBUTE, empty_spec())
    return model.eval()


def hidden_parts(block):
    """Return ``(producers, consumer)`` ConvLayers of a hidden group.

    Hidden channel ``j`` is output channel ``j`` of every producer (in order) and input
    channel ``j`` of the consumer, so ``consumer`` sees the hidden activation as its input.
    """
    if isinstance(block, MBConv):
        return [block.inverted_conv, block.depth_conv], block.point_conv
    if isinstance(block, FusedMBConv):
        return [block.spatial_conv], block.point_conv
    if isinstance(block, ResBlock):
        return [block.conv1], block.conv2
    raise TypeError(f'{type(block).__name__} is not an MBConv, FusedMBConv or ResBlock')


def hidden_width(block):
    return hidden_parts(block)[1].conv.in_channels


def num_heads(mla):
    if not isinstance(mla, LiteMLA):
        raise TypeError(f'{type(mla).__name__} is not a LiteMLA')
    return mla.qkv.conv.out_channels // (3 * mla.dim)


def head_qkv_channels(mla, heads):
    """qkv (and aggregation) channels owned by ``heads``, current positions, in head order."""
    d = mla.dim
    return [c for h in heads for c in range(3 * d * h, 3 * d * (h + 1))]


def head_proj_channels(mla, heads):
    """``proj`` input channels carrying the attention output of ``heads`` for every scale."""
    count, d = num_heads(mla), mla.dim
    return [c for scale in range(1 + len(mla.aggreg)) for h in heads
            for c in range(d * (scale * count + h), d * (scale * count + h + 1))]


def is_unit(module):
    """True for a ResidualBlock with an identity shortcut, which remove_unit can drop."""
    return (isinstance(module, ResidualBlock) and module.main is not None
            and isinstance(module.shortcut, IdentityLayer))


def unit_channels(unit):
    """Channel count of a unit (input = output channels, since its shortcut is the identity)."""
    if not is_unit(unit):
        raise ValueError(f'{type(unit).__name__} is not a ResidualBlock with an identity shortcut')
    for module in unit.main.modules():
        if isinstance(module, nn.Conv2d):
            return module.in_channels
    raise ValueError('The unit has no convolution to read its width from')


def enumerate_groups(model):
    """Return the prunable groups of an unpruned or pruned model at their current sizes.

    ``{'hidden': {path: hidden width}, 'heads': {path: head count}, 'units': [unit paths]}``,
    each in module order. Units already removed, and groups inside them, are absent.
    """
    hidden, heads, units = {}, {}, []
    for path, module in model.named_modules():
        if isinstance(module, HIDDEN_TYPES):
            hidden[path] = hidden_width(module)
        elif isinstance(module, LiteMLA):
            heads[path] = num_heads(module)
        elif is_unit(module):
            units.append(path)
    return {'hidden': hidden, 'heads': heads, 'units': units}


# Spec bookkeeping

def empty_spec():
    return {'format': FORMAT, 'removed': [], 'hidden': {}, 'heads': {}}


def path_key(path):
    """Sort key that orders module paths numerically (``op_list.10`` after ``op_list.9``)."""
    return tuple((0, int(part), '') if part.isdigit() else (1, 0, part) for part in path.split('.'))


def normalize_spec(spec):
    """Validate a spec and return a canonical copy (sorted paths and indices, format set).

    The optional ``replaced`` entry maps removed unit paths to a replacement kind (``conv1x1``).
    It is kept only when non-empty, so specs without replacements keep their original form.
    """
    if not isinstance(spec, dict):
        raise ValueError('A pruning spec must be a dict')
    unknown = set(spec) - {'format', 'removed', 'replaced', *_KINDS}
    if unknown:
        raise ValueError(f'Unknown pruning spec keys: {sorted(unknown)}')
    if spec.get('format', FORMAT) != FORMAT:
        raise ValueError(f'Unsupported pruning spec format {spec.get("format")!r}; expected {FORMAT}')
    removed = spec.get('removed', [])
    if not isinstance(removed, (list, tuple)) or not all(isinstance(p, str) and p for p in removed):
        raise ValueError('Spec "removed" must be a list of module paths')
    if len(set(removed)) != len(removed):
        raise ValueError('Spec "removed" lists a unit more than once')
    result = {'format': FORMAT, 'removed': sorted(removed, key=path_key)}
    for kind in _KINDS:
        groups = spec.get(kind, {})
        if not isinstance(groups, dict) or not all(isinstance(p, str) and p for p in groups):
            raise ValueError(f'Spec "{kind}" must map module paths to index lists')
        result[kind] = {path: _indices(groups[path], None, f'{kind} entry {path}')
                        for path in sorted(groups, key=path_key)}
    replaced = spec.get('replaced', {})
    if not isinstance(replaced, dict) or not all(isinstance(p, str) and p for p in replaced):
        raise ValueError('Spec "replaced" must map removed unit paths to a replacement kind')
    bad = {path: kind for path, kind in replaced.items() if kind not in REPLACEMENTS}
    if bad:
        raise ValueError(f'Unknown unit replacements {bad}; supported: {list(REPLACEMENTS)}')
    stray = [path for path in replaced if path not in result['removed']]
    if stray:
        raise ValueError(f'Spec "replaced" lists units that are not removed: {stray}')
    if replaced:
        result['replaced'] = {path: replaced[path] for path in sorted(replaced, key=path_key)}
    return result


def current_spec(model):
    """Return a canonical copy of the model's pruning spec (empty for an untouched model)."""
    spec = getattr(model, SPEC_ATTRIBUTE, None)
    return normalize_spec(spec if spec is not None else empty_spec())


def kept_indices(model, path):
    """Original indices still kept by a hidden group or LiteMLA, in current channel order."""
    module = _module(model, path)
    if isinstance(module, LiteMLA):
        return _recorded(current_spec(model), 'heads', path, num_heads(module))
    return _recorded(current_spec(model), 'hidden', path, hidden_width(module))


def spec_json(spec):
    """Serialize a spec as JSON with one line per group."""
    spec = normalize_spec(spec)

    def block(items, opening, closing):
        if not items:
            return opening + closing
        return opening + '\n' + ',\n'.join(f'    {item}' for item in items) + '\n  ' + closing

    removed = block([json.dumps(path) for path in spec['removed']], '[', ']')
    groups = {kind: block([f'{json.dumps(p)}: {json.dumps(v)}' for p, v in spec[kind].items()], '{', '}')
              for kind in (*_KINDS, 'replaced') if kind in spec}
    replaced = f'  "replaced": {groups["replaced"]},\n' if 'replaced' in groups else ''
    return ('{\n'
            f'  "format": {json.dumps(spec["format"])},\n'
            f'  "removed": {removed},\n'
            f'{replaced}'
            f'  "hidden": {groups["hidden"]},\n'
            f'  "heads": {groups["heads"]}\n'
            '}\n')


def _store(model, spec):
    setattr(model, SPEC_ATTRIBUTE, normalize_spec(spec))


def _indices(values, width, what):
    if values is None or isinstance(values, (str, bytes)):
        raise ValueError(f'{what}: expected a sequence of integer indices')
    if hasattr(values, 'tolist'):
        values = values.tolist()
    try:
        values = list(values)
        result = [operator.index(value) for value in values]
    except TypeError as exc:
        raise ValueError(f'{what}: indices must be integers') from exc
    if any(isinstance(value, bool) for value in values):
        raise ValueError(f'{what}: indices must be integers, not booleans')
    if not result:
        raise ValueError(f'{what}: keep at least one index')
    if len(set(result)) != len(result):
        raise ValueError(f'{what}: duplicate indices')
    if min(result) < 0 or (width is not None and max(result) >= width):
        raise ValueError(f'{what}: indices must lie in [0, {width if width is not None else "inf"})')
    return sorted(result)


def _local_positions(values, kept, original, what):
    if not original:
        return _indices(values, len(kept), what)
    position = {index: local for local, index in enumerate(kept)}
    wanted = _indices(values, None, what)
    missing = [index for index in wanted if index not in position]
    if missing:
        raise ValueError(f'{what}: original indices {missing[:8]} are not present in the model')
    return [position[index] for index in wanted]


def _recorded(spec, kind, path, width):
    kept = spec[kind].get(path)
    if kept is None:
        return list(range(width))
    if len(kept) != width:
        raise RuntimeError(f'Pruning spec is out of sync with {path}: {len(kept)} recorded, {width} present')
    return kept


# Module access and rebuilding

def _module(model, path):
    try:
        return model.get_submodule(path)
    except AttributeError as exc:
        raise ValueError(f'No module at {path!r}') from exc


def _replace(model, path, module):
    parent_path, _, name = path.rpartition('.')
    parent = _module(model, parent_path) if parent_path else model
    if name not in parent._modules:
        raise ValueError(f'No module at {path!r}')
    parent.add_module(name, module)


def _assign(new, value, old):
    with torch.no_grad():
        new.copy_(value)
    new.requires_grad_(old.requires_grad)


def _check_whole_groups(index, size):
    if size == 1:
        return
    if len(index) % size:
        raise ValueError(f'Channel selection must cover whole groups of {size}')
    for start in range(0, len(index), size):
        chunk = index[start:start + size]
        if chunk[0] % size or chunk != list(range(chunk[0], chunk[0] + size)):
            raise ValueError(f'Channel selection must cover whole groups of {size}')


def _rebuilt_conv(conv, *, out_index=None, in_index=None):
    """Return a new Conv2d keeping ``out_index`` outputs and/or ``in_index`` inputs.

    Dense convolutions slice rows and columns independently. Grouped convolutions with equal
    input and output channels (depthwise, or LiteMLA's per-head 1x1 mixing) keep whole groups:
    output channel ``c`` belongs to the group that reads the same input channels, so slicing the
    output rows also slices the inputs and the group count shrinks accordingly.
    """
    weight, bias = conv.weight, conv.bias
    in_channels, groups = conv.in_channels, conv.groups
    device = weight.device
    if groups == 1:
        if out_index is not None:
            rows = torch.as_tensor(out_index, dtype=torch.long, device=device)
            weight = weight[rows]
            bias = None if bias is None else bias[rows]
        if in_index is not None:
            weight = weight[:, torch.as_tensor(in_index, dtype=torch.long, device=device)]
            in_channels = len(in_index)
    else:
        if in_index is not None or out_index is None or conv.in_channels != conv.out_channels:
            raise NotImplementedError('Only grouped convolutions with matching input and output '
                                      'channels can be sliced, and only by output channel')
        _check_whole_groups(list(out_index), conv.out_channels // groups)
        rows = torch.as_tensor(out_index, dtype=torch.long, device=device)
        weight = weight[rows]
        bias = None if bias is None else bias[rows]
        in_channels = len(out_index)
        groups = len(out_index) // (conv.out_channels // conv.groups)
    new = nn.Conv2d(in_channels, weight.shape[0], conv.kernel_size, stride=conv.stride,
                    padding=conv.padding, dilation=conv.dilation, groups=groups, bias=bias is not None,
                    padding_mode=conv.padding_mode, device=device, dtype=weight.dtype)
    _assign(new.weight, weight, conv.weight)
    if bias is not None:
        _assign(new.bias, bias, conv.bias)
    return new.train(conv.training)


def _rebuilt_norm(norm, index):
    if type(norm) is not nn.BatchNorm2d:
        raise NotImplementedError(f'Cannot slice a {type(norm).__name__} normalization')
    sample = norm.weight if norm.weight is not None else norm.running_mean
    factory = {} if sample is None else {'device': sample.device, 'dtype': sample.dtype}
    new = nn.BatchNorm2d(len(index), eps=norm.eps, momentum=norm.momentum, affine=norm.affine,
                         track_running_stats=norm.track_running_stats, **factory)
    rows = torch.as_tensor(index, dtype=torch.long, device=factory.get('device', 'cpu'))
    if norm.affine:
        _assign(new.weight, norm.weight[rows], norm.weight)
        _assign(new.bias, norm.bias[rows], norm.bias)
    if norm.running_mean is not None:
        new.running_mean.copy_(norm.running_mean[rows])
        new.running_var.copy_(norm.running_var[rows])
    if norm.num_batches_tracked is not None:
        new.num_batches_tracked.copy_(norm.num_batches_tracked)
    return new.train(norm.training)


def _slice_layer_out(layer, index):
    if not isinstance(layer, ConvLayer):
        raise TypeError(f'Expected a ConvLayer, found {type(layer).__name__}')
    layer.conv = _rebuilt_conv(layer.conv, out_index=index)
    if layer.norm is not None:
        layer.norm = _rebuilt_norm(layer.norm, index)


def _slice_layer_in(layer, index):
    if not isinstance(layer, ConvLayer):
        raise TypeError(f'Expected a ConvLayer, found {type(layer).__name__}')
    layer.conv = _rebuilt_conv(layer.conv, in_index=index)


# Pruning operations

def prune_hidden(model, path, keep_idx, *, original=False):
    """Keep only ``keep_idx`` hidden channels of the MBConv, FusedMBConv or ResBlock at ``path``.

    ``keep_idx`` are current channel positions, or original (unpruned) channel numbers with
    ``original=True``. They are sorted before slicing. Returns ``model``.
    """
    block = _module(model, path)
    producers, consumer = hidden_parts(block)
    spec = current_spec(model)
    kept = _recorded(spec, 'hidden', path, consumer.conv.in_channels)
    local = _local_positions(keep_idx, kept, original, f'hidden channels of {path}')
    with torch.no_grad():
        for layer in producers:
            _slice_layer_out(layer, local)
        _slice_layer_in(consumer, local)
    spec['hidden'][path] = [kept[i] for i in local]
    _store(model, spec)
    return model


def prune_heads(model, path, keep_heads, *, original=False):
    """Keep only ``keep_heads`` attention heads of the LiteMLA at ``path``.

    Slices qkv output rows, every aggregation branch (depthwise and per-head grouped 1x1) and the
    matching ``proj`` input columns of every scale. ``keep_heads`` are current head positions, or
    original head numbers with ``original=True``. Returns ``model``.
    """
    mla = _module(model, path)
    count = num_heads(mla)
    if mla.qkv.conv.out_channels != 3 * mla.dim * count:
        raise ValueError(f'{path}: qkv width is not a whole number of heads')
    if mla.proj.conv.in_channels != (1 + len(mla.aggreg)) * mla.dim * count:
        raise ValueError(f'{path}: proj input does not match {count} heads')
    spec = current_spec(model)
    kept = _recorded(spec, 'heads', path, count)
    local = _local_positions(keep_heads, kept, original, f'heads of {path}')
    qkv_index, proj_index = head_qkv_channels(mla, local), head_proj_channels(mla, local)
    with torch.no_grad():
        _slice_layer_out(mla.qkv, qkv_index)
        for branch in mla.aggreg:
            for position, conv in enumerate(branch):
                branch[position] = _rebuilt_conv(conv, out_index=qkv_index)
        _slice_layer_in(mla.proj, proj_index)
    spec['heads'][path] = [kept[i] for i in local]
    _store(model, spec)
    return model


def remove_unit(model, path):
    """Replace the identity-residual unit at ``path`` with IdentityLayer. Returns ``model``.

    Any hidden or head entries recorded inside the unit are dropped from the spec.
    """
    unit = _module(model, path)
    if not is_unit(unit):
        raise ValueError(f'{path} is not a ResidualBlock with an identity shortcut (already removed?)')
    spec = current_spec(model)
    _replace(model, path, IdentityLayer().train(unit.training))
    prefix = path + '.'
    spec['removed'].append(path)
    for kind in _KINDS:
        spec[kind] = {p: v for p, v in spec[kind].items() if not p.startswith(prefix)}
    _store(model, spec)
    return model


def replace_unit(model, path, kind='conv1x1', *, channels=None):
    """Remove the unit at ``path`` and put a zero-initialized ``LinearUnit`` in its place.

    The spec records the unit under ``removed`` and ``replaced[path] = kind``. A unit that was
    already removed (an ``IdentityLayer``) can be replaced too when ``channels`` gives its width.
    Returns ``model``.
    """
    if kind not in REPLACEMENTS:
        raise ValueError(f'Unknown unit replacement {kind!r}; supported: {list(REPLACEMENTS)}')
    module = _module(model, path)
    spec = current_spec(model)
    if path in spec.get('replaced', {}):
        raise ValueError(f'{path} is already replaced')
    if is_unit(module):
        width = unit_channels(module)
        if channels is not None and channels != width:
            raise ValueError(f'{path} has {width} channels, not {channels}')
        sample = next(module.parameters())
        training = module.training
        remove_unit(model, path)
        spec = current_spec(model)
    elif isinstance(module, IdentityLayer) and path in spec['removed']:
        if channels is None:
            raise ValueError(f'{path} was removed already; pass channels to replace it')
        width, training = int(channels), module.training
        sample = next(model.parameters())
    else:
        raise ValueError(f'{path} is neither a unit nor a removed unit')
    replacement = LinearUnit(width, device=sample.device, dtype=sample.dtype).train(training)
    _replace(model, path, replacement)
    spec.setdefault('replaced', {})[path] = kind
    _store(model, spec)
    return model


def apply_spec(model, spec):
    """Prune ``model`` until its spec equals ``spec``: removed (or replaced) units, hidden, heads.

    ``model`` is usually a fresh ``build_l0_architecture()``; a partly pruned model also works as
    long as ``spec`` only prunes further. Units listed under ``replaced`` get a ``LinearUnit``
    whose weights come from the state dict. Returns ``model``.
    """
    target = normalize_spec(spec)
    current = current_spec(model)
    removed = set(target['removed'])
    replaced, current_replaced = target.get('replaced', {}), current.get('replaced', {})

    def inside_removed(path):
        return any(path.startswith(unit + '.') for unit in removed)

    restored = [unit for unit in current['removed'] if unit not in removed]
    if restored:
        raise ValueError(f'Cannot restore removed units {restored}')
    unreplaced = [unit for unit in current_replaced if replaced.get(unit) != current_replaced[unit]]
    if unreplaced:
        raise ValueError(f'Cannot undo unit replacements {unreplaced}')
    late = [unit for unit in replaced if unit in current['removed'] and unit not in current_replaced]
    if late:
        raise ValueError(f'Units {late} were removed without a replacement; apply the spec to a fresh model')
    for kind in _KINDS:
        nested = [path for path in target[kind] if inside_removed(path)]
        if nested:
            raise ValueError(f'Spec {kind} entries lie inside removed units: {nested}')
        unpruned = [path for path in current[kind] if path not in target[kind] and not inside_removed(path)]
        if unpruned:
            raise ValueError(f'Cannot restore pruned {kind} groups {unpruned}')
    for unit in target['removed']:
        if unit not in current['removed']:
            if unit in replaced:
                replace_unit(model, unit, replaced[unit])
            else:
                remove_unit(model, unit)
    for path, kept in target['hidden'].items():
        if current['hidden'].get(path) != kept:
            prune_hidden(model, path, kept, original=True)
    for path, kept in target['heads'].items():
        if current['heads'].get(path) != kept:
            prune_heads(model, path, kept, original=True)
    return model


def round_width(width, multiple=16, minimum=16):
    """Round a channel count to the nearest multiple of ``multiple`` (ties up), at least ``minimum``.

    Callers clamp the result to the group's current width.
    """
    if multiple < 1 or minimum < 1:
        raise ValueError('multiple and minimum must be positive')
    return max(int(minimum), int(math.floor(width / multiple + 0.5)) * int(multiple))


# Saving

def save_pruned(model, path, meta=None, *, sidecars=True):
    """Save ``{'format', 'spec', 'state_dict', 'meta'}`` to ``path`` for ``load_pruned_model``.

    The file loads with ``torch.load(weights_only=True)``. ``meta`` must be a JSON-serializable
    dict. With ``sidecars``, also writes ``spec.json`` and ``build.json`` (format, model file
    name, sha256, parameter count, meta) beside ``path``. Returns the path.
    """
    from models.storage import MANIFEST, baseline_roots, same_file, sha256
    path = Path(path).expanduser()
    if any(same_file(path, root / MANIFEST['segmenter']['file']) for root in baseline_roots()):
        raise ValueError(f'Refusing to overwrite the original segmenter checkpoint: {path}')
    try:
        meta = json.loads(json.dumps({} if meta is None else meta))
    except (TypeError, ValueError) as exc:
        raise ValueError(f'meta must be JSON-serializable: {exc}') from exc
    if not isinstance(meta, dict):
        raise ValueError('meta must be a dict')
    spec = current_spec(model)
    state_dict = {name: tensor.detach().to('cpu', copy=True) for name, tensor in model.state_dict().items()}
    payload = {'format': FORMAT, 'spec': spec, 'state_dict': state_dict, 'meta': meta}
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(path, lambda stream: torch.save(payload, stream))
    if sidecars:
        _atomic_write(path.parent / 'spec.json', lambda stream: stream.write(spec_json(spec)), text=True)
        build = {'format': FORMAT, 'model': path.name, 'sha256': sha256(path),
                 'parameters': sum(p.numel() for p in model.parameters()), 'meta': meta}
        _atomic_write(path.parent / 'build.json',
                      lambda stream: stream.write(json.dumps(build, indent=2) + '\n'), text=True)
    return path


def _atomic_write(path, write, *, text=False):
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
    try:
        options = {'mode': 'w', 'encoding': 'utf-8', 'newline': '\n'} if text else {'mode': 'wb'}
        with os.fdopen(descriptor, **options) as stream:
            write(stream)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise

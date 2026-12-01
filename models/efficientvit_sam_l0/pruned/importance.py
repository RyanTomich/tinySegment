"""Importance scores for hidden channels, attention heads and removable units of the L0 encoder.

All scores are computed on the model as it is (normally the unpruned baseline, so current and
original indices coincide), in eval mode, from ``CalibrationSet`` records. Larger is more important
for every criterion. Results are plain dicts ``{path: tensor}``: one score per hidden channel, one
per head, and a 0-d tensor per unit. ``to_json``/``from_json`` convert them to and from lists.

Hidden channels (the activation ``a`` entering the group's consumer conv, see
``surgery.hidden_parts``):

* ``act_norm`` (structured Wanda): ``||a_j||_2`` over all calibration positions times
  ``||W_consumer[:, j]||_2``; for a 1x1 consumer this is the root energy of the output change when
  channel j is dropped.
* ``act_centered``: the same with ``a_j`` centered on its calibration mean. A dropped channel's mean
  is absorbed by the refit intercept, so this is the energy the least-squares refit cannot restore
  by the bias alone (L0's stage-4 hidden activations are nearly constant over positions, so the two
  rank channels very differently there).
* ``taylor`` (first order, Molchanov et al.): ``sum over images (sum over positions a_j * dL/da_j)^2``
  for the task loss ``L`` below, with gradients flowing through the frozen decoder.
* ``taylor_centered``: the same with ``a_j`` replaced by ``a_j - mean_j``, the calibration mean over
  the Taylor images: the first-order loss change when the recovery keeps the channel's mean (the
  refit intercept, or the BN recalibration of the consumer's norm). Computed in the same pass from
  ``sum_i S_i^2 - 2 mean sum_i S_i G_i + mean^2 sum_i G_i^2`` with ``S_i = sum_pos a_j g_j`` and
  ``G_i = sum_pos g_j``.
* ``l1``: ``sum |W_consumer[:, j]|`` (data-free baseline).

Heads (LiteMLA): ``taylor`` puts a gate (ones, requires_grad) on each head's attention output
before ``proj`` (all scales) and scores ``E_images |dL/dgate_h|`` (Michel et al.); ``ablation``
zeroes one head at a time and scores the normalized embedding MSE against the unpruned output,
reusing the cached input of the head's EfficientViT block, with heads batched.

Units: ``block_influence`` is ``1 - mean cosine(input, output)`` of the unit's channel vectors over
positions and images; ``ablation`` removes the unit alone and reports the normalized embedding MSE
(``nmse``), the task loss (``task``) and its increase (``task_delta``), re-running only the unit's
stage onward from cached stage outputs (optionally with BatchNorm recalibration first, which needs
full passes).

Task loss: ``20 * BCE + dice`` between the single-mask (token 0, ``multimask_output=False``) low-res
logits of the image's boxes and the low-res ground-truth target, over the valid (unpadded) cells,
averaged over boxes. One ``score_pass`` collects every hook-based criterion at once.

The loss has no upper bound, so with ``taylor_loss='task'`` the few boxes the baseline gets
confidently wrong (against the annotation) dominate the Taylor gradients and, after squaring, the
scores. ``taylor_loss='relative'`` differentiates ``mean_b L_b / stopgrad(L_b)`` instead, whose
gradient is that of ``mean_b log L_b``: every box counts by its relative loss change. Reported losses
stay the plain task loss.
"""
import contextlib
import copy
import re

import torch
import torch.nn.functional as F
from torch import nn

from efficientvit.models.nn.ops import IdentityLayer, LiteMLA
from models.efficientvit_sam_l0.pruned import surgery

HIDDEN_CRITERIA = ('act_norm', 'act_centered', 'taylor', 'taylor_centered', 'l1')
PASS_HIDDEN = ('act_norm', 'act_centered', 'taylor', 'taylor_centered')  # Collected by score_pass.
HEAD_CRITERIA = ('taylor', 'ablation')
UNIT_CRITERIA = ('block_influence', 'ablation')
UNIT_METRICS = ('nmse', 'task', 'task_delta')
TAYLOR_LOSSES = ('task', 'relative')
BCE_WEIGHT = 20.0
RELATIVE_FLOOR = 1e-6  # Smallest box loss a 'relative' Taylor objective divides by.
_STAGE = re.compile(r'^image_encoder\.backbone\.stages\.(\d+)\.op_list\.(\d+)(?:\.|$)')


# Objective

def mask_logits(model, embedding, boxes):
    """Single-mask (token 0) low-res logits (B, 1, 256, 256) for boxes in the 1024 prompt frame."""
    sparse, dense = model.prompt_encoder(points=None, boxes=boxes, masks=None)
    logits, _ = model.mask_decoder(image_embeddings=embedding, image_pe=model.prompt_encoder.get_dense_pe(),
                                   sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                   multimask_output=False)
    return logits


def task_loss(logits, target, valid=None, *, reduce=True):
    """``20 * BCE + dice`` per box over valid cells; the mean over boxes unless ``reduce=False``."""
    if valid is None:
        valid = torch.ones_like(target[:1])
    valid = valid.to(logits.dtype).expand_as(logits)
    cells = valid.sum(dim=(1, 2, 3)).clamp_min(1)
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction='none') * valid).sum(dim=(1, 2, 3)) / cells
    probability = torch.sigmoid(logits) * valid
    truth = target * valid
    dice = 1 - (2 * (probability * truth).sum(dim=(1, 2, 3)) + 1) / (
        probability.sum(dim=(1, 2, 3)) + truth.sum(dim=(1, 2, 3)) + 1)
    loss = BCE_WEIGHT * bce + dice
    return loss.mean() if reduce else loss


def record_loss(model, embedding, record, *, reduce=True):
    return task_loss(mask_logits(model, embedding, record['boxes']), record['target'], record['valid'],
                     reduce=reduce)


def embedding_nmse(candidate, reference):
    """Per-sample ``||candidate - reference||^2 / ||reference||^2`` (reference broadcasts)."""
    reference = reference.expand_as(candidate)
    error = (candidate - reference).double().pow(2).flatten(1).sum(1)
    return error / reference.double().pow(2).flatten(1).sum(1).clamp_min(1e-30)


# Helpers

@contextlib.contextmanager
def evaluating(model):
    was_training = model.training
    model.eval()
    try:
        yield model
    finally:
        model.train(was_training)


@contextlib.contextmanager
def frozen(model):
    """Parameters stop requiring grad (activation gradients only); flags are restored after."""
    flags = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in flags:
        p.requires_grad_(False)
    try:
        yield model
    finally:
        for p, flag in flags:
            p.requires_grad_(flag)


@contextlib.contextmanager
def hooked():
    handles = []
    try:
        yield handles
    finally:
        for handle in handles:
            handle.remove()


@contextlib.contextmanager
def swapped(model, path, module):
    """Temporarily replace the module at ``path`` (for example with ``IdentityLayer()``)."""
    parent_path, _, name = path.rpartition('.')
    parent = model.get_submodule(parent_path) if parent_path else model
    if name not in parent._modules:
        raise ValueError(f'No module at {path!r}')
    original = parent._modules[name]
    parent._modules[name] = module
    try:
        yield original
    finally:
        parent._modules[name] = original


def unit_stage(model, path):
    """Backbone stage index of a unit or group path, ``len(stages)`` for the neck."""
    match = _STAGE.match(path)
    if match:
        return int(match.group(1))
    if path.startswith('image_encoder.neck.'):
        return len(model.image_encoder.backbone.stages)
    raise ValueError(f'{path} is not inside the backbone stages or the neck')


def encode_from(encoder, feats, stage, op_index=0, x=None):
    """Encoder output from cached backbone outputs ``feats`` (``backbone(x)`` dict).

    Re-runs ``stages[stage].op_list[op_index:]`` from ``x`` (default: the cached input of that
    stage), every later stage, the neck and the final norm. ``stage == len(stages)`` runs the neck
    only. Cached features broadcast to the batch size of ``x``.
    """
    stages = encoder.backbone.stages
    out = dict(feats)
    if stage < len(stages):
        if x is None:
            if op_index:
                raise ValueError('Pass x when starting inside a stage')
            x = feats['input'] if stage == 0 else feats[f'stage{stage - 1}']
        for op in stages[stage].op_list[op_index:]:
            x = op(x)
        out[f'stage{stage}'] = x
        for later in range(stage + 1, len(stages)):
            x = out[f'stage{later}'] = stages[later](x)
        out['stage_final'] = x
    batch = max(out[key].shape[0] for key in encoder.neck.input_keys)
    for key in encoder.neck.input_keys:
        if out[key].shape[0] != batch:
            out[key] = out[key].expand(batch, *out[key].shape[1:])
    return encoder.norm(encoder.neck(out)['sam_encoder'])


def _criteria(value, allowed, what):
    if value is None:
        return ()
    values = (value,) if isinstance(value, str) else tuple(value)
    unknown = [v for v in values if v not in allowed]
    if unknown:
        raise ValueError(f'Unknown {what} criteria {unknown}; choose from {allowed}')
    return values


def _head_index(mla):
    count, d = surgery.num_heads(mla), mla.dim
    return (torch.arange(mla.proj.conv.in_channels) // d) % count


# Scores

def l1_scores(model, groups=None):
    """``sum |W_consumer[:, j]|`` per hidden channel (data-free)."""
    groups = list(surgery.enumerate_groups(model)['hidden']) if groups is None else list(groups)
    scores = {}
    for path in groups:
        weight = surgery.hidden_parts(model.get_submodule(path))[1].conv.weight.detach()
        scores[path] = weight.abs().sum(dim=(0, 2, 3)).double().cpu()
    return scores


def score_pass(model, data, *, hidden=None, heads=None, units=None, hidden_groups=None, head_groups=None,
               unit_paths=None, taylor_loss='task', progress=None):
    """Collect hook-based scores in one pass over ``data`` (records with boxes when taylor is asked).

    ``hidden``: any of 'act_norm', 'act_centered', 'taylor', 'taylor_centered'; ``heads``:
    'taylor'; ``units``: 'block_influence'. ``taylor_loss``: 'task' (the task loss) or 'relative'
    (each box's loss divided by its own detached value, see the module docstring). In a gradient
    pass an image without boxes still runs a no-grad forward for the other criteria and adds
    nothing to the Taylor scores.
    Returns ``{'hidden': {criterion: {path: tensor}}, 'heads': {...}, 'units': {...}, 'images': n,
    'taylor_images': images with boxes used for Taylor, 'mean_loss': mean task loss or None}``.
    """
    hidden = _criteria(hidden, PASS_HIDDEN, 'hidden pass')
    heads = _criteria(heads, ('taylor',), 'head pass')
    units = _criteria(units, ('block_influence',), 'unit pass')
    if taylor_loss not in TAYLOR_LOSSES:
        raise ValueError(f'taylor_loss must be one of {TAYLOR_LOSSES}')
    groups = surgery.enumerate_groups(model)
    hidden_groups = list(groups['hidden']) if hidden_groups is None else list(hidden_groups)
    head_groups = list(groups['heads']) if head_groups is None else list(head_groups)
    unit_paths = list(groups['units']) if unit_paths is None else list(unit_paths)
    hidden_groups = hidden_groups if hidden else []
    head_groups = head_groups if heads else []
    unit_paths = unit_paths if units else []
    statistics = 'act_norm' in hidden or 'act_centered' in hidden
    hidden_taylor = 'taylor' in hidden or 'taylor_centered' in hidden
    centered_taylor = 'taylor_centered' in hidden
    gradient = hidden_taylor or 'taylor' in heads
    consumers = {p: surgery.hidden_parts(model.get_submodule(p))[1] for p in hidden_groups}
    mlas = {p: model.get_submodule(p) for p in head_groups}

    def zeros():
        return {p: torch.zeros(c.conv.in_channels, dtype=torch.float64) for p, c in consumers.items()}
    sumsq, sums, positions = zeros(), zeros(), {p: 0 for p in consumers}
    # Per channel, over images i, with S_i = sum_pos a * g and G_i = sum_pos g: sum S_i^2 (taylor),
    # sum S_i * G_i and sum G_i^2, plus the activation sums of those images (taylor_centered).
    taylor, cross, gsq, taylor_sums = zeros(), zeros(), zeros(), zeros()
    taylor_positions = {p: 0 for p in consumers}
    gate_abs = {p: torch.zeros(surgery.num_heads(m), dtype=torch.float64) for p, m in mlas.items()}
    cosine = {p: 0.0 for p in unit_paths}
    acts, gates = {}, {}
    images, graded_images, losses = 0, 0, []

    def capture(path):
        def hook(module, args):
            a = args[0]
            if statistics:
                values = a.detach().double()
                sumsq[path] += values.pow(2).sum(dim=(0, 2, 3)).cpu()
                sums[path] += values.sum(dim=(0, 2, 3)).cpu()
                positions[path] += values.shape[0] * values.shape[2] * values.shape[3]
            if hidden_taylor and a.requires_grad:
                acts[path] = a
        return hook

    def gate_hook(path, index):
        def hook(module, args):
            return (args[0] * gates[path][index].to(args[0].dtype).view(1, -1, 1, 1),)
        return hook

    def influence(path):
        def hook(module, args, output):
            x, y = args[0].detach(), output.detach()
            cos = F.cosine_similarity(x.flatten(2), y.flatten(2), dim=1, eps=1e-12)
            cosine[path] += float(cos.mean(dim=1).double().sum())
        return hook

    total = len(data) if hasattr(data, '__len__') else None
    with evaluating(model), frozen(model), hooked() as handles:
        for path, consumer in consumers.items():
            handles.append(consumer.register_forward_pre_hook(capture(path)))
        for path, mla in mlas.items():
            handles.append(mla.proj.register_forward_pre_hook(gate_hook(path, _head_index(mla))))
        for path in unit_paths:
            handles.append(model.get_submodule(path).register_forward_hook(influence(path)))
        for record in data:
            x = record['x'] if isinstance(record, dict) else record
            acts.clear()
            if gradient and len(record['boxes']):
                for path, mla in mlas.items():
                    gates[path] = torch.ones(surgery.num_heads(mla), requires_grad=True)
                x = x.clone().requires_grad_(True)
                with torch.enable_grad():
                    embedding = model.image_encoder(x)
                    per_box = record_loss(model, embedding, record, reduce=False)
                    loss = per_box.mean()
                    if taylor_loss == 'relative':
                        objective = (per_box / per_box.detach().clamp_min(RELATIVE_FLOOR)).mean()
                    else:
                        objective = loss
                    graded = hidden_groups if hidden_taylor else []
                    inputs = [acts[p] for p in graded] + [gates[p] for p in head_groups]
                    grads = torch.autograd.grad(objective, inputs, allow_unused=True)
                losses.append(float(loss.detach()))
                for path, grad in zip(graded, grads[:len(graded)]):
                    if grad is None:
                        continue
                    a, g = acts[path].detach().double(), grad.detach().double()
                    contribution = (a * g).sum(dim=(0, 2, 3)).cpu()
                    taylor[path] += contribution.pow(2)
                    if centered_taylor:
                        gradient_sum = g.sum(dim=(0, 2, 3)).cpu()
                        cross[path] += contribution * gradient_sum
                        gsq[path] += gradient_sum.pow(2)
                        taylor_sums[path] += a.sum(dim=(0, 2, 3)).cpu()
                        taylor_positions[path] += a.shape[0] * a.shape[2] * a.shape[3]
                for path, grad in zip(head_groups, grads[len(graded):]):
                    if grad is not None:
                        gate_abs[path] += grad.detach().double().abs().cpu()
                acts.clear()
                graded_images += x.shape[0]
            else:
                for path in mlas:
                    gates[path] = torch.ones(surgery.num_heads(mlas[path]))
                with torch.no_grad():
                    model.image_encoder(x)
            images += x.shape[0]
            if progress is not None:
                progress(images, total)
    if not images or (gradient and not graded_images):
        raise ValueError('score_pass saw no usable images' + (' with boxes' if images else ''))
    result = {'hidden': {}, 'heads': {}, 'units': {}, 'images': images,
              'taylor_images': graded_images if gradient else None,
              'mean_loss': sum(losses) / len(losses) if losses else None}
    column = {p: consumers[p].conv.weight.detach().double().pow(2).sum(dim=(0, 2, 3)).sqrt().cpu()
              for p in hidden_groups}
    if 'act_norm' in hidden:
        result['hidden']['act_norm'] = {p: sumsq[p].sqrt() * column[p] for p in hidden_groups}
    if 'act_centered' in hidden:
        result['hidden']['act_centered'] = {
            p: (sumsq[p] - sums[p].pow(2) / max(positions[p], 1)).clamp_min(0).sqrt() * column[p]
            for p in hidden_groups}
    if 'taylor' in hidden:
        result['hidden']['taylor'] = {p: taylor[p].clone() for p in hidden_groups}
    if centered_taylor:
        centered = {}
        for p in hidden_groups:  # sum_i (S_i - mean * G_i)^2, the mean over the Taylor images.
            mean = taylor_sums[p] / max(taylor_positions[p], 1)
            centered[p] = (taylor[p] - 2 * mean * cross[p] + mean.pow(2) * gsq[p]).clamp_min(0)
        result['hidden']['taylor_centered'] = centered
    if 'taylor' in heads:
        result['heads']['taylor'] = {p: gate_abs[p] / graded_images for p in head_groups}
    if 'block_influence' in units:
        result['units']['block_influence'] = {p: torch.tensor(1.0 - cosine[p] / images, dtype=torch.float64)
                                              for p in unit_paths}
    return result


def hidden_scores(model, data, criterion='act_norm', *, groups=None, taylor_loss='task', progress=None):
    """``{group path: per-channel scores}`` for any of ``HIDDEN_CRITERIA``."""
    _criteria(criterion, HIDDEN_CRITERIA, 'hidden')
    if criterion == 'l1':
        return l1_scores(model, groups)
    return score_pass(model, data, hidden=criterion, hidden_groups=groups, taylor_loss=taylor_loss,
                      progress=progress)['hidden'][criterion]


def head_scores(model, data, criterion='taylor', *, groups=None, taylor_loss='task', progress=None, chunk=16):
    """``{LiteMLA path: per-head scores}`` for 'taylor' or 'ablation'."""
    _criteria(criterion, HEAD_CRITERIA, 'head')
    if criterion == 'ablation':
        return head_ablation(model, data, groups, chunk=chunk, progress=progress)
    return score_pass(model, data, heads=criterion, head_groups=groups, taylor_loss=taylor_loss,
                      progress=progress)['heads'][criterion]


def unit_scores(model, data, criterion='block_influence', *, units=None, metric='nmse', bn_data=None,
                bn_images=0, bn_batch=4, progress=None):
    """``{unit path: 0-d score}`` for 'block_influence' or 'ablation' (``metric`` nmse/task/task_delta)."""
    _criteria(criterion, UNIT_CRITERIA, 'unit')
    if criterion == 'block_influence':
        return score_pass(model, data, units=criterion, unit_paths=units, progress=progress)['units'][criterion]
    if metric not in UNIT_METRICS:
        raise ValueError(f'Unknown unit ablation metric {metric!r}; choose from {UNIT_METRICS}')
    return unit_ablation(model, data, units, bn_data=bn_data, bn_images=bn_images, bn_batch=bn_batch,
                         progress=progress)[metric]


def head_ablation(model, data, groups=None, *, chunk=16, progress=None):
    """Mean normalized embedding MSE when each head alone is zeroed before ``proj``.

    The input of each head's EfficientViT block is cached from one unpruned forward per image and
    only that block onward (and the neck) is re-run, ``chunk`` heads per batch.
    """
    encoder = model.image_encoder
    groups = list(surgery.enumerate_groups(model)['heads']) if groups is None else list(groups)
    places = {}
    for path in groups:
        match = _STAGE.match(path)
        if not match:
            raise ValueError(f'Head group {path} is not inside a backbone stage')
        places[path] = (int(match.group(1)), int(match.group(2)))
    scores = {p: torch.zeros(surgery.num_heads(model.get_submodule(p)), dtype=torch.float64) for p in groups}
    blocks = sorted(set(places.values()))
    stages = encoder.backbone.stages
    images = 0
    total = len(data) if hasattr(data, '__len__') else None
    with evaluating(model), torch.no_grad():
        for record in data:
            x = record['x'] if isinstance(record, dict) else record
            cached = {}
            with hooked() as handles:
                for stage, op in blocks:
                    handles.append(stages[stage].op_list[op].register_forward_pre_hook(
                        lambda module, args, key=(stage, op): cached.__setitem__(key, args[0])))
                feats = encoder.backbone(x)
            reference = encoder.norm(encoder.neck(dict(feats))['sam_encoder'])
            for path in groups:
                mla = model.get_submodule(path)
                index, count = _head_index(mla), surgery.num_heads(mla)
                stage, op = places[path]
                for start in range(0, count, chunk):
                    heads = list(range(start, min(count, start + chunk)))
                    mask = torch.ones(len(heads), mla.proj.conv.in_channels, 1, 1, dtype=x.dtype)
                    for row, head in enumerate(heads):
                        mask[row, index == head] = 0
                    inputs = cached[(stage, op)].expand(len(heads), *cached[(stage, op)].shape[1:])
                    with hooked() as handles:
                        handles.append(mla.proj.register_forward_pre_hook(lambda module, args: (args[0] * mask,)))
                        output = encode_from(encoder, feats, stage, op, inputs)
                    scores[path][start:start + len(heads)] += embedding_nmse(output, reference).cpu()
            images += x.shape[0]
            if progress is not None:
                progress(images, total)
    if not images:
        raise ValueError('head_ablation saw no images')
    return {p: s / images for p, s in scores.items()}


def unit_ablation(model, data, units=None, *, bn_data=None, bn_images=0, bn_batch=4, progress=None):
    """Remove each unit alone; ``{'nmse', 'task', 'task_delta'}: {unit: 0-d tensor}`` plus base loss.

    Without BN recalibration only the unit's stage onward is re-run from the cached backbone
    outputs. With ``bn_images > 0`` each ablated copy is recalibrated on the first ``bn_images``
    of ``bn_data`` (batches of ``bn_batch``) first and run in full.
    """
    encoder = model.image_encoder
    units = list(surgery.enumerate_groups(model)['units']) if units is None else list(units)
    nmse = {u: 0.0 for u in units}
    task = {u: 0.0 for u in units}
    base_task, images, boxed = 0.0, 0, 0
    total = len(data) if hasattr(data, '__len__') else None
    if bn_images and bn_data is None:
        raise ValueError('bn_images needs bn_data')
    references = []
    with evaluating(model), torch.no_grad():
        for record in data:
            x = record['x']
            has_boxes = 'boxes' in record and len(record['boxes'])
            feats = encoder.backbone(x)
            reference = encoder.norm(encoder.neck(dict(feats))['sam_encoder'])
            if has_boxes:
                base_task += float(record_loss(model, reference, record))
                boxed += 1
            if bn_images:
                references.append(reference)  # Ablated copies run in full below.
            else:
                for unit in units:
                    with swapped(model, unit, IdentityLayer()):
                        output = encode_from(encoder, feats, unit_stage(model, unit))
                    nmse[unit] += float(embedding_nmse(output, reference).sum())
                    if has_boxes:
                        task[unit] += float(record_loss(model, output, record))
            images += x.shape[0]
            if progress is not None:
                progress(images, total)
    if not images:
        raise ValueError('unit_ablation saw no images')
    if bn_images:
        from models.efficientvit_sam_l0.pruned.reconstruct import recalibrate_bn
        for unit in units:
            clone = copy.deepcopy(model)
            surgery.remove_unit(clone, unit)
            recalibrate_bn(clone, bn_data, bn_images, batch_size=bn_batch)
            with torch.no_grad():
                for record, reference in zip(data, references):
                    output = clone.image_encoder(record['x'])
                    nmse[unit] += float(embedding_nmse(output, reference).sum())
                    if 'boxes' in record and len(record['boxes']):
                        task[unit] += float(record_loss(clone, output, record))
            del clone
    base = base_task / boxed if boxed else float('nan')
    as_tensor = lambda value: torch.tensor(value, dtype=torch.float64)
    return {'nmse': {u: as_tensor(nmse[u] / images) for u in units},
            'task': {u: as_tensor(task[u] / boxed if boxed else float('nan')) for u in units},
            'task_delta': {u: as_tensor((task[u] / boxed if boxed else float('nan')) - base) for u in units},
            'base_task': base, 'images': images}


# Serialization

def to_json(scores):
    """``{path: tensor}`` -> ``{path: list or float}``."""
    result = {}
    for path, value in scores.items():
        value = torch.as_tensor(value).detach().double().cpu()
        result[path] = float(value) if value.ndim == 0 else value.tolist()
    return result


def from_json(scores):
    return {path: torch.tensor(value, dtype=torch.float64) for path, value in scores.items()}

"""Structured (physical) channel pruning for the YOLO-World v2 small detector.

WHAT IS PRUNED
--------------
Only the *hidden* width of each Ultralytics ``Bottleneck`` block:

    x --cv1(Conv c1->c_)--> h --cv2(Conv c_->c2)--> y ;  out = x + y  (if shortcut)

``c_`` is private to the block: no residual add, concat, or other layer reads it.
So removing hidden channel ``i`` means exactly:
  * drop filter ``i`` of cv1.conv and entry ``i`` of cv1.bn, and
  * drop input slice ``i`` of cv2.conv.
Nothing else in the graph changes, which makes the surgery exactly checkable
(see tests/test_pruning_structured.py). Block inputs/outputs, residual adds, C2f
splits/concats, the detection head, the text-embedding dimension and the output
layout are all untouched.

WHAT IS NOT PRUNED (deliberately, for the first experiment)
-----------------------------------------------------------
C2f/SPPF boundary channels, neck concatenations, the detection head, text
projection / contrastive head. These need dependency-graph surgery.

The module is duck-typed (class name ``Bottleneck`` with ``cv1``/``cv2`` having
``.conv`` and ``.bn``), so it does not import Ultralytics and can be unit-tested
on toy models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import torch
from torch import nn

METHOD = "bottleneck_hidden_channels"
SCORES = ("l1", "bn_gamma", "l1_bn")


# ----------------------------------------------------------------------------
# Discovery
# ----------------------------------------------------------------------------
def _conv_bn(block):
    """Return (conv, bn) for an Ultralytics-style Conv wrapper, else None."""
    conv, bn = getattr(block, "conv", None), getattr(block, "bn", None)
    if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
        return conv, bn
    return None


def is_prunable(module: nn.Module) -> bool:
    if type(module).__name__ != "Bottleneck":
        return False
    cv1, cv2 = getattr(module, "cv1", None), getattr(module, "cv2", None)
    if cv1 is None or cv2 is None:
        return False
    a, b = _conv_bn(cv1), _conv_bn(cv2)
    if a is None or b is None:  # e.g. already fused (BN folded away)
        return False
    # groups must be 1 so input-slicing cv2 is a plain slice; hidden must match.
    return a[0].groups == 1 and b[0].groups == 1 and a[0].out_channels == b[0].in_channels


def find_bottlenecks(model: nn.Module, skip_regex: str | None = None) -> list[tuple[str, nn.Module]]:
    skip = re.compile(skip_regex) if skip_regex else None
    return [
        (name, m)
        for name, m in model.named_modules()
        if is_prunable(m) and not (skip and skip.search(name))
    ]


# ----------------------------------------------------------------------------
# Scoring and selection
# ----------------------------------------------------------------------------
@torch.no_grad()
def filter_scores(block, method: str = "l1_bn") -> torch.Tensor:
    """One importance score per hidden channel (higher = keep)."""
    conv, bn = _conv_bn(block.cv1)
    l1 = conv.weight.detach().float().abs().flatten(1).sum(1)
    gamma = bn.weight.detach().float().abs() if bn.affine else torch.ones_like(l1)
    if method == "l1":
        return l1
    if method == "bn_gamma":
        return gamma
    if method == "l1_bn":
        # Normalise L1 per layer so the product is not dominated by layer scale.
        return (l1 / l1.mean().clamp_min(1e-12)) * gamma
    raise ValueError(f"unknown score {method!r}; choose from {SCORES}")


def kept_width(channels: int, fraction: float, multiple: int, min_channels: int) -> int:
    """Channels to keep after removing ~`fraction`, rounded to a hardware-friendly multiple."""
    target = channels * (1.0 - fraction)
    k = int(round(target / multiple)) * multiple
    k = max(k, min(min_channels, channels))
    return min(k, channels)


def select_keep(scores: torch.Tensor, k: int) -> torch.Tensor:
    if k >= scores.numel():
        return torch.arange(scores.numel())
    # stable sort => deterministic ties; keep original channel order afterwards.
    order = torch.sort(scores, descending=True, stable=True).indices[:k]
    return torch.sort(order).values


# ----------------------------------------------------------------------------
# Surgery
# ----------------------------------------------------------------------------
def _new_conv(old: nn.Conv2d, out_idx: torch.Tensor | None, in_idx: torch.Tensor | None) -> nn.Conv2d:
    w = old.weight.data
    if out_idx is not None:
        w = w[out_idx]
    if in_idx is not None:
        w = w[:, in_idx]
    new = nn.Conv2d(
        w.shape[1], w.shape[0], old.kernel_size, old.stride, old.padding, old.dilation,
        groups=1, bias=old.bias is not None, padding_mode=old.padding_mode,
    ).to(device=old.weight.device, dtype=old.weight.dtype)
    new.weight.data.copy_(w)
    if old.bias is not None:
        new.bias.data.copy_(old.bias.data[out_idx] if out_idx is not None else old.bias.data)
    return new


def _new_bn(old: nn.BatchNorm2d, idx: torch.Tensor) -> nn.BatchNorm2d:
    new = nn.BatchNorm2d(
        len(idx), eps=old.eps, momentum=old.momentum, affine=old.affine,
        track_running_stats=old.track_running_stats,
    ).to(device=old.running_mean.device, dtype=old.running_mean.dtype)
    if old.affine:
        new.weight.data.copy_(old.weight.data[idx])
        new.bias.data.copy_(old.bias.data[idx])
    if old.track_running_stats:
        new.running_mean.copy_(old.running_mean[idx])
        new.running_var.copy_(old.running_var[idx])
        new.num_batches_tracked.copy_(old.num_batches_tracked)
    return new


@torch.no_grad()
def shrink_bottleneck(block, keep: torch.Tensor) -> None:
    """Physically keep only hidden channels `keep` (sorted LongTensor)."""
    was_training = block.training
    keep = keep.to(block.cv1.conv.weight.device)
    block.cv1.conv = _new_conv(block.cv1.conv, out_idx=keep, in_idx=None)
    block.cv1.bn = _new_bn(block.cv1.bn, keep)
    block.cv2.conv = _new_conv(block.cv2.conv, out_idx=None, in_idx=keep)
    # New nn modules default to training mode; restore the block's mode so BatchNorm
    # keeps using (and not updating) its running statistics in eval.
    block.train(was_training)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def prune_model(model: nn.Module, *, fraction: float, score: str = "l1_bn",
                multiple: int = 8, min_channels: int = 8,
                skip_regex: str | None = None) -> dict:
    """Prune `model` in place. Returns a report including per-layer widths."""
    if not 0.0 <= fraction < 1.0:
        raise ValueError("fraction must be in [0, 1)")
    model.eval()
    before = count_params(model)
    widths: dict[str, int] = {}
    layers = []
    for name, block in find_bottlenecks(model, skip_regex):
        old = block.cv1.conv.out_channels
        k = kept_width(old, fraction, multiple, min_channels)
        if k < old:
            shrink_bottleneck(block, select_keep(filter_scores(block, score), k))
        widths[name] = k
        layers.append({"module": name, "hidden_before": old, "hidden_after": k})
    after = count_params(model)
    return {
        "method": METHOD, "score": score, "fraction": fraction, "multiple": multiple,
        "min_channels": min_channels, "skip_regex": skip_regex,
        "eligible_blocks": len(layers), "params_before": before, "params_after": after,
        "param_reduction": 1.0 - after / before if before else 0.0,
        "widths": widths, "layers": layers,
    }


@torch.no_grad()
def apply_widths(model: nn.Module, widths: dict[str, int]) -> None:
    """Rebuild the reduced architecture from recorded widths (weights come later
    from ``load_state_dict``). Used by the loader so artifacts are
    ``config + state_dict`` rather than a pickled module."""
    blocks = dict(find_bottlenecks(model))
    missing = sorted(set(widths) - set(blocks))
    if missing:
        raise KeyError(f"artifact references blocks absent from this model: {missing[:5]}")
    for name, k in widths.items():
        block = blocks[name]
        if k > block.cv1.conv.out_channels:
            raise ValueError(f"{name}: recorded width {k} exceeds model width")
        if k < block.cv1.conv.out_channels:
            shrink_bottleneck(block, torch.arange(k))


# ----------------------------------------------------------------------------
# Artifact I/O
# ----------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_artifact(model: nn.Module, report: dict, out: Path, baseline_sha256: str | None) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "tinysegment-yolo-pruned-v1",
        "config": {k: report[k] for k in ("method", "score", "fraction", "multiple",
                                          "min_channels", "skip_regex", "widths")},
        "baseline_sha256": baseline_sha256,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out)  # atomic publish: no half-written artifact
    return out


def load_artifact(path: Path) -> dict:
    # weights_only=True: artifact holds only tensors + plain JSON-like config.
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "tinysegment-yolo-pruned-v1":
        raise ValueError(f"{path} is not a structured_channels_v1 artifact")
    return payload


def config_hash(report: dict) -> str:
    blob = json.dumps({k: report[k] for k in ("method", "score", "fraction", "multiple",
                                              "min_channels", "skip_regex", "widths")}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fraction", type=float, required=True, help="hidden channels to remove, e.g. 0.2")
    ap.add_argument("--score", choices=SCORES, default="l1_bn")
    ap.add_argument("--multiple", type=int, default=8)
    ap.add_argument("--min-channels", type=int, default=8)
    ap.add_argument("--skip-regex", default=None, help="skip block names matching this regex")
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--out", type=Path, required=True, help="artifact .pt to write")
    ap.add_argument("--report", type=Path, default=None, help="JSON report path (default: next to --out)")
    args = ap.parse_args(argv)

    # Imported lazily so the module is importable (and testable) without the baseline.
    from models.yolo_world_v2_small.baseline.loader import load_detector

    stage = load_detector(weights_dir=args.weights_dir, device="cpu")
    baseline_ckpt = Path(stage.checkpoint)
    base_sha = sha256_file(baseline_ckpt)
    if Path(args.out).resolve() == baseline_ckpt.resolve():
        sys.exit("refusing to overwrite the baseline checkpoint")

    report = prune_model(stage.model, fraction=args.fraction, score=args.score,
                         multiple=args.multiple, min_channels=args.min_channels,
                         skip_regex=args.skip_regex)
    # Finite check before saving: catches NaN/Inf from a bad surgery early.
    for k, v in stage.model.state_dict().items():
        if v.is_floating_point() and not torch.isfinite(v).all():
            sys.exit(f"non-finite values in {k} after pruning")
    art = save_artifact(stage.model, report, args.out, base_sha)
    report.update({
        "artifact": str(art), "artifact_sha256": sha256_file(art),
        "artifact_bytes": art.stat().st_size, "baseline_sha256": base_sha,
        "baseline_bytes": baseline_ckpt.stat().st_size, "config_hash": config_hash(report),
        "torch": torch.__version__,
    })
    rep_path = args.report or art.with_suffix(".report.json")
    rep_path.write_text(json.dumps(report, indent=2))
    print(f"eligible blocks: {report['eligible_blocks']}  "
          f"params {report['params_before']:,} -> {report['params_after']:,} "
          f"({100*report['param_reduction']:.1f}% fewer)\nartifact: {art}\nreport:   {rep_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
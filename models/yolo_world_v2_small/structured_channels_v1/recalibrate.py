"""Label-free recovery: re-estimate BatchNorm running statistics of a pruned detector.

Removing hidden channels shifts the activation statistics that later layers see, but the
saved BN running mean/var still describe the unpruned network. This script runs unlabeled
images through the pruned detector and replaces those statistics. No weights are trained.

How: BN layers are put in train mode (so each layer normalises with the pass's own
statistics, letting upstream corrections propagate), and a forward pre-hook accumulates
exact global sum / sum-of-squares over all images. The accumulated mean/var overwrite
the running stats at the end. BN layers whose name matches --exclude-regex (default `cv4`,
the contrastive head in Ultralytics' WorldDetect, from memory: check the printed list)
are left untouched.

Calibration images come from the SELECT split at --calib-offset (default 1000), so they do
not overlap the first --num-images evaluation images and never touch the test split.

  python -m models.yolo_world_v2_small.structured_channels_v1.recalibrate \
    --artifact models/yolo_world_v2_small/structured_channels_v1/artifacts/model_p10.pt \
    --out models/yolo_world_v2_small/structured_channels_v1/artifacts/model_p10_bnr.pt \
    --embeddings runs/yolo_pruning/sweep1/coco80.npz --coco-root data/coco
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from torch import nn

from models.yolo_world_v2_small.structured_channels_v1 import common
from models.yolo_world_v2_small.structured_channels_v1.prune import load_artifact, save_artifact, sha256_file


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--embeddings", type=Path, required=True)
    ap.add_argument("--coco-root", type=Path, required=True)
    ap.add_argument("--num-images", type=int, default=500)
    ap.add_argument("--calib-offset", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-regex", default="cv4")
    ap.add_argument("--weights-dir", default=None)
    args = ap.parse_args(argv)
    if args.out.resolve() == args.artifact.resolve():
        raise SystemExit("--out must differ from --artifact")

    ann = args.coco_root / "annotations" / "instances_val2017.json"
    img_dir = args.coco_root / "val2017"
    ids = common.select_image_ids(ann, args.num_images, args.seed, "select", img_dir, offset=args.calib_offset)
    if not ids:
        raise SystemExit("no calibration images found; lower --calib-offset")
    emb, labels = common.load_embeddings(args.embeddings)

    det = common.load_spec(str(args.artifact), args.weights_dir)
    skip = re.compile(args.exclude_regex) if args.exclude_regex else None
    bns = {n: m for n, m in det.model.named_modules()
           if isinstance(m, nn.BatchNorm2d) and not (skip and skip.search(n))}
    excluded = [n for n, m in det.model.named_modules()
                if isinstance(m, nn.BatchNorm2d) and n not in bns]
    print(f"recalibrating {len(bns)} BatchNorm layers; excluded {len(excluded)}: {excluded[:6]}")

    acc = {n: [torch.zeros(m.num_features, dtype=torch.float64),
               torch.zeros(m.num_features, dtype=torch.float64), 0, 0] for n, m in bns.items()}  # sum, sumsq, count, not_in_train_mode

    def make_hook(name):
        def hook(mod, inputs):
            x = inputs[0].detach().double()
            a = acc[name]
            a[0] += x.sum((0, 2, 3)); a[1] += (x * x).sum((0, 2, 3)); a[2] += x.numel() // x.shape[1]
            a[3] += int(not mod.training)
        return hook

    handles = [m.register_forward_pre_hook(make_hook(n)) for n, m in bns.items()]
    call = common.Caller(det, emb, labels, common.EVAL)
    with torch.no_grad():
        for k, iid in enumerate(ids):
            for m in bns.values():
                m.train()  # re-assert each image in case detect() resets eval mode
            call(common.load_rgb(img_dir / f"{iid:012d}.jpg"))
            if (k + 1) % 100 == 0:
                print(f"  {k + 1}/{len(ids)}", flush=True)
    for h in handles:
        h.remove()

    never = [n for n, a in acc.items() if a[2] == 0]
    not_train = [n for n, a in acc.items() if a[3] > 0]
    if never:
        print(f"WARNING: {len(never)} BN layers never ran (left unchanged): {never[:5]}")
    if not_train:
        print(f"WARNING: {len(not_train)} BN layers ran in eval mode at least once: {not_train[:5]}. "
              "detect() resets the mode, so their statistics were estimated with stale upstream stats.")

    max_rel = 0.0
    with torch.no_grad():
        for n, m in bns.items():
            s, q, cnt, _ = acc[n]
            if cnt < 2:
                continue
            mean = s / cnt
            var = ((q / cnt) - mean * mean).clamp_min(0) * cnt / (cnt - 1)
            old = m.running_var.detach().double()
            max_rel = max(max_rel, float(((var - old).abs() / (old.abs() + 1e-6)).max()))
            m.running_mean.copy_(mean.to(m.running_mean.dtype))
            m.running_var.copy_(var.to(m.running_var.dtype))
    for m in det.model.modules():
        m.eval()
    print(f"largest relative change in any running variance: {max_rel:.3f}")

    payload = load_artifact(args.artifact)
    for k, v in det.model.state_dict().items():
        if v.is_floating_point() and not torch.isfinite(v).all():
            raise SystemExit(f"non-finite values in {k}")
    out = save_artifact(det.model, payload["config"], args.out, payload.get("baseline_sha256"))
    rep = {"source_artifact": str(args.artifact), "source_sha256": sha256_file(args.artifact),
           "recalibrated_bn_layers": len(bns), "excluded": excluded, "never_ran": never,
           "ran_in_eval_mode": not_train, "calibration_images": len(ids),
           "calib_offset": args.calib_offset, "max_relative_var_change": max_rel,
           "output_sha256": sha256_file(out), "environment": common.environment()}
    out.with_suffix(".bnr_report.json").write_text(json.dumps(rep, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
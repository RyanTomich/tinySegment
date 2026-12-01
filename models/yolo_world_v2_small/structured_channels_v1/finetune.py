"""Distillation fine-tuning of a pruned detector (teacher = the unpruned baseline).

The student is trained to reproduce the teacher's decoded predictions (box coordinates and
per-class scores) on unlabeled images, using random subsets of the 80 COCO prompts each step.
No ground-truth labels are used.

v2 changes (after a first run with lr 1e-4 flattened the loss and destroyed AP):
  * HELD-OUT MONITOR: a few images are never trained on. Their distillation loss is measured
    BEFORE any update (step 0), every --monitor-every steps, and at the end. The saved
    artifact is the best-monitored state, so a run that does not help returns the starting
    model unchanged instead of a damaged one. (Monitor loss is a proxy for agreement with
    the teacher, not AP: always confirm with measure.py + evaluate.py.)
  * Learning-rate warmup + cosine decay; default lr 1e-5 (was 1e-4).
  * --scope blocks (default) trains only the pruned Bottleneck blocks; `all` trains everything
    except --freeze-regex.
  * Rebalanced loss defaults (the score term was ~4% of the gradient signal before).
  * Logs gradient norm and learning rate. BatchNorm stays in eval mode throughout.

Loss = w_pos*MSE(scores at teacher-confident anchors) + w_neg*MSE(scores elsewhere)
       + w_box*teacher-score-weighted L1 on boxes (normalised by image size). Weights are untuned:
read the printed terms and rebalance.

Training images: by default SELECT-split images at --train-offset (default 1500), disjoint from
the first 500 evaluation images and from the BN-recalibration images. ~900 images overfit
easily; for a serious run pass --images-dir with a few thousand unlabeled photos. Never use
test-split images.

  python -m models.yolo_world_v2_small.structured_channels_v1.finetune \
    --artifact .../artifacts/model_p10_bnr.pt --out .../artifacts/model_p10_ft.pt \
    --embeddings runs/yolo_pruning/sweep1/coco80.npz --coco-root data/coco
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from models.yolo_world_v2_small.structured_channels_v1 import common
from models.yolo_world_v2_small.structured_channels_v1.prune import (
    find_bottlenecks, load_artifact, save_artifact, sha256_file,
)


def decoded(out):
    """Ultralytics eval forward returns (decoded, raw) or just decoded: shape [1, 4+nc, A]."""
    return out[0] if isinstance(out, (tuple, list)) else out


def distill_loss(s, t, size, pos_thr, w_pos, w_neg, w_box):
    sb, sc = s[:, :4], s[:, 4:].permute(0, 2, 1)   # boxes [1,4,A], scores [1,A,nc]
    tb, tc = t[:, :4], t[:, 4:].permute(0, 2, 1)
    tmax = tc.max(2).values                        # [1,A] teacher's best class score per anchor
    pos = tmax > pos_thr
    zero = s.sum() * 0.0
    l_pos = F.mse_loss(sc[pos], tc[pos]) if pos.any() else zero
    l_neg = F.mse_loss(sc[~pos], tc[~pos]) if (~pos).any() else zero
    l_box = ((((sb - tb).abs().sum(1) / size) * tmax)[pos].sum() / tmax[pos].sum()) if pos.any() else zero
    total = w_pos * l_pos + w_neg * l_neg + w_box * l_box
    parts = {"pos": float(l_pos.detach()), "neg": float(l_neg.detach()), "box": float(l_box.detach()),
             "n_pos": int(pos.sum())}
    return total, parts


def load_img(path, flip=False):
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    return ImageOps.mirror(img) if flip else img


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--embeddings", type=Path, required=True)
    ap.add_argument("--coco-root", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, default=None)
    ap.add_argument("--train-offset", type=int, default=1500)
    ap.add_argument("--num-images", type=int, default=900)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8, help="images per optimizer step")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--scope", choices=["blocks", "all"], default="blocks")
    ap.add_argument("--min-prompts", type=int, default=8)
    ap.add_argument("--pos-thr", type=float, default=0.05)
    ap.add_argument("--w-pos", type=float, default=200.0)
    ap.add_argument("--w-neg", type=float, default=500.0)
    ap.add_argument("--w-box", type=float, default=2.0)
    ap.add_argument("--freeze-regex", default="cv4")
    ap.add_argument("--monitor-images", type=int, default=20)
    ap.add_argument("--monitor-every", type=int, default=25, help="optimizer steps between monitor checks")
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights-dir", default=None)
    args = ap.parse_args(argv)
    if args.out.resolve() == args.artifact.resolve():
        raise SystemExit("--out must differ from --artifact")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    if args.images_dir:
        paths = sorted(p for p in args.images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[: args.num_images]
    else:
        ann = args.coco_root / "annotations" / "instances_val2017.json"
        img_dir = args.coco_root / "val2017"
        ids = common.select_image_ids(ann, args.num_images, 0, "select", img_dir, offset=args.train_offset)
        paths = [img_dir / f"{i:012d}.jpg" for i in ids]
    n_mon = min(args.monitor_images, len(paths) // 5)
    if len(paths) - n_mon < args.accum:
        raise SystemExit("not enough training images")
    train_paths, mon_paths = paths[: len(paths) - n_mon], paths[len(paths) - n_mon:]
    emb, labels = common.load_embeddings(args.embeddings)
    emb_t = torch.as_tensor(emb, dtype=torch.float32)

    student = common.load_spec(str(args.artifact), args.weights_dir)
    teacher = common.load_spec("baseline", args.weights_dir)
    teacher.model.eval(); student.model.eval()
    for p in teacher.model.parameters():
        p.requires_grad_(False)

    # ---- which student parameters train -------------------------------------------------
    allowed = None
    if args.scope == "blocks":
        prefixes = tuple(n + "." for n, _ in find_bottlenecks(student.model))
        allowed = lambda n: n.startswith(prefixes)
    freeze = re.compile(args.freeze_regex) if args.freeze_regex else None
    params = []
    for n, p in student.model.named_parameters():
        train = (allowed is None or allowed(n)) and not (freeze and freeze.search(n))
        p.requires_grad_(train)
        if train:
            params.append(p)
    if not params:
        raise SystemExit("no trainable parameters selected")
    print(f"scope={args.scope}: {len(params)} trainable tensors, {sum(p.numel() for p in params):,} parameters; "
          f"{len(train_paths)} train + {len(mon_paths)} monitor images; {args.epochs} epochs")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total_steps = max(1, args.epochs * (len(train_paths) // args.accum))

    def lr_at(step):
        if step < args.warmup_steps:
            return args.lr * (step + 1) / args.warmup_steps
        prog = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))

    # ---- held-out monitor (fixed images, all prompts, no flip; teacher outputs cached) --------
    mon = []
    with torch.no_grad():
        for p in mon_paths:
            x = student.preprocess(load_img(p), 640)
            mon.append((x, decoded(teacher.forward(x, emb_t))))

    def run_monitor():
        student.model.eval()
        acc = {"loss": 0.0, "pos": 0.0, "neg": 0.0, "box": 0.0}
        with torch.no_grad():
            for x, t in mon:
                s = decoded(student.forward(x, emb_t))
                l, parts = distill_loss(s, t, float(x.shape[3]), args.pos_thr, args.w_pos, args.w_neg, args.w_box)
                acc["loss"] += float(l)
                for k in ("pos", "neg", "box"):
                    acc[k] += parts[k]
        return {k: round(v / max(1, len(mon)), 6) for k, v in acc.items()}

    init_mon = run_monitor()
    print(f"MONITOR at step 0 (before any update): {init_mon}", flush=True)
    best = {"loss": init_mon["loss"], "step": 0, "state": {k: v.clone() for k, v in student.model.state_dict().items()}}
    history = [{"step": 0, **init_mon}]

    log, run, t0, step, stop = [], {"loss": 0.0, "pos": 0.0, "neg": 0.0, "box": 0.0, "n": 0, "gn": 0.0, "gn_n": 0}, time.time(), 0, False
    for ep in range(args.epochs):
        order = train_paths[:]; rng.shuffle(order)
        for i, path in enumerate(order):
            student.model.eval()  # BN frozen; head keeps decoded eval outputs
            img = load_img(path, flip=rng.random() < 0.5)
            idx = sorted(rng.sample(range(emb_t.shape[1]), rng.randint(args.min_prompts, emb_t.shape[1])))
            feats = emb_t[:, idx]
            x = student.preprocess(img, 640)
            with torch.no_grad():
                t = decoded(teacher.forward(x, feats))
            s = decoded(student.forward(x, feats))
            loss, parts = distill_loss(s, t, float(x.shape[3]), args.pos_thr, args.w_pos, args.w_neg, args.w_box)
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at epoch {ep} image {i}; lower --lr")
            (loss / args.accum).backward()
            run["loss"] += float(loss.detach()); run["n"] += 1
            for k in ("pos", "neg", "box"):
                run[k] += parts[k]
            if (i + 1) % args.accum == 0:
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                gn = float(torch.nn.utils.clip_grad_norm_(params, 10.0))
                run["gn"] += gn; run["gn_n"] += 1
                opt.step(); opt.zero_grad(set_to_none=True); step += 1
                if step % args.log_every == 0:
                    n = run["n"]
                    rec = {"epoch": ep, "step": step, "elapsed_s": round(time.time() - t0, 1), "lr": lr_at(step),
                           "grad_norm": round(run["gn"] / max(1, run["gn_n"]), 4),
                           **{k: round(run[k] / n, 6) for k in ("loss", "pos", "neg", "box")}}
                    log.append(rec); print(rec, flush=True)
                    run = {"loss": 0.0, "pos": 0.0, "neg": 0.0, "box": 0.0, "n": 0, "gn": 0.0, "gn_n": 0}
                if step % args.monitor_every == 0:
                    m = run_monitor(); history.append({"step": step, **m})
                    flag = ""
                    if m["loss"] < best["loss"]:
                        best = {"loss": m["loss"], "step": step, "state": {k: v.clone() for k, v in student.model.state_dict().items()}}
                        flag = "  <- best so far"
                    print(f"MONITOR step {step}: {m}{flag}", flush=True)
            if args.max_minutes and (time.time() - t0) / 60 > args.max_minutes:
                print("time limit reached"); stop = True; break
        if stop:
            break

    final_mon = run_monitor(); history.append({"step": step, "final": True, **final_mon})
    if final_mon["loss"] < best["loss"]:
        best = {"loss": final_mon["loss"], "step": step, "state": {k: v.clone() for k, v in student.model.state_dict().items()}}
    print(f"MONITOR summary: initial {init_mon['loss']:.6f} | final {final_mon['loss']:.6f} | "
          f"best {best['loss']:.6f} at step {best['step']}")
    if best["step"] == 0:
        print("WARNING: training never improved held-out distillation loss; saving the STARTING weights "
              "unchanged. Try a lower --lr, a different loss weighting, or more varied images.")
    student.model.load_state_dict(best["state"])

    for k, v in student.model.state_dict().items():
        if v.is_floating_point() and not torch.isfinite(v).all():
            raise SystemExit(f"non-finite values in {k}; not saving")
    payload = load_artifact(args.artifact)
    out = save_artifact(student.model, payload["config"], args.out, payload.get("baseline_sha256"))
    rep = {"source_artifact": str(args.artifact), "source_sha256": sha256_file(args.artifact),
           "output_sha256": sha256_file(out), "hyperparameters": {k: str(v) for k, v in vars(args).items()},
           "train_images": len(train_paths), "monitor_images": len(mon_paths), "optimizer_steps": step,
           "saved_step": best["step"], "monitor_history": history, "train_log": log,
           "minutes": round((time.time() - t0) / 60, 2), "environment": common.environment()}
    out.with_suffix(".finetune_report.json").write_text(json.dumps(rep, indent=2))
    print(f"wrote {out} (state from step {best['step']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
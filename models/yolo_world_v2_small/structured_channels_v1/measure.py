"""Measure ONE detector (baseline or pruned artifact) in its own process.

One process per variant gives a clean peak-RSS number and identical thread settings.
Writes into --out-dir:
  metrics.json     size, params, FLOPs, latency, memory, contract checks, environment
  detections.json  raw per-image detections at the low EVAL confidence (for mAP + parity)

Timing boundary (state this in any report): detector.detect() = letterbox/normalise +
forward + NMS + coordinate mapping. Image decode and CLIP are excluded; model load is
reported separately. Deployment thresholds (conf 0.25, IoU 0.7, size 640) are used for
timing; the low-confidence pass is only for accuracy.

Example:
  python -m models.yolo_world_v2_small.structured_channels_v1.measure \
      --spec baseline --embeddings runs/yolo_pruning/coco80.npz \
      --coco-root data/coco --split select --num-images 500 --out-dir runs/yolo_pruning/baseline
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

from models.yolo_world_v2_small.structured_channels_v1 import common
from models.yolo_world_v2_small.structured_channels_v1.prune import count_params, sha256_file


def peak_rss_bytes() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024  # macOS: bytes, Linux: KiB


def pctl(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def state_bytes(model) -> int:
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())


def measure_flops(call, arr) -> dict:
    """FLOPs of one detect() call as counted by torch's dispatcher (convs/matmuls only).
    Counting convention: 1 multiply-add = 2 FLOPs. This is NOT latency."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            call(arr)
        return {"gflops": fc.get_total_flops() / 1e9, "convention": "2*MAC, aten conv/mm ops at 640 input"}
    except Exception as exc:  # report, never fabricate
        return {"gflops": None, "error": repr(exc)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="'baseline' or path to pruned artifact")
    ap.add_argument("--embeddings", type=Path, required=True, help="npz from `tinysegment encode-text`")
    ap.add_argument("--coco-root", type=Path, required=True, help="has val2017/ and annotations/instances_val2017.json")
    ap.add_argument("--split", choices=["select", "test"], default="select")
    ap.add_argument("--num-images", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timing-images", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=10, help="timed repeats per timing image")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--skip-accuracy-pass", action="store_true", help="timing only (extra timing rounds)")
    args = ap.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ann = args.coco_root / "annotations" / "instances_val2017.json"
    img_dir = args.coco_root / "val2017"
    ids = common.select_image_ids(ann, args.num_images, args.seed, args.split, img_dir)
    cat_ids, cat_names = common.coco_labels(ann)
    emb, labels = common.load_embeddings(args.embeddings)
    if labels != cat_names:
        sys.exit("embedding labels must equal the COCO category names, in category-id order")

    # ---- load -----------------------------------------------------------------
    rss0 = peak_rss_bytes()
    t0 = time.perf_counter()
    det = common.load_spec(args.spec, args.weights_dir)
    load_s = time.perf_counter() - t0
    det.model.eval()
    ckpt = Path(det.checkpoint)

    metrics = {
        "spec": args.spec, "checkpoint": str(ckpt), "checkpoint_sha256": sha256_file(ckpt),
        "checkpoint_bytes": ckpt.stat().st_size,
        "parameters": count_params(det.model), "state_dict_bytes": state_bytes(det.model),
        "load_seconds": load_s,
        "rss_after_load_delta_bytes": peak_rss_bytes() - rss0,
        "metadata": {k: v for k, v in getattr(det, "metadata", {}).items() if isinstance(v, (str, int, float, bool, dict, type(None)))},
        "split": args.split, "seed": args.seed, "num_eval_images": len(ids),
        "deploy_params": common.DEPLOY, "eval_params": common.EVAL,
        "environment": common.environment(),
    }

    paths = [img_dir / f"{i:012d}.jpg" for i in ids]
    missing = [p for p in paths if not p.exists()]
    if missing:
        sys.exit(f"{len(missing)} images missing, e.g. {missing[0]}")
    timing_arrs = [common.load_rgb(p) for p in paths[: args.timing_images]]

    deploy_call = common.Caller(det, emb, labels, common.DEPLOY)
    eval_call = common.Caller(det, emb, labels, common.EVAL)

    # ---- contract + FLOPs ---------------------------------------------------------
    n_boxes = []
    with torch.no_grad():
        for a in timing_arrs[:5]:
            res = deploy_call(a)
            common.validate_result(res)
            n_boxes.append(len(res["scores"]))
    metrics["contract_ok"] = True
    metrics["flops"] = measure_flops(deploy_call, timing_arrs[0])

    # ---- latency (end-to-end detect at deployment thresholds) -------------------------
    samples_ms, per_image_median, boxes_per_image = [], [], []
    with torch.no_grad():
        for a in timing_arrs:
            for _ in range(args.warmup):
                deploy_call(a)
            runs = []
            for _ in range(args.repeats):
                t = time.perf_counter_ns()
                r = deploy_call(a)
                runs.append((time.perf_counter_ns() - t) / 1e6)
            samples_ms += runs
            per_image_median.append(statistics.median(runs))
            boxes_per_image.append(len(r["scores"]))
    metrics["latency_ms"] = {
        "median": statistics.median(samples_ms), "mean": statistics.fmean(samples_ms),
        "p95": pctl(samples_ms, 0.95), "min": min(samples_ms), "max": max(samples_ms),
        "stdev": statistics.pstdev(samples_ms), "n_samples": len(samples_ms),
        "median_of_per_image_medians": statistics.median(per_image_median),
        "images": len(timing_arrs), "warmup_per_image": args.warmup,
        "mean_boxes_per_image": statistics.fmean(boxes_per_image),
        "boundary": "detect(): preprocess + forward + NMS + box mapping; excludes decode/CLIP/load",
        "threads": torch.get_num_threads(),
    }

    # ---- accuracy pass (raw detections at low confidence) -----------------------------
    if not args.skip_accuracy_pass:
        dets = []
        with torch.no_grad():
            for n, (iid, p) in enumerate(zip(ids, paths)):
                a = common.load_rgb(p)
                r = eval_call(a)
                dets.append({
                    "image_id": iid, "width": int(a.shape[1]), "height": int(a.shape[0]),
                    "boxes": np.asarray(r["boxes"], dtype=np.float64).reshape(-1, 4).round(2).tolist(),
                    "scores": np.asarray(r["scores"], dtype=np.float64).round(5).tolist(),
                    "class_ids": np.asarray(r["class_ids"], dtype=np.int64).tolist(),
                })
                if (n + 1) % 100 == 0:
                    print(f"  {n + 1}/{len(ids)} images", flush=True)
        (args.out_dir / "detections.json").write_text(json.dumps(
            {"spec": args.spec, "labels": labels, "category_ids": cat_ids,
             "eval_params": common.EVAL, "images": dets}))

    metrics["peak_rss_bytes"] = peak_rss_bytes()  # process-wide high-water mark
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    lm = metrics["latency_ms"]
    print(f"[{args.spec}] params={metrics['parameters']:,} size={metrics['checkpoint_bytes']/1e6:.1f}MB "
          f"GFLOPs={metrics['flops'].get('gflops')} median={lm['median']:.1f}ms p95={lm['p95']:.1f}ms "
          f"peakRSS={metrics['peak_rss_bytes']/1e6:.0f}MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
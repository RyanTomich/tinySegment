"""Run the whole experiment: prune at several levels, measure, evaluate, summarise.

  python -m models.yolo_world_v2_small.structured_channels_v1.sweep \
      --coco-root data/coco --fractions 0.1 0.2 0.3 0.4 --split select \
      --num-images 500 --rounds 3 --run-dir runs/yolo_pruning/sweep1

Outputs under --run-dir:
  coco80.npz                       saved CLIP embeddings, shared by EVERY variant
  <name>/prune_report.json         widths per block, params before/after, hashes
  <name>/metrics.json              size, params, GFLOPs, latency, RSS, env  (main run)
  <name>/detections.json           raw detections (accuracy pass)
  <name>/evaluation.json           mAP, per-class AP, parity vs baseline
  <name>/timing_round<k>.json      extra latency rounds (alternating order)
  summary.json / summary.csv / summary.md
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import subprocess
import sys
from pathlib import Path

from models.yolo_world_v2_small.structured_channels_v1 import common

PKG = "models.yolo_world_v2_small.structured_channels_v1"
ART_DIR = Path("models/yolo_world_v2_small/structured_channels_v1/artifacts")


def run(cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco-root", type=Path, required=True)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4])
    ap.add_argument("--score", default="l1_bn")
    ap.add_argument("--split", choices=["select", "test"], default="select",
                    help="use 'select' while choosing a level; run 'test' ONCE for the chosen one")
    ap.add_argument("--num-images", type=int, default=500)
    ap.add_argument("--rounds", type=int, default=3, help="independent latency rounds per variant")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--run-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    rd = args.run_dir; rd.mkdir(parents=True, exist_ok=True)
    ann = args.coco_root / "annotations" / "instances_val2017.json"
    _, names = common.coco_labels(ann)

    emb = rd / "coco80.npz"
    if not emb.exists():
        run(["tinysegment", "encode-text", *names, "--output", emb])

    variants = {"baseline": "baseline"}
    ART_DIR.mkdir(parents=True, exist_ok=True)
    for f in args.fractions:
        name = f"p{int(round(f * 100)):02d}"
        art = ART_DIR / f"model_{name}.pt"
        (rd / name).mkdir(exist_ok=True)
        cmd = [sys.executable, "-m", f"{PKG}.prune", "--fraction", f, "--score", args.score,
               "--out", art, "--report", rd / name / "prune_report.json"]
        if args.weights_dir:
            cmd += ["--weights-dir", args.weights_dir]
        run(cmd)
        variants[name] = str(art)

    def measure(name, spec, out_dir, timing_only):
        cmd = [sys.executable, "-m", f"{PKG}.measure", "--spec", spec, "--embeddings", emb,
               "--coco-root", args.coco_root, "--split", args.split,
               "--num-images", args.num_images, "--out-dir", out_dir]
        if args.threads:
            cmd += ["--threads", args.threads]
        if args.weights_dir:
            cmd += ["--weights-dir", args.weights_dir]
        if timing_only:
            cmd += ["--skip-accuracy-pass"]
        run(cmd)

    # Main pass (accuracy + first latency sample)
    for name, spec in variants.items():
        measure(name, spec, rd / name, timing_only=False)
    # Extra latency rounds, order shuffled each round so drift/thermal state is not
    # systematically assigned to one variant.
    rng = random.Random(0)
    for k in range(2, args.rounds + 1):
        order = list(variants); rng.shuffle(order)
        for name in order:
            measure(name, variants[name], rd / name / f"round{k}", timing_only=True)

    # Evaluate
    for name in variants:
        cmd = [sys.executable, "-m", f"{PKG}.evaluate", "--detections", rd / name / "detections.json",
               "--coco-root", args.coco_root, "--out", rd / name / "evaluation.json"]
        if name != "baseline":
            cmd += ["--baseline-detections", rd / "baseline" / "detections.json"]
        run(cmd)

    # Summarise
    rows = []
    for name in variants:
        m = json.loads((rd / name / "metrics.json").read_text())
        e = json.loads((rd / name / "evaluation.json").read_text())
        lat = [m["latency_ms"]["median"]] + [
            json.loads((rd / name / f"round{k}" / "metrics.json").read_text())["latency_ms"]["median"]
            for k in range(2, args.rounds + 1)]
        p95 = [m["latency_ms"]["p95"]] + [
            json.loads((rd / name / f"round{k}" / "metrics.json").read_text())["latency_ms"]["p95"]
            for k in range(2, args.rounds + 1)]
        par = e.get("parity_at_deploy_confidence", {})
        pr = {}
        if name != "baseline":
            pr = json.loads((rd / name / "prune_report.json").read_text())
        rows.append({
            "variant": name, "fraction": pr.get("fraction", 0.0),
            "parameters": m["parameters"], "checkpoint_MB": m["checkpoint_bytes"] / 1e6,
            "GFLOPs": m["flops"].get("gflops"),
            "latency_median_ms": statistics.median(lat), "latency_rounds_ms": lat,
            "latency_p95_ms": statistics.median(p95),
            "peak_rss_MB": m["peak_rss_bytes"] / 1e6, "load_s": m["load_seconds"],
            "AP": e["ground_truth"]["AP"], "AP50": e["ground_truth"]["AP50"],
            "AP_small": e["ground_truth"]["AP_small"], "AR100": e["ground_truth"]["AR100"],
            "parity_recall": par.get("recall_vs_baseline"), "parity_precision": par.get("precision_vs_baseline"),
            "parity_mean_iou": par.get("mean_matched_iou"), "score_drift": par.get("mean_abs_score_drift"),
            "box_count_ratio": par.get("box_count_ratio"),
            "artifact_sha256": m["checkpoint_sha256"], "config_hash": pr.get("config_hash"),
        })
    base = rows[0]
    for r in rows:
        r["param_reduction_%"] = 100 * (1 - r["parameters"] / base["parameters"])
        r["speedup_x"] = base["latency_median_ms"] / r["latency_median_ms"]
        r["dAP"] = r["AP"] - base["AP"]
        r["dAP_rel_%"] = 100 * r["dAP"] / base["AP"] if base["AP"] else None

    (rd / "summary.json").write_text(json.dumps(
        {"split": args.split, "num_images": args.num_images, "rounds": args.rounds,
         "environment": common.environment(), "rows": rows}, indent=2))
    with open(rd / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def fmt(x, p=2):
        return "n/a" if x is None else f"{x:.{p}f}"
    lines = ["| variant | params (-%) | MB | GFLOPs | lat med ms (x) | p95 ms | RSS MB | AP | dAP | AP50 | parity R/P | match IoU |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['variant']} | {r['parameters']/1e6:.2f}M (-{r['param_reduction_%']:.1f}%) | {r['checkpoint_MB']:.1f} "
            f"| {fmt(r['GFLOPs'], 1)} | {r['latency_median_ms']:.1f} ({r['speedup_x']:.2f}x) | {r['latency_p95_ms']:.1f} "
            f"| {r['peak_rss_MB']:.0f} | {r['AP']:.4f} | {r['dAP']:+.4f} | {r['AP50']:.4f} "
            f"| {fmt(r['parity_recall'])}/{fmt(r['parity_precision'])} | {fmt(r['parity_mean_iou'], 3)} |")
    (rd / "summary.md").write_text(
        f"Split `{args.split}`, {args.num_images} images, {args.rounds} latency rounds.\n\n" + "\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

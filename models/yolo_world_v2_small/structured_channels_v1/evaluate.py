"""Score a detections.json against COCO ground truth, and compare it to the baseline's.

Two different questions, reported separately and never conflated:
  * ground-truth quality : COCO mAP (IoU .50:.95), AP50, AP75, AP by size, AR@100, per-class AP
  * baseline agreement   : how much the candidate's *deployment-threshold* boxes (the ones SAM
                           would receive) changed relative to the baseline's.
Agreement with the baseline is NOT accuracy.

  python -m models.yolo_world_v2_small.structured_channels_v1.evaluate \
      --detections runs/yolo_pruning/p20/detections.json \
      --baseline-detections runs/yolo_pruning/baseline/detections.json \
      --coco-root data/coco --out runs/yolo_pruning/p20/evaluation.json
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np

from models.yolo_world_v2_small.structured_channels_v1 import common

STATS = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
         "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]


def to_coco(det: dict) -> list[dict]:
    cat = det["category_ids"]
    out = []
    for im in det["images"]:
        for (x1, y1, x2, y2), s, c in zip(im["boxes"], im["scores"], im["class_ids"]):
            out.append({"image_id": im["image_id"], "category_id": cat[c],
                        "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    return out


def coco_map(det: dict, ann_path: Path) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    results = to_coco(det)
    if not results:
        return {k: 0.0 for k in STATS} | {"num_detections": 0, "per_class_AP": {}}
    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools is chatty
        gt = COCO(str(ann_path))
        dt = gt.loadRes(results)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = [im["image_id"] for im in det["images"]]
        ev.evaluate(); ev.accumulate(); ev.summarize()
    out = {k: float(v) for k, v in zip(STATS, ev.stats)}
    prec = ev.eval["precision"]  # [T,R,K,A,M]
    per_class = {}
    for k, cid in enumerate(ev.params.catIds):
        p = prec[:, :, k, 0, 2]  # all areas, maxDets=100
        p = p[p > -1]
        per_class[gt.cats[cid]["name"]] = float(p.mean()) if p.size else None
    out["per_class_AP"] = per_class
    out["num_detections"] = len(results)
    out["num_images"] = len(det["images"])
    return out


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def parity(cand: dict, base: dict, conf: float, match_iou: float = 0.5) -> dict:
    """Greedy same-class matching of deployment-threshold boxes, per image."""
    bmap = {im["image_id"]: im for im in base["images"]}
    n_b = n_c = n_m = 0
    ious, sdiff, cmp_images, count_equal = [], [], 0, 0
    for im in cand["images"]:
        ref = bmap.get(im["image_id"])
        if ref is None:
            continue
        cmp_images += 1
        keep_c = [i for i, s in enumerate(im["scores"]) if s >= conf]
        keep_b = [i for i, s in enumerate(ref["scores"]) if s >= conf]
        cb = np.array([im["boxes"][i] for i in keep_c]).reshape(-1, 4)
        bb = np.array([ref["boxes"][i] for i in keep_b]).reshape(-1, 4)
        cc = [im["class_ids"][i] for i in keep_c]; bc = [ref["class_ids"][i] for i in keep_b]
        cs = [im["scores"][i] for i in keep_c]; bs = [ref["scores"][i] for i in keep_b]
        n_c += len(cb); n_b += len(bb); count_equal += int(len(cb) == len(bb))
        M = iou_matrix(cb, bb)
        used = set()
        for ci in np.argsort(cs)[::-1]:
            best, bj = match_iou, None
            for bj_ in range(len(bb)):
                if bj_ not in used and bc[bj_] == cc[ci] and M[ci, bj_] >= best:
                    best, bj = M[ci, bj_], bj_
            if bj is not None:
                used.add(bj); n_m += 1; ious.append(float(M[ci, bj])); sdiff.append(abs(cs[ci] - bs[bj]))
    return {
        "confidence": conf, "match_iou": match_iou, "images_compared": cmp_images,
        "baseline_boxes": n_b, "candidate_boxes": n_c, "matched": n_m,
        "recall_vs_baseline": n_m / n_b if n_b else None,
        "precision_vs_baseline": n_m / n_c if n_c else None,
        "mean_matched_iou": float(np.mean(ious)) if ious else None,
        "mean_abs_score_drift": float(np.mean(sdiff)) if sdiff else None,
        "box_count_ratio": n_c / n_b if n_b else None,
        "images_with_equal_box_count": count_equal / cmp_images if cmp_images else None,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detections", type=Path, required=True)
    ap.add_argument("--baseline-detections", type=Path, default=None)
    ap.add_argument("--coco-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    ann = args.coco_root / "annotations" / "instances_val2017.json"
    cand = json.loads(args.detections.read_text())
    report = {"detections": str(args.detections), "ground_truth": coco_map(cand, ann)}
    if args.baseline_detections:
        base = json.loads(args.baseline_detections.read_text())
        report["baseline_ground_truth"] = coco_map(base, ann)
        report["delta_AP"] = report["ground_truth"]["AP"] - report["baseline_ground_truth"]["AP"]
        report["delta_AP50"] = report["ground_truth"]["AP50"] - report["baseline_ground_truth"]["AP50"]
        pc, bc = report["ground_truth"]["per_class_AP"], report["baseline_ground_truth"]["per_class_AP"]
        drops = sorted(((bc[k] - pc[k], k) for k in pc if pc[k] is not None and bc.get(k) is not None), reverse=True)
        report["worst_class_drops"] = [{"class": k, "delta_AP": -d} for d, k in drops[:10]]
        report["parity_at_deploy_confidence"] = parity(cand, base, common.DEPLOY["confidence"])
    args.out.write_text(json.dumps(report, indent=2))
    g = report["ground_truth"]
    print(f"AP={g['AP']:.4f} AP50={g['AP50']:.4f} AR100={g['AR100']:.4f}"
          + (f"  dAP={report['delta_AP']:+.4f}" if "delta_AP" in report else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

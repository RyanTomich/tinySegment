"""Helpers shared by measure.py / evaluate.py / sweep.py (no heavy imports at top level)."""
from __future__ import annotations

import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# Everything that must be identical between baseline and candidate for a fair comparison.
DEPLOY = {"confidence": 0.25, "iou": 0.7, "image_size": 640}
EVAL = {"confidence": 0.001, "iou": 0.7, "image_size": 640}  # low conf => full PR curve for mAP


def environment() -> dict:
    """Versions/hardware recorded with every report."""
    import torch

    def _ver(name):
        try:
            from importlib.metadata import version
            return version(name)
        except Exception:
            return None

    def _git(*a):
        try:
            return subprocess.check_output(["git", *a], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "machine": platform.machine(), "processor": platform.processor(),
        "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
        "numpy": np.__version__, "ultralytics": _ver("ultralytics"),
        "pycocotools": _ver("pycocotools"),
        "git_revision": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
    }


def load_spec(spec: str, weights_dir=None, device="cpu"):
    """spec = 'baseline' or a path to a structured_channels_v1 artifact (.pt)."""
    if spec == "baseline":
        from models.yolo_world_v2_small.baseline.loader import load_detector
        return load_detector(weights_dir=weights_dir, device=device)
    from models.yolo_world_v2_small.structured_channels_v1.loader import load_detector
    return load_detector(weights_dir=weights_dir, checkpoint=spec, device=device)


def load_rgb(path: Path) -> np.ndarray:
    """EXIF-corrected RGB uint8 HxWx3 (matches the CLI's still-image handling)."""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def load_embeddings(path: Path):
    z = np.load(path, allow_pickle=False)
    labels = [str(x) for x in z["labels"]]
    emb = z["embeddings"]
    assert emb.ndim == 3 and emb.shape[0] == 1 and emb.shape[2] == 512 and emb.shape[1] == len(labels), emb.shape
    return emb, labels


class Caller:
    """Calls detector.detect(). The baseline Detector takes a PIL image (it calls
    image.convert / image.size), so ndarray inputs are converted once and cached,
    keeping the conversion out of repeated timing calls."""

    def __init__(self, detector, embeddings, labels, params):
        self.d, self.e, self.l, self.p = detector, embeddings, labels, params
        self._arr = self._pil = None

    def __call__(self, arr):
        from PIL import Image
        if arr is not self._arr:
            self._arr, self._pil = arr, Image.fromarray(arr)
        return self.d.detect(self._pil, self.e, self.l, confidence=self.p["confidence"],
                             iou=self.p["iou"], image_size=self.p["image_size"])


def validate_result(res: dict) -> None:
    """The detect() contract the SAM stage depends on."""
    b = np.asarray(res["boxes"], dtype=np.float64).reshape(-1, 4)
    s, c = np.asarray(res["scores"]), np.asarray(res["class_ids"])
    assert len(b) == len(s) == len(c), "length mismatch"
    assert np.isfinite(b).all() and np.isfinite(s).all(), "non-finite"
    assert ((b[:, 2:] - b[:, :2]) > 0).all(), "non-positive box size"


def select_image_ids(ann_json: Path, n: int, seed: int, split: str, img_dir: Path | None = None,
                     offset: int = 0) -> list[int]:
    """Deterministic, disjoint 50/50 split of annotated COCO images.
    'select' = choose pruning level / hyperparameters; 'test' = report final numbers once."""
    data = json.loads(Path(ann_json).read_text())
    ids = sorted({a["image_id"] for a in data["annotations"] if not a.get("iscrowd")})
    random.Random(seed).shuffle(ids)
    half = len(ids) // 2
    part = {"select": ids[:half], "test": ids[half:]}[split]
    # Partition is computed over ALL annotated images (stable), then images that were not
    # downloaded are skipped, so a partial COCO setup cannot move an image between splits.
    if img_dir is not None:
        part = [i for i in part if (Path(img_dir) / f"{i:012d}.jpg").exists()]
    return sorted(part[offset:offset + n])


def coco_labels(ann_json: Path) -> tuple[list[int], list[str]]:
    cats = sorted(json.loads(Path(ann_json).read_text())["categories"], key=lambda c: c["id"])
    return [c["id"] for c in cats], [c["name"] for c in cats]
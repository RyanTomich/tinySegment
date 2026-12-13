"""Pinned COCO images for calibrating the stage 3 and 4 entry blocks."""
import json
from pathlib import Path

from models.coco import calibration_paths as coco_calibration_paths


# First 16 eligible COCO val2017 images outside the fixed quality evaluation.
CALIBRATION = json.loads(Path(__file__).with_name('calibration.json').read_text())


def calibration_paths(root):
    return coco_calibration_paths(root, CALIBRATION)

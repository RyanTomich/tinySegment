r"""Print a standalone LaTeX table from the YOLO and SAM COCO quality reports.

From the repository root, with the COCO data and compiled programs installed:

    python -m models.yolo_world_v2_small.xnnpack_int8.evaluate --coco-root .runtime/coco
    python -m models.efficientvit_sam_l0.evaluation.coco run --coco-root .runtime/coco \
        --variant baseline --variant pruned_int8_stage3_stage4 --threads 4 \
        --checkpoint pruned_int8_stage3_stage4=models/efficientvit_sam_l0/pruned/prune50/best/model.pt
    python -m benchmarks.accuracy_table YOLO_REPORT SAM_REPORT SAM_REPORT > reports/accuracy.tex

Use the quality.json paths printed by the evaluators. When the SAM models were
scored separately, pass the baseline report first and the optimized report second.
"""
import argparse
import json
from pathlib import Path

from models.efficientvit_sam_l0.int8_stage3_stage4 import PRUNED_INT8_VARIANT


def row(label, baseline, ours):
    return rf'{label} & {baseline:.2f} & {ours:.2f} & \({ours - baseline:+.2f}\) \\'


def render(detector, sam_baseline, sam_optimized):
    for field in ('annotations_sha256', 'split', 'manifest_sha256'):
        if len({report[field] for report in (detector, sam_baseline, sam_optimized)}) != 1:
            raise ValueError(f'Reports disagree on {field}')
    baseline = sam_baseline['variants']['baseline']
    ours = sam_optimized['variants'][PRUNED_INT8_VARIANT]
    if baseline['instance_iou'].keys() != ours['instance_iou'].keys():
        raise ValueError('SAM reports scored different annotation IDs')
    metrics = detector['variants']
    detector_rows = [
        row(label, metrics['baseline']['metrics'][key], metrics['xnnpack_int8']['metrics'][key])
        for key, label in [('ap_pct', r'Box AP, IoU \(0.50{:}0.95\)'), ('ap50_pct', r'Box AP, IoU \(0.50\)')]
    ]
    mask_rows = [
        row(f'Mask mIoU, {size}', baseline['groups'][size]['miou_pct'], ours['groups'][size]['miou_pct'])
        for size in ('all', 'small', 'medium', 'large')
    ]
    programs = detector['programs']['programs']
    height, width = next(p['shape'] for p in programs.values() if max(p['shape']) == detector['image_size'])
    n_images = len(detector['image_ids'])
    n_objects = len(ours['instance_iou'])
    return r"""\documentclass[border=7pt]{standalone}
\usepackage{booktabs,caption}
\captionsetup{font=footnotesize,labelfont=bf,labelsep=period,
              justification=raggedright,singlelinecheck=false,skip=6pt}
\begin{document}
\begin{minipage}{3.65in}
\centering\footnotesize
\setlength{\tabcolsep}{2pt}
\renewcommand{\arraystretch}{1.15}
\begin{tabular*}{\linewidth}{@{}l@{\extracolsep{\fill}}rrr@{}}
\toprule
Metric (\%) & FP32 & Ours & \(\Delta\) (pp) \\
\midrule
\multicolumn{4}{@{}l}{\textbf{YOLO-World v2 Small}} \\
""" + '\n'.join(detector_rows) + r"""
\midrule
\multicolumn{4}{@{}l}{\textbf{EfficientViT-SAM L0}} \\
""" + '\n'.join(mask_rows) + rf"""
\bottomrule
\end{{tabular*}}
\captionof{{table}}{{Accuracy on COCO val2017. The reference uses PyTorch FP32.
Ours uses the XNNPACK INT8 YOLO backbone and pruned SAM with INT8 stage 3 and 4 entry blocks.
Both detectors use the same {len(detector['labels'])} category prompts on {n_images} images that yield
\({height}\times{width}\) inputs under standard preprocessing. YOLO calibration images are excluded.
SAM mask IoU is averaged over the same {n_objects:,} ground-truth box prompts
across all {sam_optimized['images']:,} split images.
Change is ours minus FP32 in percentage points.}}
\end{{minipage}}
\end{{document}}
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('detector', type=Path)
    parser.add_argument('sam_baseline', type=Path)
    parser.add_argument('sam_optimized', type=Path)
    args = parser.parse_args()
    paths = (args.detector, args.sam_baseline, args.sam_optimized)
    table = render(*(json.loads(path.read_text()) for path in paths))
    for path in paths:
        print(f'% {path}')
    print(table, end='')

"""Paired COCO accuracy for the FP32 and optimized TinySegment pipelines."""
import argparse
import csv
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
from tqdm import tqdm

from models.clip_vit_b32.pruned_xnnpack_int8 import VARIANT as CLIP
from models.coco import data_root, read_image
from models.efficientvit_sam_l0.evaluation.sam_coco_evaluate import (
    ANNOTATIONS_SHA256, load_dataset, score_segmenter,
)
from models.efficientvit_sam_l0.int8_stage3_stage4 import PRUNED_INT8_VARIANT as SAM
from models.storage import MANIFEST, sha256, validate_output_path, variant_artifacts
from models.yolo_world_v2_small.xnnpack_int8.loader import program_dir, read_manifest
from tinysegment.pipeline import default_pruned_checkpoint, load_stage


YOLO = 'xnnpack_int8'
PAIRS = {'A': ['baseline', 'baseline'], 'B': [CLIP, 'baseline'],
         'C': ['baseline', YOLO], 'D': [CLIP, YOLO]}
SEGMENTERS = {'A': 'baseline', 'D': SAM}
SHAPE = (640, 480)
CONFIDENCE = .001
NMS_IOU = .7


def save_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, allow_nan=False) + '\n')
    temporary.replace(path)


def selected_dataset(dataset, calibration, limit=None):
    excluded = {entry['file'] for entry in calibration}
    ids = [i for i in dataset.selection if dataset.coco.imgs[i]['file_name'] not in excluded]
    if not ids:
        raise ValueError('No evaluation images remain')
    return replace(dataset, selection={i: dataset.selection[i] for i in ids[:limit]})


def configuration(args, dataset, detector, categories):
    clip = variant_artifacts(CLIP, args.weights_dir, stage='clip')
    sam = variant_artifacts(SAM, args.weights_dir)
    return dict(split=dataset.split, manifest_sha256=dataset.manifest_sha256,
                annotations_sha256=ANNOTATIONS_SHA256, image_ids=list(dataset.selection),
                category_ids=categories, labels=[dataset.coco.cats[c]['name'] for c in categories],
                shape_hw=list(SHAPE), confidence=CONFIDENCE, nms_iou=NMS_IOU,
                pairs=PAIRS, segmenters=SEGMENTERS, device='cpu', threads=args.threads,
                versions={p: version(p) for p in ('torch', 'executorch', 'pycocotools')},
                baseline={k: v['sha256'] for k, v in MANIFEST.items()},
                clip=json.loads((clip / 'manifest.json').read_text()), detector=detector,
                sam=json.loads((sam / 'manifest.json').read_text()),
                reports=[sha256(p) for p in args.sam_reports])


def open_run(path, config):
    if path is None:
        root = Path('outputs/benchmarks')
        root.mkdir(parents=True, exist_ok=True)
        path = Path(mkdtemp(prefix='accuracy-', dir=root))
    elif path.exists():
        if json.loads((path / 'config.json').read_text()) != config:
            raise ValueError('Configuration mismatch. Choose a new run directory.')
        return path
    else:
        path.mkdir(parents=True)
    save_json(path / 'config.json', config)
    return path


def report_ious(report, variant, config, ids):
    for key in ('split', 'manifest_sha256', 'annotations_sha256'):
        if report[key] != config[key]:
            raise ValueError(f'SAM report mismatch for {key}')
    row = report['variants'][variant]
    expected = config['baseline']['segmenter']
    if variant == SAM:
        expected = config['sam']['checkpoint_sha256']
        for index in (3, 4):
            digest = row['metadata'][f'stage{index}_program']['sha256']
            if digest != config['sam']['programs'][f'stage{index}-int8.pte']:
                raise ValueError(f'Incorrect stage {index} program in SAM report')
    if row['checkpoint_sha256'] != expected:
        raise ValueError('Incorrect SAM checkpoint in report')
    values = row['instance_iou']
    if any(str(i) not in values or not 0 <= values[str(i)] <= 1 for i in ids):
        raise ValueError('Missing or invalid SAM instance IoU')
    return {str(i): values[str(i)] for i in ids}


def load_sam(variant, weights_dir):
    checkpoint = default_pruned_checkpoint(weights_dir) if variant == SAM else None
    return load_stage('segmenter', variant, weights_dir=weights_dir, checkpoint=checkpoint)


def standalone_sam(args, dataset, config, root):
    path = root / 'sam_miou.json'
    if path.exists():
        return json.loads(path.read_text())
    ids = [i for annotations in dataset.selection.values() for i in annotations]
    result = {}
    for n, (key, variant) in enumerate(SEGMENTERS.items()):
        if args.sam_reports:
            values = report_ious(json.loads(args.sam_reports[n].read_text()), variant, config, ids)
        else:
            stage = load_sam(variant, args.weights_dir)
            values = score_segmenter(stage, dataset, name=variant)['instance_iou']
            del stage
        result[key] = dict(instance_iou=values, miou_pct=100 * float(np.mean(list(values.values()))))
        print(f'{variant}: {result[key]["miou_pct"]:.5f} mIoU on {len(values)} instances')
    save_json(path, result)
    return result


def detection_rows(image_id, result, categories):
    rows = []
    for box, score, index in zip(result['boxes'], result['scores'], result['class_ids'], strict=True):
        x1, y1, x2, y2 = box
        rows.append(dict(image_id=image_id, category_id=categories[index], score=score,
                         bbox=[x1, y1, x2 - x1, y2 - y1]))
    return rows


def mask_rows(stage, image, detections):
    from pycocotools import mask as mask_api

    if not detections:
        return []
    boxes = [[x, y, x + w, y + h] for x, y, w, h in (d['bbox'] for d in detections)]
    masks = stage.segment(image, boxes)['masks']
    rows = []
    for det, mask in zip(detections, masks, strict=True):
        rle = mask_api.encode(np.asfortranarray(mask, dtype=np.uint8))
        rle['counts'] = rle['counts'].decode('ascii')
        # Omit bbox so COCO derives the area and box from the mask.
        rows.append(dict(image_id=det['image_id'], category_id=det['category_id'],
                         score=det['score'], segmentation=rle))
    return rows


def predict(dataset, directory, load, predict_image):
    """Commit one image at a time, including images with no detections."""
    directory.mkdir(parents=True, exist_ok=True)
    stage = None
    predictions = []
    for i in tqdm(dataset.selection, desc=str(directory.relative_to(directory.parent.parent)),
                  unit='image', mininterval=10):
        path = directory / f'{i}.json'
        if path.exists():
            rows = json.loads(path.read_text())
        else:
            if stage is None:
                stage = load()
            info = dataset.coco.imgs[i]
            image = read_image(dataset.root / 'val2017' / info['file_name'], info)
            rows = predict_image(stage, image, i)
            save_json(path, rows)
        predictions.extend(rows)
    return predictions


def detection_passes(args, dataset, config, root):
    from models.yolo_world_v2_small.xnnpack_int8.yolo_evaluate import score_boxes

    directory = root / 'embeddings'
    directory.mkdir(exist_ok=True)
    labels = config['labels']
    features = {}
    for variant in ('baseline', CLIP):
        path = directory / f'{variant}.npz'
        if not path.exists():
            stage = load_stage('clip', variant, weights_dir=args.weights_dir)
            embeddings = stage.encode(labels).cpu().numpy()
            del stage
            temporary = path.with_suffix('.tmp.npz')
            np.savez(temporary, embeddings=embeddings, labels=labels)
            temporary.replace(path)
        with np.load(path) as saved:
            if saved['labels'].tolist() != labels:
                raise ValueError('Cached embedding label order mismatch')
            features[variant] = torch.from_numpy(saved['embeddings'])

    scores = {}
    for key, (clip, detector) in PAIRS.items():
        def detect(stage, image, i):
            result = stage.detect(image, features[clip], labels, CONFIDENCE, NMS_IOU, SHAPE)
            return detection_rows(i, result, config['category_ids'])

        rows = predict(dataset, root / 'detections' / key,
                       lambda: load_stage('detector', detector, weights_dir=args.weights_dir), detect)
        scores[key] = score_boxes(dataset.coco, config['image_ids'], rows)['ap_pct']
        print(f'{key}: {scores[key]:.5f} box AP, {len(rows)} boxes')
        del rows
    save_json(root / 'box_ap.json', scores)
    return scores


def mask_passes(args, dataset, config, root):
    from models.yolo_world_v2_small.xnnpack_int8.yolo_evaluate import score_predictions

    scores = {}
    for key, variant in SEGMENTERS.items():
        def segment(stage, image, i):
            detections = json.loads((root / 'detections' / key / f'{i}.json').read_text())
            return mask_rows(stage, image, detections)

        rows = predict(dataset, root / 'masks' / key, lambda: load_sam(variant, args.weights_dir), segment)
        scores[key] = score_predictions(dataset.coco, config['image_ids'], rows, 'segm')['ap_pct']
        print(f'{key}: {scores[key]:.5f} mask AP, {len(rows)} masks')
        del rows
    save_json(root / 'mask_ap.json', scores)
    return scores


def summary(box, sam, mask):
    for component, metric, baseline, ours in [
        ('CLIP', 'Downstream box AP', box['A'], box['B']),
        ('YOLO', 'Box AP', box['A'], box['C']),
        ('CLIP + YOLO', 'Box AP', box['A'], box['D']),
        ('SAM', 'Mask mIoU', sam['A']['miou_pct'], sam['D']['miou_pct']),
        ('Full pipeline', 'Mask AP', mask['A'], mask['D']),
    ]:
        yield component, metric, baseline, ours, ours - baseline


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coco-root', type=Path, default=data_root())
    parser.add_argument('--weights-dir', type=Path)
    parser.add_argument('--run-dir', type=Path, help='New directory or matching run to resume')
    parser.add_argument('--sam-reports', nargs=2, type=Path, default=[], metavar=('FP32', 'PRUNED'),
                        help='Reuse two fixed1000 quality.json reports for ground-truth-box mIoU')
    parser.add_argument('--limit', type=int, help='Smoke test on the first N eligible images')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error('threads and limit must be positive')
    if args.run_dir:
        validate_output_path(args.run_dir, weights_dir=args.weights_dir, inputs=args.sam_reports)
    from executorch.extension.pybindings.portable_lib import _unsafe_reset_threadpool
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    _unsafe_reset_threadpool(args.threads)
    detector = read_manifest(program_dir(args.weights_dir))
    dataset = selected_dataset(load_dataset(args.coco_root, 'fixed1000'),
                               detector['calibration_images'], args.limit)
    config = configuration(args, dataset, detector, sorted(dataset.coco.cats))
    root = open_run(args.run_dir, config)
    print(f'{len(dataset.selection)} images. Run directory: {root.resolve()}', flush=True)
    sam = standalone_sam(args, dataset, config, root)
    box = detection_passes(args, dataset, config, root)
    mask = mask_passes(args, dataset, config, root)
    with (root / 'accuracy.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['component', 'metric', 'fp32', 'ours', 'delta_pp'])
        writer.writerows(summary(box, sam, mask))
    print((root / 'accuracy.csv').read_text())


if __name__ == '__main__':
    main()

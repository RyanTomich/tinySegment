"""Compare baseline and XNNPACK box AP on compatible, non-calibration COCO images.

Run with python -m models.yolo_world_v2_small.xnnpack_int8.yolo_evaluate --coco-root .runtime/coco
in an ExecuTorch environment with the eval extra installed.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import mkdtemp

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from tqdm import tqdm

from models.coco import read_image
from models.efficientvit_sam_l0.evaluation.sam_coco_evaluate import (
    ANNOTATIONS_SHA256, CACHE, SPLITS, load_dataset,
)
from models.storage import sha256
from models.yolo_world_v2_small.xnnpack_int8.loader import program_dir, read_manifest
from tinysegment.pipeline import load_stage


def compatible_images(dataset, detector, manifest, image_size):
    calibration = {entry['file'] for entry in manifest['calibration_images']}
    shapes = {tuple(entry['shape']) for entry in manifest['programs'].values()}
    images = []
    for image_id in dataset.selection:
        info = dataset.coco.imgs[image_id]
        if info['file_name'] in calibration:
            continue
        image = read_image(dataset.root / 'val2017' / info['file_name'], info)
        if tuple(detector.preprocess(image, image_size).shape[-2:]) in shapes:
            images.append(image_id)
    if not images:
        raise ValueError('No non-calibration images have a supported detector input shape')
    return images


def score_boxes(coco, image_ids, predictions):
    return score_predictions(coco, image_ids, predictions, 'bbox')


def score_predictions(coco, image_ids, predictions, iou_type):
    if predictions:
        # loadRes adds synthetic polygons and IDs in place. Preserve the detector output.
        detections = coco.loadRes([dict(p) for p in predictions])
    else:
        # loadRes expects at least one result. Keep the ground truth in the evaluation.
        detections = COCO()
        detections.dataset = dict(images=coco.dataset['images'], categories=coco.dataset['categories'],
                                  annotations=[])
        detections.createIndex()
    scoring = COCOeval(coco, detections, iou_type)
    scoring.params.imgIds = image_ids
    scoring.evaluate()
    scoring.accumulate()
    scoring.summarize()
    return dict(ap_pct=100 * scoring.stats[0], ap50_pct=100 * scoring.stats[1])


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(args.threads)
    dataset = load_dataset(args.coco_root, args.split)
    manifest = read_manifest(program_dir(args.weights_dir))
    category_ids = sorted(dataset.coco.cats)
    labels = [dataset.coco.cats[i]['name'] for i in category_ids]
    encoder = load_stage('clip', weights_dir=args.weights_dir)
    embeddings = encoder.encode(labels)
    report = dict(split=dataset.split, manifest_sha256=dataset.manifest_sha256,
                  annotations_sha256=ANNOTATIONS_SHA256, clip_sha256=sha256(encoder.checkpoint),
                  programs=manifest, labels=labels, category_ids=category_ids, image_size=args.image_size,
                  confidence=0.001, nms_iou=0.7, threads=args.threads, device='cpu',
                  torch=torch.__version__, executorch=version('executorch'),
                  pycocotools=version('pycocotools'), variants={})
    del encoder
    for name in ('baseline', 'xnnpack_int8'):
        stage = load_stage('detector', name, weights_dir=args.weights_dir)
        if name == 'baseline':
            report['image_ids'] = compatible_images(dataset, stage, manifest, args.image_size)
        predictions = []
        for image_id in tqdm(report['image_ids'], desc=name, unit='image'):
            info = dataset.coco.imgs[image_id]
            image = read_image(dataset.root / 'val2017' / info['file_name'], info)
            result = stage.detect(image, embeddings, labels, report['confidence'], report['nms_iou'],
                                  args.image_size)
            for box, score, index in zip(result['boxes'], result['scores'], result['class_ids'], strict=True):
                x1, y1, x2, y2 = box
                predictions.append(dict(image_id=image_id, category_id=category_ids[index], score=score,
                                        bbox=[x1, y1, x2 - x1, y2 - y1]))
        metrics = score_boxes(dataset.coco, report['image_ids'], predictions)
        report['variants'][name] = dict(metrics=metrics, checkpoint_sha256=sha256(stage.checkpoint),
                                        predictions=predictions)
        del stage
    root = Path('runs/detector')
    root.mkdir(parents=True, exist_ok=True)
    path = Path(mkdtemp(prefix=f'coco-{dataset.split}-', dir=root)) / 'quality.json'
    path.write_text(json.dumps(report, allow_nan=False) + '\n')
    for name, row in report['variants'].items():
        print(name, row['metrics'])
    print(f"Scored {len(report['image_ids'])} images. Report: {path.resolve()}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coco-root', type=Path, default=CACHE)
    parser.add_argument('--split', choices=SPLITS, default='fixed1000')
    parser.add_argument('--image-size', choices=(320, 640), type=int, default=640)
    parser.add_argument('--weights-dir', type=Path)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    evaluate(args)

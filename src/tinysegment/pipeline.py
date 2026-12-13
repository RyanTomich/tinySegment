"""Shared stage loading, image inference, and website mask rendering."""
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from models.clip_vit_b32.baseline.loader import load_text_encoder
from models.efficientvit_sam_l0.baseline.loader import load_segmenter
from models.efficientvit_sam_l0.int8_stage3_stage4 import INT8_VARIANT, PRUNED_INT8_VARIANT
from models.storage import default_weights_dir
from models.yolo_world_v2_small.baseline.loader import load_detector


def _load_tinyclip(**options):
    from models.clip_vit_b32.tinyclip.loader import load_text_encoder as load_tinyclip
    return load_tinyclip(**options)


def _load_tinyclip_int8(**options):
    from models.clip_vit_b32.tinyclip_int8.loader import load_text_encoder as load_tinyclip_int8
    return load_tinyclip_int8(**options)


def _load_clip_int16(**options):
    from models.clip_vit_b32.int16.loader import load_text_encoder as load_int16
    return load_int16(**options)


def _load_clip_int8(**options):
    from models.clip_vit_b32.int8.loader import load_text_encoder as load_int8
    return load_int8(**options)


def _load_clip_xnnpack_int8(**options):
    from models.clip_vit_b32.xnnpack_int8.loader import load_text_encoder as load_xnnpack_int8
    return load_xnnpack_int8(**options)


def _load_clip_pruned(**options):
    from models.clip_vit_b32.pruned.loader import load_text_encoder as load_pruned
    return load_pruned(**options)


def _load_clip_pruned_int8(**options):
    from models.clip_vit_b32.pruned_int8.loader import load_text_encoder as load_pruned_int8
    return load_pruned_int8(**options)


def _load_clip_pruned_xnnpack_int8(**options):
    from models.clip_vit_b32.pruned_xnnpack_int8.loader import load_text_encoder as load_pruned
    return load_pruned(**options)


def _load_detector_xnnpack(**options):
    from models.yolo_world_v2_small.xnnpack_int8.loader import load_detector
    return load_detector(**options)


def _load_int8(**options):
    from models.efficientvit_sam_l0.int8_stage3_stage4.loader import load_research_segmenter
    return load_research_segmenter(**options)


def _load_pruned(**options):
    from models.efficientvit_sam_l0.pruned.loader import load_segmenter as load_pruned_segmenter
    return load_pruned_segmenter(**options)


VARIANTS = {
    'clip': {'baseline': load_text_encoder, 'tinyclip': _load_tinyclip, 'tinyclip_int8': _load_tinyclip_int8,
             'int16': _load_clip_int16, 'int8': _load_clip_int8, 'xnnpack_int8': _load_clip_xnnpack_int8,
             'pruned': _load_clip_pruned, 'pruned_int8': _load_clip_pruned_int8,
             'pruned_xnnpack_int8': _load_clip_pruned_xnnpack_int8},
    'detector': {'baseline': load_detector, 'xnnpack_int8': _load_detector_xnnpack},
    'segmenter': {'baseline': load_segmenter, INT8_VARIANT: _load_int8, 'pruned': _load_pruned,
                  PRUNED_INT8_VARIANT: partial(_load_int8, variant=PRUNED_INT8_VARIANT)},
}
PIPELINE_VARIANTS = {'clip': 'pruned_xnnpack_int8', 'detector': 'xnnpack_int8', 'segmenter': PRUNED_INT8_VARIANT}
# Standalone stage loaders require an explicit checkpoint for these variants.
CHECKPOINT_REQUIRED = {('segmenter', 'pruned'), ('segmenter', PRUNED_INT8_VARIANT)}


def default_pruned_checkpoint(weights_dir=None):
    return Path(weights_dir or default_weights_dir()).expanduser() / 'efficientvit_sam_l0/pruned/prune50/best/model.pt'



def load_stage(stage, variant='baseline', *, weights_dir=None, checkpoint=None,
               device='cpu', program_dir=None):
    variants = VARIANTS.get(stage, {})
    if variant not in variants:
        raise ValueError(f'Unknown variant {variant!r} for {stage}. Available: {", ".join(variants)}')
    options = dict(weights_dir=weights_dir, checkpoint=checkpoint, device=device)
    if program_dir is not None:
        if stage != 'segmenter' or variant not in (INT8_VARIANT, PRUNED_INT8_VARIANT):
            raise ValueError('A program directory requires a compiled INT8 segmenter')
        options['program_dir'] = program_dir
    return variants[variant](**options)


def load_models(*, weights_dir=None, device='cpu', clip_checkpoint=None, detector_checkpoint=None,
                segmenter_checkpoint=None, clip_variant=PIPELINE_VARIANTS['clip'],
                detector_variant=PIPELINE_VARIANTS['detector'], segmenter_variant=PIPELINE_VARIANTS['segmenter'],
                segmenter_program_dir=None):
    options = dict(weights_dir=weights_dir, device=device)
    if segmenter_variant == PRUNED_INT8_VARIANT and segmenter_checkpoint is None:
        segmenter_checkpoint = default_pruned_checkpoint(weights_dir)
    text = load_stage('clip', clip_variant, checkpoint=clip_checkpoint, **options)
    detector = load_stage('detector', detector_variant, checkpoint=detector_checkpoint, **options)
    segmenter = load_stage('segmenter', segmenter_variant, checkpoint=segmenter_checkpoint,
                           program_dir=segmenter_program_dir, **options)
    return text, detector, segmenter


def cached_text_encoder(text):
    """Reuse the last ordered label tuple's embedding for this encoder."""
    @lru_cache(maxsize=1)
    def encode(labels):
        return text.encode(labels)

    return encode


def segment_image(image, prompts, embeddings, detector, segmenter, *,
                  confidence=.25, iou=.7, image_size=None):
    """Detect prompted objects and segment their boxes in detection order."""
    if image_size is None:
        image_size = (640, 480) if getattr(detector, 'metadata', {}).get('variant') == 'xnnpack_int8' else 640
    detections = detector.detect(image, embeddings, prompts, confidence, iou, image_size)
    return detections, segmenter.segment(image, detections['boxes'])


def markers(image, boxes):
    layer = Image.new('RGBA', image.size)
    draw = ImageDraw.Draw(layer)
    for x1, y1, x2, y2 in boxes:
        x, y = round((x1 + x2) / 2), round((y1 + y2) / 2)
        draw.line((x-5, y, x+5, y), fill=(0,235,65,255), width=3)
        draw.line((x, y-5, x, y+5), fill=(0,235,65,255), width=3)
    return layer


def render_overlay(image, boxes, combined_mask):
    if not len(boxes):
        return image.convert('RGBA')
    faded = image.convert('RGBA'); faded.putalpha(90)
    blue = Image.new('RGBA', image.size, (0,90,255))
    blue.putalpha(Image.fromarray(combined_mask.astype(np.uint8) * 128))
    output = Image.alpha_composite(faded, blue)
    layer = Image.new('RGBA', image.size); draw = ImageDraw.Draw(layer)
    for box in np.clip(boxes, 0, (image.width-1, image.height-1)*2):
        draw.rectangle(tuple(round(v) for v in box), outline=(0,235,65,85), width=2)
    return Image.alpha_composite(Image.alpha_composite(output, layer), markers(image, boxes))

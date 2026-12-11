import argparse
import inspect
import json
from pathlib import Path

from PIL import Image, ImageOps

from models.efficientvit_sam_l0.int8_stage3_stage4 import INT8_VARIANT, PRUNED_INT8_VARIANT
from models.storage import setup_weights, sha256, validate_output_path
from .pipeline import PIPELINE_VARIANTS, VARIANTS, load_stage


def main(argv=None):
    parser = argparse.ArgumentParser(description='TinySegment website and model stage tools')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('demo', 'setup-weights', 'encode-text', 'detect', 'segment', 'inspect'):
        p = sub.add_parser(name)
        p.add_argument('--weights-dir', type=Path)
        if name in ('demo', 'segment', 'inspect'):
            p.add_argument('--segmenter-program-dir', type=Path)
        if name == 'demo':
            for stage, variants in VARIANTS.items():
                p.add_argument(f'--{stage}-checkpoint', type=Path)
                p.add_argument(f'--{stage}-variant', choices=variants, default=PIPELINE_VARIANTS[stage])
            p.add_argument('--host', default='127.0.0.1')
            p.add_argument('--port', type=int, default=8766)
            p.add_argument('--camera', type=int, default=0)
            continue
        if name == 'setup-weights':
            p.add_argument('--speech', action='store_true', help='Also download the optional speech model')
            continue
        p.add_argument('--device', default='cpu')
        p.add_argument('--checkpoint', type=Path)
        p.add_argument('--variant', default='baseline')
        if name == 'inspect':
            p.add_argument('model', choices=VARIANTS)
            continue
        p.add_argument('--output', type=Path, required=True)
        if name == 'encode-text':
            p.add_argument('prompts', nargs='+')
        else:
            p.add_argument('image', type=Path)
        if name == 'detect':
            p.add_argument('--embeddings', type=Path, required=True)
            p.add_argument('--confidence', type=float, default=.25)
            p.add_argument('--iou', type=float, default=.7)
            p.add_argument('--image-size', type=int, default=640)
        if name == 'segment':
            p.add_argument('--boxes', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        execute(args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


def execute(args):
    if args.command == 'setup-weights':
        setup_weights(args.weights_dir, speech=args.speech)
        return
    if args.command == 'demo':
        from .demo.server import serve
        serve(host=args.host, port=args.port, camera=args.camera, weights_dir=args.weights_dir,
              clip_variant=args.clip_variant, clip_checkpoint=args.clip_checkpoint,
              detector_variant=args.detector_variant, detector_checkpoint=args.detector_checkpoint,
              segmenter_variant=args.segmenter_variant, segmenter_checkpoint=args.segmenter_checkpoint,
              segmenter_program_dir=args.segmenter_program_dir)
        return
    options = dict(weights_dir=args.weights_dir, device=args.device, checkpoint=args.checkpoint,
                   variant=args.variant, program_dir=getattr(args, 'segmenter_program_dir', None))
    if args.command == 'inspect':
        stage = load_stage(args.model, **options)
        print(stage.model)
        parameters = sum(p.numel() for p in stage.model.parameters())
        print(json.dumps({**stage.metadata, 'sha256':sha256(stage.checkpoint), 'parameters':parameters, 'source':inspect.getfile(type(stage.model))}, indent=2))
        return
    import numpy as np
    inputs = [getattr(args, name, None) for name in ('image', 'embeddings', 'boxes', 'checkpoint')]
    if args.command == 'detect' and args.variant == 'xnnpack_int8':
        from models.yolo_world_v2_small.xnnpack_int8.loader import PROGRAMS, program_dir
        directory = program_dir(args.weights_dir)
        inputs.extend(directory / name for name in ('manifest.json', *PROGRAMS.values()))
    if args.command == 'segment' and args.variant in (INT8_VARIANT, PRUNED_INT8_VARIANT):
        from models.efficientvit_sam_l0.int8_stage3_stage4.loader import program_paths
        programs = program_paths(args.segmenter_program_dir, args.weights_dir, variant=args.variant)
        inputs.extend(programs.values())
        if args.variant == PRUNED_INT8_VARIANT:
            inputs.append(programs[3].with_name('manifest.json'))
    args.output = validate_output_path(args.output, weights_dir=args.weights_dir, inputs=inputs)
    if args.command == 'encode-text':
        labels = [p.strip() for p in args.prompts]
        features = load_stage('clip', **options).encode(labels).cpu().numpy()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('wb') as stream: np.savez_compressed(stream, embeddings=features, labels=np.asarray(labels))
    else:
        with Image.open(args.image) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
        if args.command == 'detect':
            with np.load(args.embeddings, allow_pickle=False) as data:
                detections = load_stage('detector', **options).detect(image, data['embeddings'], data['labels'].tolist(), args.confidence, args.iou, args.image_size)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(detections, indent=2)+'\n')
        elif args.command == 'segment':
            data = json.loads(args.boxes.read_text())
            if 'image_size' in data and data['image_size'] != list(image.size):
                raise ValueError('Boxes image_size does not match the input image')
            result = load_stage('segmenter', **options).segment(image, data['boxes'])
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open('wb') as stream: np.savez_compressed(stream, **result)
    print(f'Saved {args.output}')

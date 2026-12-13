import argparse
import inspect
import json
from pathlib import Path

from PIL import Image, ImageOps

from models.efficientvit_sam_l0.int8_stage3_stage4 import INT8_VARIANT, PRUNED_INT8_VARIANT
from models.storage import setup_weights, sha256, validate_output_path
from .pipeline import (PIPELINE_VARIANTS, VARIANTS, default_pruned_checkpoint, load_models,
                       load_stage, render_overlay, segment_image)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Independent editable text, detection, and segmentation models')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ['encode-text', 'detect', 'segment', 'run', 'video', 'inspect', 'setup-weights', 'demo']:
        p = sub.add_parser(name)
        p.add_argument('--weights-dir', type=Path)
        if name == 'demo':
            p.add_argument('--clip-variant', choices=VARIANTS['clip'], default=PIPELINE_VARIANTS['clip'])
            p.add_argument('--host', default='127.0.0.1')
            p.add_argument('--port', type=int, default=8766)
            p.add_argument('--camera', type=int, default=0)
            continue
        if name == 'setup-weights':
            from models.pipeline_bundle import BUNDLE
            p.add_argument('--pipeline', nargs='?', const=BUNDLE, metavar='ZIP_OR_HTTPS_URL',
                           help=f'Install or verify the optimized v1 models (default archive: {BUNDLE})')
            p.add_argument('--speech', action='store_true', help='Also download the optional speech model')
            continue
        p.add_argument('--device', default='cpu')
        if name not in ('run', 'video'): p.add_argument('--checkpoint', type=Path)
        if name in ['detect', 'segment', 'run']: p.add_argument('image', type=Path)
        if name == 'encode-text': p.add_argument('prompts', nargs='+')
        if name == 'run':
            source = p.add_mutually_exclusive_group(required=True)
            source.add_argument('prompt', nargs='?')
            source.add_argument('--stream', action='store_true',
                                help='Read the latest prompt from stdin and write a binary mask for each result')
            p.add_argument('--legacy-marked-input', action='store_true')
        if name == 'video':
            p.add_argument('prompt', nargs='?', help='Initial prompt for the live camera')
            p.add_argument('--camera', type=int, default=0)
        if name in ('run', 'video'):
            for stage, variants in VARIANTS.items():
                p.add_argument(f'--{stage}-checkpoint', type=Path)
                default = PIPELINE_VARIANTS['clip'] if stage == 'clip' else 'baseline'
                p.add_argument(f'--{stage}-variant', choices=variants, default=default)
        else:
            p.add_argument('--variant', default='baseline')
        if name in ('run', 'video', 'segment', 'inspect'):
            p.add_argument('--segmenter-program-dir', type=Path)
        if name == 'detect': p.add_argument('--embeddings', type=Path, required=True)
        if name == 'segment': p.add_argument('--boxes', type=Path, required=True)
        if name in ['detect', 'run', 'video']:
            p.add_argument('--confidence', type=float, default=.25)
            p.add_argument('--iou', type=float, default=.7)
            p.add_argument('--image-size', type=int, default=640)
        if name == 'inspect': p.add_argument('model', choices=['clip','detector','segmenter'])
        elif name != 'video': p.add_argument('--output', type=Path, default=Path('mask.png') if name == 'run' else None, required=name != 'run')
    args = parser.parse_args(argv)
    try:
        execute(args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


def execute(args):
    if args.command == 'setup-weights':
        setup_weights(args.weights_dir, speech=args.speech)
        if args.pipeline is not None:
            from models.pipeline_bundle import install
            install(args.pipeline, args.weights_dir)
        return
    if args.command == 'demo':
        from .demo.server import serve
        serve(host=args.host, port=args.port, camera=args.camera, weights_dir=args.weights_dir,
              clip_variant=args.clip_variant)
        return
    options = dict(weights_dir=args.weights_dir, device=args.device)
    if args.command not in ('run', 'video'):
        options.update(checkpoint=args.checkpoint, variant=args.variant,
                       program_dir=getattr(args, 'segmenter_program_dir', None))
    if args.command == 'inspect':
        stage = load_stage(args.model, **options)
        print(stage.model)
        print(json.dumps({**stage.metadata, 'sha256':sha256(stage.checkpoint), 'parameters':sum(p.numel() for p in stage.model.parameters()), 'source':inspect.getfile(type(stage.model))}, indent=2))
        return
    import numpy as np
    if args.command == 'video':
        raise ValueError('The legacy video pipeline is unavailable. Use tinysegment demo for live input.')
    if args.command == 'run':
        if args.stream or args.legacy_marked_input:
            raise ValueError('The current image pipeline requires a single prompt and an unmarked image')
        model_options = dict(options, clip_checkpoint=args.clip_checkpoint,
                             detector_checkpoint=args.detector_checkpoint, segmenter_checkpoint=args.segmenter_checkpoint,
                             clip_variant=args.clip_variant, detector_variant=args.detector_variant,
                             segmenter_variant=args.segmenter_variant, segmenter_program_dir=args.segmenter_program_dir)
        inference_options = dict(confidence=args.confidence, iou=args.iou, image_size=args.image_size)
    inputs = [getattr(args, attribute, None) for attribute in
              ['image', 'embeddings', 'boxes', 'checkpoint', 'clip_checkpoint',
               'detector_checkpoint', 'segmenter_checkpoint']]
    if args.command in ('encode-text', 'run'):
        variant = args.variant if args.command == 'encode-text' else args.clip_variant
        checkpoint = args.checkpoint if args.command == 'encode-text' else args.clip_checkpoint
        if variant in ('xnnpack_int8', 'pruned_xnnpack_int8'):
            from models.clip_vit_b32.xnnpack_int8.loader import PROGRAM, TOKEN, bundle_directory
            directory = bundle_directory(variant, args.weights_dir, checkpoint)
            inputs.extend(directory / name for name in ('manifest.json', PROGRAM, TOKEN))
        if variant in ('tinyclip', 'tinyclip_int8') and checkpoint is None:
            from models.clip_vit_b32.tinyclip.loader import managed_checkpoint
            inputs.append(managed_checkpoint(args.weights_dir))
        if variant == 'tinyclip_int8':
            from models.clip_vit_b32.tinyclip_int8.loader import PROGRAMS, program_dir
            inputs.extend(program_dir(args.weights_dir) / name for name in ('manifest.json', *PROGRAMS))
    if (args.command == 'detect' and args.variant == 'xnnpack_int8'
            or args.command == 'run' and args.detector_variant == 'xnnpack_int8'):
        from models.yolo_world_v2_small.xnnpack_int8.loader import PROGRAMS, program_dir
        inputs.extend(program_dir(args.weights_dir) / name for name in ('manifest.json', *PROGRAMS.values()))
    if args.command in ('segment', 'run'):
        variant = args.variant if args.command == 'segment' else args.segmenter_variant
        if variant in (INT8_VARIANT, PRUNED_INT8_VARIANT):
            from models.efficientvit_sam_l0.int8_stage3_stage4.loader import program_paths
            paths = program_paths(args.segmenter_program_dir, args.weights_dir, variant=variant)
            inputs.extend(paths.values())
            if variant == PRUNED_INT8_VARIANT:
                inputs.append(paths[3].with_name('manifest.json'))
                if args.command == 'run' and args.segmenter_checkpoint is None:
                    inputs.append(default_pruned_checkpoint(args.weights_dir))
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
        else:
            if not args.prompt.strip():
                raise ValueError('Text prompt must not be empty')
            text, detector, segmenter = load_models(**model_options)
            labels = (args.prompt.strip(),)
            detections, result = segment_image(image, labels, text.encode(labels), detector, segmenter,
                                               **inference_options)
            output = render_overlay(image, detections['boxes'], result['combined_mask'])
            args.output.parent.mkdir(parents=True, exist_ok=True)
            output.save(args.output, format='PNG')
            print(f"{len(detections['boxes'])} detection(s). Saved {args.output}", flush=True)
            return
    print(f'Saved {args.output}')

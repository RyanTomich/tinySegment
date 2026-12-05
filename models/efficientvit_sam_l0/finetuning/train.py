"""Fine-tune the two deployed INT8 entry blocks on the structurally pruned SAM."""
import argparse
import json
import math
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch
from tqdm import tqdm

from models.coco import TRAIN_ANNOTATIONS_SHA256, data_root, eligible, read_image
from models.efficientvit_sam_l0.int8_stage3_stage4.build import capture, entry, folded_block
from models.efficientvit_sam_l0.int8_stage3_stage4.loader import program_paths
from models.efficientvit_sam_l0.pruned.calibration import low_res_target
from models.efficientvit_sam_l0.pruned.importance import mask_logits, task_loss
from models.efficientvit_sam_l0.pruned.loader import load_segmenter
from models.storage import sha256


def prepare_blocks(stage, rgb):
    from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
        XNNPACKQuantizer, get_symmetric_quantization_config,
    )
    from torchao.quantization.pt2e.quantize_pt2e import prepare_qat_pt2e

    stage.model.requires_grad_(False)
    # Capture both shapes before changing the encoder. Train float parameters through fake INT8.
    examples = {index: (capture(stage, rgb, index)[0].clone(),) for index in (3, 4)}
    stage.predictor.reset_image()
    blocks = {}
    for index, example in examples.items():
        block = folded_block(entry(stage, index)).requires_grad_(True)
        graph = torch.export.export(block, example).module()
        config = get_symmetric_quantization_config(is_qat=True, is_per_channel=True)
        blocks[index] = prepare_qat_pt2e(graph, XNNPACKQuantizer().set_global(config))
        stage.model.image_encoder.backbone.stages[index].op_list[0] = blocks[index]
    return blocks, examples


def train_image(stage, rgb, coco, anns, chunk_size, optimizer, device):
    from segment_anything.utils.transforms import ResizeLongestSide

    model, predictor = stage.model, stage.predictor
    x = model.transform(np.array(rgb)).unsqueeze(0).to(device)
    optimizer.zero_grad(set_to_none=True)
    embedding = model.image_encoder(x)
    height, width = rgb.height, rgb.width
    predictor.original_size = (height, width)
    predictor.input_size = ResizeLongestSide.get_preprocess_shape(height, width, model.image_size[0])
    # Accumulate decoder gradients in chunks and backpropagate through the encoder once.
    decoder_input = embedding.detach().requires_grad_(True)
    for start in range(0, len(anns), chunk_size):
        chunk = anns[start:start + chunk_size]
        boxes = torch.tensor([ann['bbox'] for ann in chunk], dtype=torch.float32)
        boxes[:, 2:] += boxes[:, :2]
        boxes = predictor.apply_boxes_torch(boxes).to(device)
        masks = np.stack([coco.annToMask(ann) for ann in chunk])
        target, valid = low_res_target(masks, predictor.input_size)
        logits = mask_logits(model, decoder_input, boxes)
        loss = task_loss(logits, target.to(device), valid.to(device), reduce=False).sum() / len(anns)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite training loss')
        loss.backward()
    embedding.backward(decoder_input.grad)
    optimizer.step()


def publish(stage, blocks, examples, output, details):
    from models.efficientvit_sam_l0.int8_stage3_stage4.export import lower_prepared_block

    with TemporaryDirectory(dir=output) as tmp:
        bundle = Path(tmp) / 'bundle'
        bundle.mkdir()
        # Frozen weights come from the original pruned model. Both trained blocks live in the PTEs.
        checkpoint = bundle / 'model.pt'
        shutil.copyfile(stage.checkpoint, checkpoint)
        digest = sha256(checkpoint)
        if digest != details['checkpoint_sha256']:
            raise ValueError('Source checkpoint changed during fine-tuning')
        programs = {}
        for index, path in program_paths(bundle).items():
            program = lower_prepared_block(blocks[index].cpu(), examples[index])
            with path.open('xb') as stream:
                program.write_to_file(stream)
            programs[path.name] = sha256(path)
        manifest = {'checkpoint_sha256': digest, 'programs': programs}
        (bundle / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        (bundle / 'training.json').write_text(json.dumps(details, indent=2) + '\n')
        bundle.rename(output / 'bundle')


def train(args):
    from pycocotools.coco import COCO

    output = args.output.expanduser()
    if output.exists():
        raise FileExistsError(f'Choose a new run directory: {output}')
    root = args.coco_root.expanduser()
    annotations = root / 'annotations/instances_train2017.json'
    if sha256(annotations) != TRAIN_ANNOTATIONS_SHA256:
        raise ValueError(f'Expected official COCO train2017 annotations at {annotations}')
    coco = COCO(str(annotations))
    selection = {i: [a for a in anns if eligible(a)] for i, anns in coco.imgToAnns.items()}
    ids = sorted(i for i, anns in selection.items() if anns)
    random.Random(args.seed).shuffle(ids)
    ids = ids[:args.limit_images]
    if not ids:
        raise ValueError('No eligible training images')

    def image_for(i):
        info = coco.imgs[i]
        return read_image(root / 'train2017' / info['file_name'], info)

    torch.manual_seed(args.seed)
    stage = load_segmenter(checkpoint=args.checkpoint)
    blocks, examples = prepare_blocks(stage, image_for(ids[0]))
    stage.model.to(args.device)
    optimizer = torch.optim.AdamW((p for p in stage.model.parameters() if p.requires_grad), lr=args.lr)
    config = dict(checkpoint_sha256=stage.metadata['pruned']['sha256'], annotations_sha256=TRAIN_ANNOTATIONS_SHA256,
                  seed=args.seed, limit_images=args.limit_images, epochs=args.epochs, lr=args.lr,
                  box_chunk=args.box_chunk)
    completed, instances = 0, 0
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=True)
        if saved['config'] != config:
            raise ValueError('Resume checkpoint uses a different dataset, model or training configuration')
        for index, block in blocks.items():
            block.load_state_dict(saved['blocks'][index])
        optimizer.load_state_dict(saved['optimizer'])
        completed, instances = saved['completed'], saved['instances']
    output.mkdir(parents=True, exist_ok=False)

    def save_progress():
        temporary = output / 'progress.tmp'
        torch.save(dict(config=config, blocks={i: b.state_dict() for i, b in blocks.items()},
                        optimizer=optimizer.state_dict(), completed=completed, instances=instances), temporary)
        temporary.replace(output / 'progress.pt')

    for epoch in range(completed // len(ids), args.epochs):
        ordered = ids.copy()
        random.Random(args.seed + epoch + 1).shuffle(ordered)
        offset = completed % len(ids)
        for image_id in tqdm(ordered[offset:], initial=offset, total=len(ids), desc=f'Epoch {epoch + 1}'):
            anns = selection[image_id]
            train_image(stage, image_for(image_id), coco, anns, args.box_chunk, optimizer, args.device)
            completed += 1
            instances += len(anns)
            if completed % args.save_every == 0:
                save_progress()
    save_progress()
    publish(stage, blocks, examples, output, dict(config, image_visits=completed, instance_visits=instances))
    print(f'Model bundle: {output / "bundle"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Original structurally pruned model.pt')
    parser.add_argument('--output', type=Path, required=True, help='New run directory')
    parser.add_argument('--coco-root', type=Path, default=data_root())
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--box-chunk', type=int, default=4)
    parser.add_argument('--limit-images', type=int, help='Seeded pilot subset of training images')
    parser.add_argument('--save-every', type=int, default=500, help='Checkpoint interval in images')
    parser.add_argument('--resume', type=Path, help='Resume progress.pt into a new output directory')
    args = parser.parse_args()
    if min(args.epochs, args.box_chunk, args.save_every) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('epochs, box-chunk, save-every, and learning rate must be positive')
    if args.limit_images is not None and args.limit_images < 1:
        parser.error('limit-images must be positive')
    train(args)


if __name__ == '__main__':
    main()

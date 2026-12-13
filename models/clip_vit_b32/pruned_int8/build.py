"""Prune the CLIP text tower to six inherited blocks, distill it, then quantize INT8.

Uniform depth pruning keeps every other residual block of the original 12-layer
ViT-B/32 text encoder (layers 0, 2, 4, 6, 8, 10). Width stays 512 and the MLP
stays 2048, so the surviving weights are copied rather than sliced. The student
is then trained to match the frozen baseline's normalized text vectors. The
integer artifact uses the same per-row INT8 scheme as ``int8``.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import torch
import torch.nn.functional as F

from models.clip_vit_b32.text_quant.build import breakdown, min_cosine, resident_bytes, token_batch
from models.clip_vit_b32.text_quant.model import LAYERS, TextTower, quantize_tower
from models.clip_vit_b32.tinyclip_int8.rewrite import linear_attention_from
from models.storage import sha256, variant_artifacts

VARIANT = 'pruned_int8'
FILENAME = 'text-int8.pt'
KEPT_LAYERS = (0, 2, 4, 6, 8, 10)
MLP_WIDTH = 2048

# COCO class names. Each name is also trained as "a photo of a {name}".
NAMES = (
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush',
)
# Spoken nouns that are not COCO classes. Distillation does not train on these.
HOLDOUT = (
    'keys', 'wallet', 'headphones', 'sunglasses', 'coffee mug', 'notebook', 'water bottle',
    'houseplant', 'my keys', 'a photo of a wallet',
)


def training_prompts():
    prompts = []
    for name in NAMES:
        prompts.append(name)
        prompts.append(f'a photo of a {name}')
    return prompts


def inherit_layers(student, clip_model, keep):
    """Copy the token table and the selected residual blocks into an FP32 tower."""
    if student.bits is not None:
        raise ValueError('inherit_layers fills an unquantized tower')
    if len(student.transformer) != len(keep):
        raise ValueError(f'student has {len(student.transformer)} blocks, not {len(keep)}')
    if clip_model.transformer.layers != LAYERS:
        raise ValueError('baseline CLIP text tower does not match ViT-B/32')
    with torch.no_grad():
        student.token_embedding.weight.copy_(clip_model.token_embedding.weight.detach())
        student.positional_embedding.copy_(clip_model.positional_embedding.detach())
        student.ln_final.load_state_dict(clip_model.ln_final.state_dict())
        student.proj.weight.copy_(clip_model.text_projection.detach().T)
        blocks = clip_model.transformer.resblocks
        for dest, index in zip(student.transformer, keep, strict=True):
            src = blocks[index]
            dest.attn = linear_attention_from(src.attn)
            dest.ln_1.load_state_dict(src.ln_1.state_dict())
            dest.ln_2.load_state_dict(src.ln_2.state_dict())
            dest.mlp.c_fc.load_state_dict(src.mlp.c_fc.state_dict())
            dest.mlp.c_proj.load_state_dict(src.mlp.c_proj.state_dict())
    return student


def _batches(prompts, batch_size):
    tokens = token_batch(prompts)
    return [tokens[start:start + batch_size] for start in range(0, tokens.shape[0], batch_size)]


@torch.inference_mode()
def _normalized(model, batches):
    rows = [F.normalize(model.encode_text(batch).float(), dim=-1) for batch in batches]
    return torch.cat(rows, dim=0)


def distill(student, teacher, prompts, holdout, watch, *, epochs, batch_size, learning_rate):
    """Match the frozen baseline's normalized text vectors.

    Holdout nouns are logged and never trained on. The kept weights are the epoch
    with the highest minimum cosine on the training prompts. Holdout similarity
    flattens early, so selecting on it keeps an under-trained tower.
    """
    train_batches = _batches(prompts, batch_size)
    holdout_batches = _batches(holdout, batch_size)
    watch_batches = _batches(watch, batch_size)
    teacher.eval()
    with torch.inference_mode():
        targets = _normalized(teacher, train_batches)
        teacher_holdout = _normalized(teacher, holdout_batches)
        teacher_watch = _normalized(teacher, watch_batches)
    targets = targets.clone()
    target_batches = []
    offset = 0
    for batch in train_batches:
        target_batches.append(targets[offset:offset + batch.shape[0]])
        offset += batch.shape[0]
    optimizer = torch.optim.AdamW(student.parameters(), lr=learning_rate, weight_decay=0.01)
    best_state = {key: value.detach().clone() for key, value in student.state_dict().items()}
    best_train = -1.0
    history = []
    for epoch in range(epochs):
        student.train()
        for batch, target in zip(train_batches, target_batches, strict=True):
            optimizer.zero_grad(set_to_none=True)
            predicted = F.normalize(student.encode_text(batch).float(), dim=-1)
            loss = F.mse_loss(predicted, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
        student.eval()
        with torch.inference_mode():
            train_similarity = F.cosine_similarity(targets, _normalized(student, train_batches), dim=-1)
            holdout_similarity = F.cosine_similarity(teacher_holdout, _normalized(student, holdout_batches), dim=-1)
            watch_similarity = F.cosine_similarity(teacher_watch, _normalized(student, watch_batches), dim=-1)
        train_cosine = float(train_similarity.min())
        holdout_cosine = float(holdout_similarity.min())
        watched = {name: float(value) for name, value in zip(watch, watch_similarity, strict=True)}
        history.append({'epoch': epoch + 1, 'train_min_cosine': train_cosine,
                        'train_mean_cosine': float(train_similarity.mean()),
                        'holdout_min_cosine': holdout_cosine,
                        'holdout_mean_cosine': float(holdout_similarity.mean()),
                        'watch_cosine': watched})
        watch_text = ' '.join(f'{name} {value:.4f}' for name, value in watched.items())
        print(f'epoch {epoch + 1} train min {train_cosine:.4f} mean {float(train_similarity.mean()):.4f} '
              f'holdout min {holdout_cosine:.4f} mean {float(holdout_similarity.mean()):.4f} {watch_text}', flush=True)
        if train_cosine > best_train:
            best_train = train_cosine
            best_state = {key: value.detach().clone() for key, value in student.state_dict().items()}
        if train_cosine >= 0.995 and min(watched.values()) >= 0.995:
            break
    student.load_state_dict(best_state)
    student.eval()
    return history


def train(weights_dir=None, *, epochs=60, batch_size=16, learning_rate=2e-5):
    """Inherit six blocks and distill them onto the baseline text vectors."""
    from models.clip_vit_b32.baseline.loader import load_text_encoder
    torch.set_num_threads(4)
    stage = load_text_encoder(weights_dir=weights_dir, device='cpu')
    teacher = stage.model.eval()
    student = TextTower(layers=len(KEPT_LAYERS), mlp_width=MLP_WIDTH)
    inherit_layers(student, teacher, KEPT_LAYERS)
    student.eval()
    prompts = training_prompts()
    inherited = min_cosine(
        _normalized(teacher, _batches(prompts, batch_size)),
        _normalized(student, _batches(prompts, batch_size)))
    print(f'inherited min cosine {inherited:.4f} on {len(prompts)} prompts', flush=True)
    history = distill(student, teacher, prompts, HOLDOUT, ('person', 'bus', 'car'), epochs=epochs,
                      batch_size=batch_size, learning_rate=learning_rate)
    scored = list(dict.fromkeys([*prompts, *HOLDOUT, 'person', 'bus', 'car']))
    reference = _normalized(teacher, _batches(scored, batch_size))
    distilled = min_cosine(reference, _normalized(student, _batches(scored, batch_size)))
    return stage, student, {
        'prompts': prompts,
        'inherited_cosine': inherited,
        'distilled_cosine': distilled,
        'history': history,
        'reference': reference,
        'scored_batches': _batches(scored, batch_size),
    }


def publish(state, manifest, variant, filename, weights_dir=None, replace=False):
    """Write one artifact directory. ``replace`` removes a previous build of the same variant."""
    destination = variant_artifacts(variant, weights_dir, stage='clip')
    if replace and destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.build-', dir=destination.parent) as temporary:
        bundle = Path(temporary) / 'quant'
        bundle.mkdir()
        artifact = bundle / filename
        torch.save(state, artifact)
        manifest = dict(manifest)
        manifest['resident_bytes'] = resident_bytes(state)
        manifest['breakdown'] = breakdown(state)
        manifest['artifact'] = {'file': filename, 'sha256': sha256(artifact), 'bytes': artifact.stat().st_size}
        (bundle / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        try:
            bundle.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            from .loader import read_manifest
            if read_manifest(destination) != manifest:
                raise FileExistsError(
                    f'A different {variant} build exists at {destination}. Use a separate weights root.')
    return destination


def build(weights_dir=None, *, epochs=60, batch_size=16, learning_rate=2e-5):
    stage, student, trained = train(weights_dir, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate)
    quantized = quantize_tower(student, 8).eval()
    quantized_cosine = min_cosine(trained['reference'], _normalized(quantized, trained['scored_batches']))
    manifest = {
        'bits': 8,
        'kept_layers': list(KEPT_LAYERS),
        'mlp_width': MLP_WIDTH,
        'checkpoint_sha256': sha256(stage.checkpoint),
        'training_prompts': trained['prompts'],
        'holdout_prompts': list(HOLDOUT),
        'inherited_cosine': trained['inherited_cosine'],
        'distilled_cosine': trained['distilled_cosine'],
        'quantized_cosine': quantized_cosine,
        'epochs_ran': len(trained['history']),
        'history': trained['history'],
    }
    destination = publish(quantized.state_dict(), manifest, VARIANT, FILENAME, weights_dir)
    print(f'{VARIANT} distilled cosine {trained["distilled_cosine"]:.4f}, quantized cosine {quantized_cosine:.4f}',
          flush=True)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights-dir', type=Path)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    args = parser.parse_args()
    print(build(args.weights_dir, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate))

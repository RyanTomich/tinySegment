"""Load TinyCLIP ViT-39M/16 Text-19M as a CLIP text stage."""
import json
from pathlib import Path

import torch

from models.clip_vit_b32.baseline.loader import TextEncoder
from models.clip_vit_b32.tinyclip.model import TinyCLIP
from models.stage import device_for
from models.storage import same_file, sha256, variant_artifacts

VARIANT = 'tinyclip'
_MANIFEST = json.loads((Path(__file__).parent / 'manifest.json').read_text())


def managed_checkpoint(weights_dir=None):
    return variant_artifacts(VARIANT, weights_dir, stage='clip') / _MANIFEST['file']


def checkpoint_file(weights_dir=None, checkpoint=None):
    managed = managed_checkpoint(weights_dir)
    path = Path(checkpoint).expanduser() if checkpoint else managed
    if not path.is_file():
        raise FileNotFoundError(
            f'Missing TinyCLIP checkpoint: {path}. Run tinysegment setup-weights --tinyclip or provide --checkpoint.')
    if checkpoint is None or same_file(path, managed):
        actual = sha256(path)
        if actual != _MANIFEST['sha256']:
            raise ValueError(f'TinyCLIP checkpoint checksum mismatch: {path}')
    return path.resolve()


def state_dict(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    weights = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
    cleaned = {}
    for key, value in weights.items():
        parts = key.split('.')
        if len(parts) > 1 and parts[1] == 'module':
            del parts[1]
        cleaned['.'.join(parts)] = value.float()
    return cleaned


def load_text_encoder(*, weights_dir=None, checkpoint=None, device='cpu'):
    selected = device_for(device)
    path = checkpoint_file(weights_dir, checkpoint)
    model = TinyCLIP()
    missing, unexpected = model.load_state_dict(state_dict(path), strict=False)
    # PyTorch stores a non-persistent-in-the-checkpoint flag on MultiheadAttention.
    missing = [key for key in missing if not key.endswith('._qkv_same_embed_dim')]
    if missing or unexpected:
        raise ValueError(f'Incompatible TinyCLIP checkpoint {path}: missing {missing}, unexpected {unexpected}')
    stage = TextEncoder(model, path, 'clip')
    stage.metadata.update(variant=VARIANT, weights={'file': _MANIFEST['file'], 'sha256': _MANIFEST['sha256'],
                                                    'url': _MANIFEST['url']})
    stage.image_preprocess = _image_preprocess(model._image_encoder.visual.input_resolution)
    model.to(selected)
    return stage


def _image_preprocess(size):
    """OpenAI CLIP image normalization at TinyCLIP's 224 input."""
    from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToTensor
    return Compose([
        Resize(size, interpolation=InterpolationMode.BICUBIC),
        CenterCrop(size),
        lambda image: image.convert('RGB'),
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])

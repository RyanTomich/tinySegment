"""Load the depth-pruned FP32 CLIP text encoder."""
import json
from pathlib import Path

import torch

from models.clip_vit_b32.baseline.loader import TextEncoder
from models.clip_vit_b32.text_quant.model import LAYERS, TextTower
from models.stage import device_for
from models.storage import sha256, variant_artifacts

VARIANT = 'pruned'
FILENAME = 'text-fp32.pt'
BUILD = 'python -m models.clip_vit_b32.pruned.build'


def artifact_dir(weights_dir=None, checkpoint=None):
    if checkpoint:
        path = Path(checkpoint).expanduser()
        return path.resolve() if path.is_dir() else path.resolve().parent
    return variant_artifacts(VARIANT, weights_dir, stage='clip')


def read_manifest(directory):
    path = Path(directory) / 'manifest.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Build with {BUILD}')
    manifest = json.loads(path.read_text())
    artifact = Path(directory) / FILENAME
    entry = manifest['artifact']
    if entry['file'] != FILENAME or not artifact.is_file():
        raise FileNotFoundError(f'Missing CLIP text artifact {artifact}. Build with {BUILD}')
    if entry['sha256'] != sha256(artifact) or entry['bytes'] != artifact.stat().st_size:
        raise ValueError(f'CLIP text artifact checksum mismatch: {FILENAME}')
    kept = manifest['kept_layers']
    if len(kept) >= LAYERS or any(index < 0 or index >= LAYERS for index in kept):
        raise ValueError(f'Pruned CLIP manifest kept layers are not a subset of {LAYERS}')
    if manifest.get('bits') not in (None, 32):
        raise ValueError(f'Expected an FP32 pruned CLIP artifact, found bits {manifest.get("bits")}')
    return manifest


def load_text_encoder(*, weights_dir=None, checkpoint=None, device='cpu'):
    selected = device_for(device)
    directory = artifact_dir(weights_dir, checkpoint).resolve()
    if not (directory / FILENAME).is_file():
        raise FileNotFoundError(f'Missing CLIP text artifact {directory / FILENAME}. Build with {BUILD}')
    manifest = read_manifest(directory)
    state = torch.load(directory / FILENAME, map_location='cpu', weights_only=True)
    model = TextTower(layers=len(manifest['kept_layers']), mlp_width=manifest['mlp_width'])
    model.load_state_dict(state)
    artifact = directory / FILENAME
    stage = TextEncoder(model, artifact, 'clip')
    stage.metadata.update(variant=VARIANT, bits=32, artifact_bytes=manifest['artifact']['bytes'],
                          resident_bytes=manifest['resident_bytes'], breakdown=manifest['breakdown'],
                          checkpoint_sha256=manifest['checkpoint_sha256'],
                          kept_layers=list(manifest['kept_layers']))
    model.to(selected)
    return stage

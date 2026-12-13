"""Load a weight-only INT8 or INT16 CLIP text artifact."""
import json
from pathlib import Path

import torch

from models.clip_vit_b32.baseline.loader import TextEncoder
from models.clip_vit_b32.text_quant.build import ARTIFACT
from models.clip_vit_b32.text_quant.model import TextTower
from models.stage import device_for
from models.storage import sha256, variant_artifacts

BUILD = {8: 'python -m models.clip_vit_b32.int8.build', 16: 'python -m models.clip_vit_b32.int16.build'}


def artifact_dir(variant, weights_dir=None, checkpoint=None):
    if checkpoint:
        path = Path(checkpoint).expanduser()
        return path.resolve() if path.is_dir() else path.resolve().parent
    return variant_artifacts(variant, weights_dir, stage='clip')


def read_manifest(directory, bits):
    path = Path(directory) / 'manifest.json'
    filename = ARTIFACT[bits]
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Build with {BUILD[bits]}')
    manifest = json.loads(path.read_text())
    artifact = Path(directory) / filename
    entry = manifest['artifact']
    if entry['file'] != filename or not artifact.is_file():
        raise FileNotFoundError(f'Missing CLIP text artifact {artifact}. Build with {BUILD[bits]}')
    if entry['sha256'] != sha256(artifact) or entry['bytes'] != artifact.stat().st_size:
        raise ValueError(f'CLIP text artifact checksum mismatch: {filename}')
    return manifest


def load_text_encoder(variant, bits, *, weights_dir=None, checkpoint=None, device='cpu'):
    selected = device_for(device)
    directory = artifact_dir(variant, weights_dir, checkpoint).resolve()
    filename = ARTIFACT[bits]
    if not (directory / filename).is_file():
        raise FileNotFoundError(f'Missing CLIP text artifact {directory / filename}. Build with {BUILD[bits]}')
    manifest = read_manifest(directory, bits)
    state = torch.load(directory / filename, map_location='cpu', weights_only=True)
    model = TextTower(bits)
    model.load_state_dict(state)
    artifact = directory / filename
    stage = TextEncoder(model, artifact, 'clip')
    stage.metadata.update(variant=variant, bits=bits, artifact_bytes=manifest['artifact']['bytes'],
                          resident_bytes=manifest['resident_bytes'], breakdown=manifest['breakdown'],
                          checkpoint_sha256=manifest['checkpoint_sha256'])
    model.to(selected)
    return stage

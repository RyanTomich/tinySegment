"""Load the XNNPACK INT8 CLIP text encoder.

The program stores per-channel INT8 weights and quantizes activations dynamically.
Static activation scales made distinct prompts identical.
"""
import json
from pathlib import Path

import torch
from torch import nn

from models.clip_vit_b32.baseline.loader import TextEncoder
from models.clip_vit_b32.text_quant.model import CONTEXT, VOCAB, WIDTH
from models.clip_vit_b32.text_quant.quantize import QuantizedEmbedding
from models.storage import sha256, variant_artifacts
from . import VARIANT

PROGRAM = 'text-int8.pte'
TOKEN = 'token-int8.pt'


def program_dir(weights_dir=None, *, variant=VARIANT):
    return variant_artifacts(variant, weights_dir, stage='clip')


def bundle_directory(variant, weights_dir=None, checkpoint=None):
    if checkpoint is None:
        return program_dir(weights_dir, variant=variant).resolve()
    path = Path(checkpoint).expanduser().resolve()
    return path if path.is_dir() else path.parent


def read_manifest(directory, *, variant=VARIANT):
    build = f'python -m models.clip_vit_b32.{variant}.build'
    path = Path(directory) / 'manifest.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Build with {build}')
    manifest = json.loads(path.read_text())
    # The original twelve-layer bundles predate the variant field.
    if manifest.get('variant', VARIANT) != variant:
        raise ValueError(f'Expected a {variant} CLIP program in {directory}')
    files = {PROGRAM: manifest['programs'][PROGRAM], TOKEN: manifest['token_table']}
    for filename, entry in files.items():
        artifact = Path(directory) / filename
        if not artifact.is_file():
            raise FileNotFoundError(f'Missing CLIP INT8 program {artifact}. Build with {build}')
        if entry['sha256'] != sha256(artifact) or entry['bytes'] != artifact.stat().st_size:
            raise ValueError(f'CLIP INT8 program checksum mismatch: {filename}')
    return manifest


class CompiledText(nn.Module):
    """Per-row INT8 token table plus a dynamically quantized text body."""

    def __init__(self, program_path, token_path):
        super().__init__()
        try:
            from executorch.runtime import Runtime
        except ImportError as exc:
            raise RuntimeError('Install ExecuTorch to use compiled CLIP') from exc
        self.program = Runtime.get().load_program(str(program_path))
        self.method = self.program.load_method('forward')
        blob = torch.load(token_path, map_location='cpu', weights_only=True)
        self.token_embedding = QuantizedEmbedding(VOCAB, WIDTH, 8)
        with torch.no_grad():
            self.token_embedding.codes.copy_(blob['codes'])
            self.token_embedding.scale.copy_(blob['scale'])
        self.positional_embedding = nn.Parameter(blob['positional_embedding'].float())
        if tuple(self.positional_embedding.shape) != (CONTEXT, WIDTH):
            raise ValueError(f'Unexpected positional embedding shape {tuple(self.positional_embedding.shape)}')

    def encode_text(self, tokens):
        outputs = []
        for row_index in range(tokens.shape[0]):
            row = tokens[row_index:row_index + 1]
            hidden = self.token_embedding(row) + self.positional_embedding
            eot = row.argmax(dim=-1)
            result = self.method.execute((hidden.contiguous(), eot.contiguous()))
            output = result[0] if isinstance(result, (list, tuple)) else result
            outputs.append(output.clone())
        return torch.cat(outputs, dim=0)


class Int8TextEncoder(TextEncoder):
    def tokenize(self, prompts):
        import clip
        if not prompts or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
            raise ValueError('Provide at least one nonempty text prompt')
        return clip.tokenize([prompt.strip() for prompt in prompts], truncate=True)


def load_text_encoder(*, weights_dir=None, checkpoint=None, device='cpu'):
    return load_compiled(VARIANT, weights_dir=weights_dir, checkpoint=checkpoint, device=device)


def load_compiled(variant, *, weights_dir=None, checkpoint=None, device='cpu'):
    if str(device) != 'cpu':
        raise ValueError(f'{variant} requires the CPU device')
    directory = bundle_directory(variant, weights_dir, checkpoint)
    manifest = read_manifest(directory, variant=variant)
    model = CompiledText(directory / PROGRAM, directory / TOKEN)
    stage = Int8TextEncoder(model, directory / PROGRAM, 'clip')
    token_bytes = manifest['token_table']['bytes']
    program_bytes = manifest['programs'][PROGRAM]['bytes']
    stage.metadata.update(variant=variant, program_dir=str(directory), programs=manifest['programs'],
                          artifact_bytes=program_bytes + token_bytes,
                          resident_bytes=manifest['resident_bytes'])
    if 'kept_layers' in manifest:
        stage.metadata.update(kept_layers=manifest['kept_layers'], checkpoint_sha256=manifest['checkpoint_sha256'])
    return stage

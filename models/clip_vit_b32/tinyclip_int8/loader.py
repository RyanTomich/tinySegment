"""TinyCLIP text encoding with a static INT8 XNNPACK program."""
import json
from pathlib import Path

import torch
from torch import nn

from models.clip_vit_b32.baseline.loader import TextEncoder
from models.clip_vit_b32.tinyclip.loader import checkpoint_file, state_dict
from models.clip_vit_b32.tinyclip.model import VOCAB, WIDTH
from models.storage import sha256, variant_artifacts

PROGRAMS = ('text-int8.pte', 'vision-int8.pte')
BUILD = 'python -m models.clip_vit_b32.tinyclip_int8.build'


def program_dir(weights_dir=None):
    return variant_artifacts('tinyclip_int8', weights_dir, stage='clip')


def read_manifest(directory):
    path = Path(directory) / 'manifest.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Build with {BUILD}')
    manifest = json.loads(path.read_text())
    for filename in PROGRAMS:
        entry = manifest['programs'][filename]
        program = Path(directory) / filename
        if entry['sha256'] != sha256(program) or entry['bytes'] != program.stat().st_size:
            raise ValueError(f'TinyCLIP INT8 program checksum mismatch: {filename}')
    return manifest


class CompiledText(nn.Module):
    def __init__(self, path, weights):
        super().__init__()
        try:
            from executorch.runtime import Runtime
        except ImportError as exc:
            raise RuntimeError('Install ExecuTorch to use tinyclip_int8') from exc
        self.program = Runtime.get().load_program(str(path))
        self.method = self.program.load_method('forward')
        vision = path.with_name('vision-int8.pte')
        self.vision_program = Runtime.get().load_program(str(vision))
        self.vision_method = self.vision_program.load_method('forward')
        self.token_embedding = nn.Embedding(VOCAB, WIDTH)
        with torch.no_grad():
            self.token_embedding.weight.copy_(weights['_text_encoder.token_embedding.weight'])
        self.positional_embedding = nn.Parameter(weights['_text_encoder.positional_embedding'].clone())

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
    if str(device) != 'cpu':
        raise ValueError('tinyclip_int8 requires the CPU device')
    directory = program_dir(weights_dir).resolve()
    for filename in PROGRAMS:
        if not (directory / filename).is_file():
            raise FileNotFoundError(f'Missing TinyCLIP INT8 program {directory / filename}. Build with {BUILD}')
    manifest = read_manifest(directory)
    source = checkpoint_file(weights_dir, checkpoint)
    if sha256(source) != manifest['checkpoint_sha256']:
        raise ValueError('The TinyCLIP checkpoint does not match the INT8 program build')
    stage = Int8TextEncoder(CompiledText(directory / 'text-int8.pte', state_dict(source)), source, 'clip')
    stage.metadata.update(variant='tinyclip_int8', program_dir=str(directory), programs=manifest['programs'])
    return stage

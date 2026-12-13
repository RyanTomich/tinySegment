"""Build an INT8 XNNPACK program for the original CLIP text encoder.

Weights are per-channel INT8. Activation scales are dynamic: a static histogram
scale makes ``person`` and ``bus`` the same vector.
"""
import argparse
from copy import deepcopy
import gc
import json
import math
from pathlib import Path
import tempfile
import types

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    get_symmetric_quantization_config, XNNPACKQuantizer,
)
from executorch.exir import to_edge_transform_and_lower
from torch import nn
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

from models.clip_vit_b32.text_quant.build import CALIBRATION, breakdown, min_cosine, resident_bytes
from models.clip_vit_b32.text_quant.model import TextTower, copy_from_clip
from models.clip_vit_b32.text_quant.quantize import quantize_matrix
from models.clip_vit_b32.tinyclip_int8.rewrite import TextBody
from models.storage import sha256
from . import VARIANT
from .loader import PROGRAM, TOKEN, load_compiled, program_dir, read_manifest


def export_quantized(module, example, samples):
    """Lower the text body to XNNPACK INT8.

    Static activation scales erase the difference between real prompts: after
    calibration, ``person``, ``bus``, and ``a photo of a cat`` become the same
    vector. Dynamic activation scales keep per-channel INT8 weights and recover
    that difference, so the published program uses them.
    """
    graph = torch.export.export(module, example).module()
    config = get_symmetric_quantization_config(is_per_channel=True, is_dynamic=True)
    quantizer = XNNPACKQuantizer().set_global(config)
    prepared = prepare_pt2e(graph, quantizer)
    for sample in samples:
        prepared(*sample)
    converted = convert_pt2e(prepared)
    quantized = [str(node.target) for node in converted.graph.nodes if 'quant' in str(node.target)]
    if not quantized:
        raise RuntimeError('XNNPACK quantizer produced no quantized ops')
    exported = torch.export.export(converted, example)
    return to_edge_transform_and_lower(exported, partitioner=[XnnpackPartitioner()]).to_executorch()


class ClipText(nn.Module):
    """Text pieces TextBody expects. The vision tower is not copied."""

    def __init__(self, model):
        super().__init__()
        self.transformer = deepcopy(model.transformer)
        self.ln_final = deepcopy(model.ln_final)
        self.text_projection = nn.Parameter(model.text_projection.detach().clone())


def _attention(self, x):
    """Read the causal mask without writing it back during export."""
    mask = None if self.attn_mask is None else self.attn_mask.to(dtype=x.dtype, device=x.device)
    return self.attn(x, x, x, need_weights=False, attn_mask=mask)[0]


def freeze_attention_masks(module):
    """Register a finite causal mask and stop the block from replacing it.

    OpenAI CLIP stores ``-inf`` on the block and reassigns that attribute on
    every forward, which export will not keep as a buffer. ``-50`` still hides
    future tokens from softmax. Static activation scales are a separate problem:
    they collapse real prompts even with this mask, so the export uses dynamic
    activation scales.
    """
    for block in module.transformer.resblocks:
        mask = block.attn_mask.detach().clamp(min=-50.0)
        del block.attn_mask
        block.register_buffer('attn_mask', mask)
        block.attention = types.MethodType(_attention, block)
    return module


def token_row(prompt):
    import clip
    return clip.tokenize([prompt], truncate=True)


@torch.inference_mode()
def build(weights_dir=None):
    from models.clip_vit_b32.baseline.loader import load_text_encoder
    torch.set_num_threads(1)
    stage = load_text_encoder(weights_dir=weights_dir, device='cpu')
    model = stage.model
    prompts = CALIBRATION['prompts']
    rows = [token_row(prompt) for prompt in prompts]
    reference = torch.cat([model.encode_text(tokens) for tokens in rows], dim=0)
    rewritten = copy_from_clip(TextTower(), model).eval()
    rewrite_cosine = min_cosine(reference, torch.cat([rewritten.encode_text(tokens) for tokens in rows], dim=0))
    if rewrite_cosine < 0.999:
        raise RuntimeError(f'Linear rewrite drifted from CLIP text features: cosine {rewrite_cosine:.6f}')
    body = freeze_attention_masks(TextBody(ClipText(model)).eval())
    samples = []
    for tokens in rows:
        hidden = (model.token_embedding(tokens).float() + model.positional_embedding).contiguous()
        samples.append((hidden, tokens.argmax(dim=-1)))
    body_cosine = min_cosine(reference, torch.cat([body(*sample) for sample in samples], dim=0))
    if body_cosine < 0.999:
        raise RuntimeError(f'Text body drifted from CLIP text features: cosine {body_cosine:.6f}')
    codes, scale = quantize_matrix(model.token_embedding.weight, 8)
    token_state = {
        'codes': codes,
        'scale': scale,
        'positional_embedding': model.positional_embedding.detach().float().cpu(),
    }
    print(f'Text rewrite cosine {rewrite_cosine:.6f}. Exporting INT8 text program…', flush=True)
    return publish(VARIANT, weights_dir, body, samples, token_state, {
        'checkpoint_sha256': sha256(stage.checkpoint),
        'calibration_prompts': prompts,
        'rewrite_cosine': rewrite_cosine,
    })


def publish(variant, weights_dir, body, samples, token_state, provenance):
    """Export, validate, and atomically publish the program and matching token table."""
    destination = program_dir(weights_dir, variant=variant)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.build-', dir=destination.parent, ignore_cleanup_errors=True) as temporary:
        bundle = Path(temporary) / 'int8'
        bundle.mkdir()
        program = export_quantized(body, samples[0], samples)
        plan = program.executorch_program.execution_plan[0]
        if not any(delegate.id == 'XnnpackBackend' for delegate in plan.delegates):
            raise RuntimeError('The CLIP export has no XNNPACK delegates')
        program_path = bundle / PROGRAM
        with program_path.open('wb') as stream:
            program.write_to_file(stream)
        token_path = bundle / TOKEN
        torch.save(token_state, token_path)
        programs = {PROGRAM: {'sha256': sha256(program_path), 'bytes': program_path.stat().st_size}}
        token_entry = {'file': TOKEN, 'sha256': sha256(token_path), 'bytes': token_path.stat().st_size}
        manifest = {
            **provenance,
            'programs': programs,
            'token_table': token_entry,
            'resident_bytes': resident_bytes(token_state) + programs[PROGRAM]['bytes'],
            'breakdown': {**breakdown({'token_embedding.codes': token_state['codes'],
                                       'token_embedding.scale': token_state['scale'],
                                       'positional_embedding': token_state['positional_embedding']}),
                          'text_program': programs[PROGRAM]['bytes']},
        }
        (bundle / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        int8 = load_compiled(variant, checkpoint=bundle)
        person = int8.encode(['person']).detach().clone()
        bus = int8.encode(['bus']).detach().clone()
        difference = float((person - bus).abs().max())
        if not math.isfinite(difference) or difference < 1e-3:
            del int8
            gc.collect()
            raise RuntimeError(f'INT8 text program ignores the prompt: max abs difference {difference}')
        del int8
        gc.collect()
        try:
            bundle.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            if read_manifest(destination, variant=variant) != manifest:
                raise FileExistsError(
                    f'A different {variant} build exists at {destination}. Use a separate weights root.')
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights-dir', type=Path)
    args = parser.parse_args()
    print(build(args.weights_dir))

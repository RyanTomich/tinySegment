"""Compile the existing distilled pruned_int8 text tower for XNNPACK."""
import argparse
from pathlib import Path

import torch
from torch import nn

from models.clip_vit_b32.pruned_int8.loader import load_text_encoder
from models.clip_vit_b32.text_quant.build import CALIBRATION, min_cosine, token_batch
from models.clip_vit_b32.text_quant.quantize import QuantizedLinear
from models.storage import sha256
from . import VARIANT


def unpack_linears(module):
    """Materialize each INT8 matrix once so the XNNPACK quantizer sees nn.Linear."""
    for name, child in module.named_children():
        if isinstance(child, QuantizedLinear):
            outputs, inputs = child.codes.shape
            linear = nn.Linear(inputs, outputs, bias=child.bias is not None)
            with torch.no_grad():
                linear.weight.copy_(child.codes.float() * child.scale[:, None])
                if child.bias is not None:
                    linear.bias.copy_(child.bias)
            setattr(module, name, linear)
        else:
            unpack_linears(child)


class PrunedBody(nn.Module):
    """Consume the loaded tower, leaving token lookup outside the program."""

    def __init__(self, tower):
        super().__init__()
        self.transformer = tower.transformer
        self.ln_final = tower.ln_final
        self.proj = tower.proj
        unpack_linears(self)
        for block in self.transformer:
            block.attn_mask.clamp_(min=-50.0)

    def forward(self, hidden, index):
        x = self.transformer(hidden.permute(1, 0, 2)).permute(1, 0, 2)
        x = self.ln_final(x)
        return self.proj(x[torch.arange(x.shape[0], device=x.device), index])


@torch.inference_mode()
def build(weights_dir=None):
    from models.clip_vit_b32.xnnpack_int8.build import publish

    torch.set_num_threads(1)
    stage = load_text_encoder(weights_dir=weights_dir)
    tower = stage.model
    prompts = CALIBRATION['prompts']
    rows = token_batch(prompts).split(1)
    reference = torch.cat([tower.encode_text(row) for row in rows])
    token_state = {
        'codes': tower.token_embedding.codes,
        'scale': tower.token_embedding.scale,
        'positional_embedding': tower.positional_embedding.detach(),
    }
    samples = [(tower.token_embedding(row) + tower.positional_embedding, row.argmax(dim=-1))
               for row in rows]
    body = PrunedBody(tower).eval()
    cosine = min_cosine(reference, torch.cat([body(*sample) for sample in samples]))
    if cosine < 0.999:
        raise RuntimeError(f'Pruned text body drifted from pruned_int8: cosine {cosine:.6f}')
    return publish(VARIANT, weights_dir, body, samples, token_state, {
        'variant': VARIANT,
        'checkpoint_sha256': sha256(stage.checkpoint),
        'kept_layers': stage.metadata['kept_layers'],
        'calibration_prompts': prompts,
        'rewrite_cosine': cosine,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights-dir', type=Path)
    print(build(parser.parse_args().weights_dir))

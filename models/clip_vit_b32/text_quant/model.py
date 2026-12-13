"""CLIP ViT-B/32 text tower with ordinary linear projections."""
from collections import OrderedDict

import torch
from torch import nn

from models.clip_vit_b32.tinyclip_int8.rewrite import LinearAttention, linear_attention_from
from .quantize import QuantizedEmbedding, QuantizedLinear, quantize_matrix

CONTEXT = 77
VOCAB = 49408
WIDTH = 512
HEADS = 8
LAYERS = 12
EMBED = 512


class QuickGELU(nn.Module):
    """OpenAI CLIP activation, x * sigmoid(1.702 * x)."""

    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


def _linear(in_features, out_features, bits, bias):
    if bits is None:
        return nn.Linear(in_features, out_features, bias=bias)
    return QuantizedLinear(in_features, out_features, bits, bias=bias)


class Block(nn.Module):
    """Residual attention block. The causal mask stays in FP32."""

    def __init__(self, bits=None, mlp_width=None):
        super().__init__()
        mlp_width = WIDTH * 4 if mlp_width is None else mlp_width
        self.attn = LinearAttention(WIDTH, HEADS)
        if bits is not None:
            for name in ('q_proj', 'k_proj', 'v_proj', 'out_proj'):
                linear = getattr(self.attn, name)
                setattr(self.attn, name, _linear(linear.in_features, linear.out_features, bits, True))
        self.ln_1 = nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(OrderedDict([
            ('c_fc', _linear(WIDTH, mlp_width, bits, True)),
            ('gelu', QuickGELU()),
            ('c_proj', _linear(mlp_width, WIDTH, bits, True)),
        ]))
        self.ln_2 = nn.LayerNorm(WIDTH)
        mask = torch.empty(CONTEXT, CONTEXT)
        mask.fill_(float('-inf'))
        mask.triu_(1)
        self.register_buffer('attn_mask', mask, persistent=False)

    def attention(self, x):
        mask = self.attn_mask.to(dtype=x.dtype, device=x.device)
        return self.attn(x, x, x, need_weights=False, attn_mask=mask)[0]

    def forward(self, x):
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class TextTower(nn.Module):
    """Text encoder that returns the 512-d end-of-text vector for each prompt."""

    def __init__(self, bits=None, layers=LAYERS, mlp_width=None):
        super().__init__()
        self.bits = bits
        self.layers = layers
        self.mlp_width = WIDTH * 4 if mlp_width is None else mlp_width
        if bits is None:
            self.token_embedding = nn.Embedding(VOCAB, WIDTH)
        else:
            self.token_embedding = QuantizedEmbedding(VOCAB, WIDTH, bits)
        self.positional_embedding = nn.Parameter(torch.empty(CONTEXT, WIDTH))
        self.transformer = nn.Sequential(*[Block(bits, self.mlp_width) for _ in range(layers)])
        self.ln_final = nn.LayerNorm(WIDTH)
        self.proj = _linear(WIDTH, EMBED, bits, False)

    def encode_text(self, text):
        x = self.token_embedding(text)
        if x.dtype != self.positional_embedding.dtype:
            x = x.to(self.positional_embedding.dtype)
        x = x + self.positional_embedding
        x = self.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        x = self.ln_final(x)
        gathered = x[torch.arange(x.shape[0], device=x.device), text.argmax(dim=-1)]
        return self.proj(gathered)


def copy_from_clip(tower, clip_model):
    """Copy the baseline text tower into an FP32 ``TextTower``."""
    if tower.bits is not None:
        raise ValueError('copy_from_clip fills an unquantized tower')
    weight = clip_model.token_embedding.weight
    if tuple(weight.shape) != (VOCAB, WIDTH) or clip_model.transformer.layers != LAYERS:
        raise ValueError('baseline CLIP text tower does not match ViT-B/32')
    with torch.no_grad():
        tower.token_embedding.weight.copy_(weight.detach())
        tower.positional_embedding.copy_(clip_model.positional_embedding.detach())
        tower.ln_final.load_state_dict(clip_model.ln_final.state_dict())
        tower.proj.weight.copy_(clip_model.text_projection.detach().T)
        for dest, src in zip(tower.transformer, clip_model.transformer.resblocks, strict=True):
            dest.attn = linear_attention_from(src.attn)
            dest.ln_1.load_state_dict(src.ln_1.state_dict())
            dest.ln_2.load_state_dict(src.ln_2.state_dict())
            dest.mlp.c_fc.load_state_dict(src.mlp.c_fc.state_dict())
            dest.mlp.c_proj.load_state_dict(src.mlp.c_proj.state_dict())
    return tower


def _fill(source, dest):
    if isinstance(dest, QuantizedEmbedding):
        codes, scale = quantize_matrix(source.weight, dest.bits)
        dest.codes.copy_(codes)
        dest.scale.copy_(scale)
        return
    if isinstance(dest, QuantizedLinear):
        codes, scale = quantize_matrix(source.weight, dest.bits)
        dest.codes.copy_(codes)
        dest.scale.copy_(scale)
        if dest.bias is not None:
            dest.bias.copy_(source.bias.detach())
        return
    if isinstance(dest, nn.LayerNorm):
        dest.load_state_dict(source.state_dict())
        return
    for name, child in dest.named_children():
        _fill(getattr(source, name), child)


def quantize_tower(source, bits):
    """Build an integer tower whose matmuls dequantize back to the FP32 weights."""
    if source.bits is not None:
        raise ValueError('quantize_tower expects the FP32 rewrite')
    dest = TextTower(bits, layers=len(source.transformer), mlp_width=source.mlp_width)
    with torch.no_grad():
        dest.positional_embedding.copy_(source.positional_embedding)
        _fill(source, dest)
    return dest

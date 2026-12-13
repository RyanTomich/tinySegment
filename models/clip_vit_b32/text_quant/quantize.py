"""Symmetric per-row and per-output-channel integer weights."""
import torch
from torch import nn
import torch.nn.functional as F


def quantize_matrix(weight, bits):
    """Quantize each row with its own symmetric scale.

    Linear weights are stored as ``[out, in]``, so a row is one output channel.
    Embedding tables are stored as ``[token, width]``, so a row is one token.
    """
    if bits not in (8, 16):
        raise ValueError(f'bits must be 8 or 16, not {bits}')
    qmax = 127 if bits == 8 else 32767
    dtype = torch.int8 if bits == 8 else torch.int16
    values = weight.detach().float()
    if values.ndim != 2:
        raise ValueError(f'expected a 2D weight, got shape {tuple(values.shape)}')
    max_abs = values.abs().amax(dim=1)
    scale = torch.ones_like(max_abs)
    nonzero = max_abs > 0
    scale[nonzero] = max_abs[nonzero] / qmax
    codes = torch.round(values / scale.unsqueeze(1)).clamp(-qmax, qmax).to(dtype)
    return codes, scale


class QuantizedLinear(nn.Module):
    """Linear layer whose weight stays integer until the matmul."""

    def __init__(self, in_features, out_features, bits, bias=True):
        super().__init__()
        self.bits = bits
        dtype = torch.int8 if bits == 8 else torch.int16
        self.register_buffer('codes', torch.zeros(out_features, in_features, dtype=dtype))
        self.register_buffer('scale', torch.ones(out_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x):
        weight = self.codes.float() * self.scale.unsqueeze(1)
        return F.linear(x, weight, self.bias)


class QuantizedEmbedding(nn.Module):
    """Token table that dequantizes only the rows selected by the token ids."""

    def __init__(self, num_embeddings, embedding_dim, bits):
        super().__init__()
        self.bits = bits
        dtype = torch.int8 if bits == 8 else torch.int16
        self.register_buffer('codes', torch.zeros(num_embeddings, embedding_dim, dtype=dtype))
        self.register_buffer('scale', torch.ones(num_embeddings))

    def forward(self, indices):
        return self.codes[indices].float() * self.scale[indices].unsqueeze(-1)

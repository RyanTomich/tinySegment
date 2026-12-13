"""Replace fused attention and projection matmuls with nn.Linear modules."""
import torch
from torch import nn


class LinearAttention(nn.Module):
    """Scaled dot-product attention with separate q, k, v, and out projections."""

    def __init__(self, width, heads):
        super().__init__()
        if width % heads != 0:
            raise ValueError(f'width {width} is not divisible by {heads} heads')
        self.num_heads = heads
        self.head_dim = width // heads
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, query, key, value, need_weights=False, attn_mask=None):
        del key, value, need_weights
        length, batch, width = query.shape
        heads = self.num_heads
        def project(linear):
            projected = linear(query)
            return projected.reshape(length, batch * heads, self.head_dim).transpose(0, 1)
        q = project(self.q_proj) * (self.head_dim ** -0.5)
        k = project(self.k_proj)
        v = project(self.v_proj)
        scores = q @ k.transpose(-2, -1)
        if attn_mask is not None:
            scores = scores + attn_mask
        out = torch.softmax(scores, dim=-1) @ v
        out = out.transpose(0, 1).reshape(length, batch, width)
        return self.out_proj(out), None


def linear_attention_from(attn):
    explicit = LinearAttention(attn.embed_dim, attn.num_heads)
    weights = attn.in_proj_weight.detach()
    biases = attn.in_proj_bias.detach()
    with torch.no_grad():
        for linear, weight, bias in zip(
                (explicit.q_proj, explicit.k_proj, explicit.v_proj),
                weights.chunk(3, dim=0), biases.chunk(3, dim=0), strict=True):
            linear.weight.copy_(weight)
            linear.bias.copy_(bias)
        explicit.out_proj.weight.copy_(attn.out_proj.weight.detach())
        explicit.out_proj.bias.copy_(attn.out_proj.bias.detach())
    return explicit


def replace_attention(module):
    for child in module.modules():
        attn = getattr(child, 'attn', None)
        if isinstance(attn, nn.MultiheadAttention):
            child.attn = linear_attention_from(attn)
        mask = getattr(child, 'attn_mask', None)
        if isinstance(mask, torch.Tensor):
            # A -inf mask makes the static activation range too coarse to tell tokens apart.
            child.attn_mask = mask.clamp(min=-1.0e4)
    return module


class TextBody(nn.Module):
    """Transformer, final norm, and projection. Token lookup stays outside the program."""

    def __init__(self, text):
        super().__init__()
        replace_attention(text)
        self.transformer = text.transformer
        self.ln_final = text.ln_final
        width, embed = text.text_projection.shape
        self.proj = nn.Linear(width, embed, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(text.text_projection.detach().T)

    def forward(self, hidden, index):
        x = self.transformer(hidden.permute(1, 0, 2)).permute(1, 0, 2)
        x = self.ln_final(x)
        gathered = x[torch.arange(x.shape[0], device=x.device), index]
        return self.proj(gathered)


class VisionProgram(nn.Module):
    """Vision tower whose output projection is an nn.Linear."""

    def __init__(self, visual):
        super().__init__()
        replace_attention(visual)
        self.conv1 = visual.conv1
        self.class_embedding = visual.class_embedding
        self.positional_embedding = visual.positional_embedding
        self.ln_pre = visual.ln_pre
        self.transformer = visual.transformer
        self.ln_post = visual.ln_post
        width, embed = visual.proj.shape
        self.proj = nn.Linear(width, embed, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(visual.proj.detach().T)

    def forward(self, image):
        x = self.conv1(image)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = self.class_embedding + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1)
        x = self.ln_pre(x + self.positional_embedding)
        x = self.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        return self.proj(self.ln_post(x[:, 0, :]))

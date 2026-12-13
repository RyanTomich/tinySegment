"""TinyCLIP ViT-39M/16 text-19M, GELU CLIP towers matching the YFCC-15M checkpoint."""
from collections import OrderedDict

import torch
from torch import nn

WIDTH = 512
HEADS = 8
IMAGE_SIZE = 224
PATCH_SIZE = 16
VISION_LAYERS = 12
TEXT_LAYERS = 6
CONTEXT = 77
VOCAB = 49408
EMBED = 512


class ResidualAttentionBlock(nn.Module):
    def __init__(self, width, heads, attn_mask=None):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, heads)
        self.ln_1 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(OrderedDict([
            ('c_fc', nn.Linear(width, width * 4)),
            ('gelu', nn.GELU()),
            ('c_proj', nn.Linear(width * 4, width)),
        ]))
        self.ln_2 = nn.LayerNorm(width)
        self.attn_mask = attn_mask

    def forward(self, x):
        mask = self.attn_mask
        if mask is not None:
            mask = mask.to(dtype=x.dtype, device=x.device)
        normalized = self.ln_1(x)
        x = x + self.attn(normalized, normalized, normalized, need_weights=False, attn_mask=mask)[0]
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(self, width, layers, heads, attn_mask=None):
        super().__init__()
        self.resblocks = nn.Sequential(*[
            ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])

    def forward(self, x):
        return self.resblocks(x)


class VisionTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_resolution = IMAGE_SIZE
        self.conv1 = nn.Conv2d(3, WIDTH, kernel_size=PATCH_SIZE, stride=PATCH_SIZE, bias=False)
        scale = WIDTH ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(WIDTH))
        grid = (IMAGE_SIZE // PATCH_SIZE) ** 2
        self.positional_embedding = nn.Parameter(scale * torch.randn(grid + 1, WIDTH))
        self.ln_pre = nn.LayerNorm(WIDTH)
        self.transformer = Transformer(WIDTH, VISION_LAYERS, HEADS)
        self.ln_post = nn.LayerNorm(WIDTH)
        self.proj = nn.Parameter(scale * torch.randn(WIDTH, EMBED))

    def forward(self, x):
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1)
        x = self.ln_pre(x + self.positional_embedding.to(x.dtype))
        x = self.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        x = self.ln_post(x[:, 0, :])
        return x @ self.proj


class TextTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(VOCAB, WIDTH)
        self.positional_embedding = nn.Parameter(torch.empty(CONTEXT, WIDTH))
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)
        mask = torch.empty(CONTEXT, CONTEXT)
        mask.fill_(float('-inf'))
        mask.triu_(1)
        self.transformer = Transformer(WIDTH, TEXT_LAYERS, HEADS, mask)
        self.ln_final = nn.LayerNorm(WIDTH)
        self.text_projection = nn.Parameter(torch.empty(WIDTH, EMBED))
        nn.init.normal_(self.text_projection, std=WIDTH ** -0.5)

    def forward(self, text):
        x = self.token_embedding(text).to(self.text_projection.dtype)
        x = x + self.positional_embedding.to(x.dtype)
        x = self.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        x = self.ln_final(x)
        return x[torch.arange(x.shape[0], device=x.device), text.argmax(dim=-1)] @ self.text_projection


class _ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = VisionTransformer()


class _LogitScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.ones([]))


class TinyCLIP(nn.Module):
    """Module names follow the released TinyCLIP state dict after dropping DataParallel's `module`."""

    def __init__(self):
        super().__init__()
        self._image_encoder = _ImageEncoder()
        self._text_encoder = TextTransformer()
        self._logit_scale = _LogitScale()

    def encode_image(self, image):
        return self._image_encoder.visual(image)

    def encode_text(self, text):
        return self._text_encoder(text)

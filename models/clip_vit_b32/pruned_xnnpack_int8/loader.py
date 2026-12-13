"""Load the standalone pruned XNNPACK program and its integer token table."""
from models.clip_vit_b32.xnnpack_int8.loader import load_compiled
from . import VARIANT


def load_text_encoder(*, weights_dir=None, checkpoint=None, device='cpu'):
    return load_compiled(VARIANT, weights_dir=weights_dir, checkpoint=checkpoint, device=device)

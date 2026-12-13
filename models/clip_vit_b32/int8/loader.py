"""Load the weight-only INT8 CLIP text encoder."""
from models.clip_vit_b32.text_quant.loader import load_text_encoder as load_quantized

VARIANT = 'int8'


def load_text_encoder(*, weights_dir=None, checkpoint=None, device='cpu'):
    return load_quantized(VARIANT, 8, weights_dir=weights_dir, checkpoint=checkpoint, device=device)

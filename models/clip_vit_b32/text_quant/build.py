"""Build a weight-only INT8 or INT16 artifact for the CLIP text encoder."""
import json
from pathlib import Path
import tempfile

import torch

from models.storage import sha256, variant_artifacts
from .model import TextTower, copy_from_clip, quantize_tower

CALIBRATION = json.loads((Path(__file__).parent / 'calibration.json').read_text())
ARTIFACT = {8: 'text-int8.pt', 16: 'text-int16.pt'}


def resident_bytes(state):
    return sum(value.nbytes for value in state.values())


def breakdown(state):
    groups = {'token_table': 0, 'positions': 0, 'transformer': 0}
    for key, value in state.items():
        if key.startswith('token_embedding'):
            groups['token_table'] += value.nbytes
        elif key.startswith('positional_embedding'):
            groups['positions'] += value.nbytes
        else:
            groups['transformer'] += value.nbytes
    return {name: size for name, size in groups.items() if size}


def min_cosine(reference, candidate):
    similarity = torch.nn.functional.cosine_similarity(reference.float(), candidate.float(), dim=-1)
    value = float(similarity.min())
    if value != value:
        raise RuntimeError('text features are not finite')
    return value


def token_batch(prompts):
    import clip
    return clip.tokenize(list(prompts), truncate=True)


@torch.inference_mode()
def build(bits, variant, weights_dir=None):
    """Quantize the baseline text tower and publish one artifact directory."""
    from models.clip_vit_b32.baseline.loader import load_text_encoder
    if bits not in ARTIFACT:
        raise ValueError(f'bits must be 8 or 16, not {bits}')
    torch.set_num_threads(1)
    stage = load_text_encoder(weights_dir=weights_dir, device='cpu')
    tokens = token_batch(CALIBRATION['prompts'])
    reference = stage.model.encode_text(tokens)
    rewritten = copy_from_clip(TextTower(), stage.model).eval()
    rewrite_cosine = min_cosine(reference, rewritten.encode_text(tokens))
    if rewrite_cosine < 0.999:
        raise RuntimeError(f'Linear rewrite drifted from CLIP text features: cosine {rewrite_cosine:.6f}')
    quantized = quantize_tower(rewritten, bits).eval()
    quantized_cosine = min_cosine(reference, quantized.encode_text(tokens))
    state = quantized.state_dict()
    destination = variant_artifacts(variant, weights_dir, stage='clip')
    destination.parent.mkdir(parents=True, exist_ok=True)
    filename = ARTIFACT[bits]
    with tempfile.TemporaryDirectory(prefix='.build-', dir=destination.parent) as temporary:
        bundle = Path(temporary) / 'quant'
        bundle.mkdir()
        artifact = bundle / filename
        torch.save(state, artifact)
        manifest = {
            'bits': bits,
            'checkpoint_sha256': sha256(stage.checkpoint),
            'calibration_prompts': CALIBRATION['prompts'],
            'rewrite_cosine': rewrite_cosine,
            'quantized_cosine': quantized_cosine,
            'resident_bytes': resident_bytes(state),
            'breakdown': breakdown(state),
            'artifact': {'file': filename, 'sha256': sha256(artifact), 'bytes': artifact.stat().st_size},
        }
        (bundle / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        try:
            bundle.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            from .loader import read_manifest
            if read_manifest(destination, bits) != manifest:
                raise FileExistsError(
                    f'A different {variant} build exists at {destination}. Use a separate weights root.')
    print(f'{variant} rewrite cosine {rewrite_cosine:.6f}, quantized cosine {quantized_cosine:.6f}', flush=True)
    return destination

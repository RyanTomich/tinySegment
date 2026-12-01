"""Load EfficientViT-SAM L0 checkpoints written by ``surgery.save_pruned``."""
from pathlib import Path
import pickle

import torch

from models.efficientvit_sam_l0.baseline.loader import Segmenter
from models.efficientvit_sam_l0.pruned.surgery import FORMAT, apply_spec, build_l0_architecture, current_spec
from models.stage import device_for
from models.storage import sha256


def read_pruned(path):
    """Return the checkpoint payload ``{'format', 'spec', 'state_dict', 'meta'}`` (weights_only load)."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f'Missing pruned segmenter checkpoint: {path}')
    try:
        payload = torch.load(path, map_location='cpu', weights_only=True)
    except (RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f'Unreadable pruned segmenter checkpoint {path}: {exc}') from exc
    if not isinstance(payload, dict) or payload.get('format') != FORMAT:
        raise ValueError(f'{path} is not a {FORMAT} checkpoint')
    missing = {'spec', 'state_dict'} - set(payload)
    if missing:
        raise ValueError(f'Pruned segmenter checkpoint {path} lacks {sorted(missing)}')
    return payload


def _load(path, device):
    target = device_for(device)
    payload = read_pruned(path)
    model = build_l0_architecture()
    try:
        apply_spec(model, payload['spec'])
        model.load_state_dict(payload['state_dict'], strict=True)
    except (RuntimeError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f'Incompatible pruned EfficientViT-SAM checkpoint {path}: {exc}') from exc
    return model.to(target).float().eval(), payload


def load_pruned_model(path, device='cpu'):
    """Rebuild the pruned architecture from the saved spec and load its weights strictly.

    Returns an ``EfficientViTSam`` in eval mode, float32, on ``device``.
    """
    return _load(path, device)[0]


def load_segmenter(*, weights_dir=None, checkpoint=None, device='cpu'):
    """Pipeline loader for the ``pruned`` segmenter variant.

    ``checkpoint`` is the ``model.pt`` written by ``save_pruned`` and is required; ``weights_dir``
    is accepted for the shared loader interface and unused. Returns the baseline ``Segmenter``.
    """
    if checkpoint is None:
        raise ValueError('The pruned segmenter needs a checkpoint: pass --checkpoint (or '
                         '--segmenter-checkpoint) PATH to a model.pt written by save_pruned')
    path = Path(checkpoint).expanduser().resolve()
    model, payload = _load(path, device)
    spec = current_spec(model)
    stage = Segmenter(model, path)
    stage.metadata['variant'] = 'pruned'
    stage.metadata['pruned'] = {
        'format': FORMAT,
        'sha256': sha256(path),
        'removed': spec['removed'],
        'replaced': spec.get('replaced', {}),
        'hidden': {group: len(kept) for group, kept in spec['hidden'].items()},
        'heads': {group: len(kept) for group, kept in spec['heads'].items()},
        'meta': payload.get('meta', {}),
    }
    return stage

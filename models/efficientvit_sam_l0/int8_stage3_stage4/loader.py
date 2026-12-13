"""Research EfficientViT-SAM L0 with XNNPACK INT8 backbone entries."""

import json
from pathlib import Path

from torch import nn

from models.efficientvit_sam_l0.baseline.loader import load_segmenter
from models.storage import variant_artifacts, sha256
from . import INT8_VARIANT, PRUNED_INT8_VARIANT


def program_paths(program_dir=None, weights_dir=None, *, variant=INT8_VARIANT):
    if program_dir is None:
        program_dir = variant_artifacts(variant, weights_dir)
    directory = Path(program_dir).expanduser().resolve()
    return {index: directory / f'stage{index}-int8.pte' for index in (3, 4)}


class RuntimeBlock(nn.Module):
    def __init__(self, path):
        super().__init__()
        try:
            from executorch.runtime import Runtime
        except ImportError as exc:
            raise RuntimeError('Install ExecuTorch to use the int8_stage3_stage4 segmenter') from exc
        self.program = Runtime.get().load_program(path)
        self.method = self.program.load_method('forward')

    def forward(self, x):
        return self.method.execute((x,))[0]


def load_research_segmenter(*, weights_dir=None, checkpoint=None, device='cpu', program_dir=None,
                            variant=INT8_VARIANT):
    """Load the CPU research SAM, including both compiled INT8 entry blocks."""
    if str(device) != 'cpu':
        raise ValueError(f'{variant} requires the CPU device')
    paths = program_paths(program_dir, weights_dir, variant=variant)
    pruned = variant == PRUNED_INT8_VARIANT
    if pruned and checkpoint is None:
        raise ValueError(f'{variant} requires a pruned checkpoint')
    for path in paths.values():
        if not path.is_file():
            command = 'python -m models.efficientvit_sam_l0.int8_stage3_stage4.build'
            if pruned:
                command += ' --pruned-checkpoint PATH'
            raise FileNotFoundError(f'Missing SAM program {path}. Build both with {command}')
    digests = {path.name: sha256(path) for path in paths.values()}
    manifest_path = paths[3].with_name('manifest.json')
    if pruned:
        from models.efficientvit_sam_l0.pruned.loader import load_segmenter as load_pruned
        stage = load_pruned(weights_dir=weights_dir, checkpoint=checkpoint, device='cpu')
        manifest = json.loads(manifest_path.read_text())
        if manifest != {'checkpoint_sha256': stage.metadata['pruned']['sha256'], 'programs': digests}:
            raise ValueError(f'Pruned checkpoint or program checksum mismatch in {manifest_path}')
        stage.metadata['variant'] = variant
    else:
        stage = load_segmenter(weights_dir=weights_dir, checkpoint=checkpoint, device='cpu')
    for index, path in paths.items():
        stage.model.image_encoder.backbone.stages[index].op_list[0] = RuntimeBlock(path).eval()
        stage.metadata[f'stage{index}_program'] = {'path': str(path), 'sha256': digests[path.name]}
    return stage

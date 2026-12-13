"""YOLO-World with a two-shape XNNPACK backbone and a prompt-conditioned PyTorch head."""
import json
from threading import Lock

from torch import nn

from models.storage import sha256, variant_artifacts
from models.yolo_world_v2_small.baseline.loader import Detector, load_detector as load_baseline

PROGRAMS = {(640, 480): 'backbone-640x480.pte', (320, 256): 'backbone-320x256.pte'}
TAPS = (4, 6, 9)
HEAD_START = TAPS[-1] + 1


def program_dir(weights_dir=None):
    return variant_artifacts('xnnpack_int8', weights_dir, stage='detector')


def read_manifest(directory):
    path = directory / 'manifest.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Build with python -m models.yolo_world_v2_small.xnnpack_int8.build')
    manifest = json.loads(path.read_text())
    for shape, filename in PROGRAMS.items():
        entry = manifest['programs'][filename]
        if entry['shape'] != list(shape) or entry['sha256'] != sha256(directory / filename):
            raise ValueError(f'XNNPACK program shape or checksum mismatch: {filename}')
    return manifest


class CompiledBackbone(nn.Module):
    def __init__(self, directory):
        super().__init__()
        try:
            from executorch.runtime import Runtime
        except ImportError as exc:
            raise RuntimeError('Install ExecuTorch to use the xnnpack_int8 detector') from exc
        self.methods = {}
        for shape, filename in PROGRAMS.items():
            program = Runtime.get().load_program(directory / filename)
            self.methods[shape] = (program, program.load_method('forward'))

    def forward(self, x):
        shape = tuple(x.shape[-2:])
        if shape not in self.methods:
            supported = ', '.join(f'{h}x{w}' for h, w in PROGRAMS)
            raise ValueError(f'xnnpack_int8 received {shape[0]}x{shape[1]} after preprocessing; '
                             f'supported shapes (height x width): {supported}')
        return self.methods[shape][1].execute((x,), clone_outputs=False)


class BackboneAndHead(nn.Module):
    def __init__(self, backbone, world_model):
        super().__init__()
        self.backbone = backbone
        self.head = world_model.model[HEAD_START:]
        self.saved_layers = set(world_model.save)
        self.lock = Lock()

    def forward(self, x, embeddings):
        from ultralytics.nn.modules import C2fAttn, WorldDetect

        # Compiled features alias the method's workspace until the head consumes them.
        with self.lock:
            saved = dict(zip(TAPS, self.backbone(x), strict=True))
            x = saved[TAPS[-1]]
            self.head[-1].nc = embeddings.shape[1]
            for layer in self.head:
                if isinstance(layer.f, list):
                    x = [x if source == -1 else saved[source] for source in layer.f]
                elif layer.f != -1:
                    x = saved[layer.f]
                x = layer(x, embeddings) if isinstance(layer, (C2fAttn, WorldDetect)) else layer(x)
                if layer.i in self.saved_layers:
                    saved[layer.i] = x
            return x


class XnnpackDetector(Detector):
    def forward(self, images, embeddings):
        return self.model(images, embeddings)


def load_detector(*, weights_dir=None, checkpoint=None, device='cpu'):
    if str(device) != 'cpu':
        raise ValueError('xnnpack_int8 requires the CPU device')
    directory = program_dir(weights_dir).resolve()
    manifest = read_manifest(directory)
    native = load_baseline(weights_dir=weights_dir, checkpoint=checkpoint, device=device)
    if sha256(native.checkpoint) != manifest['detector_sha256']:
        raise ValueError('The YOLO checkpoint does not match the XNNPACK backbone build')
    model = BackboneAndHead(CompiledBackbone(directory), native.model)
    stage = XnnpackDetector(model, native.checkpoint, 'detector')
    stage.metadata.update(variant='xnnpack_int8', program_dir=str(directory), programs=manifest['programs'],
                          parameter_count_scope='PyTorch head')
    return stage

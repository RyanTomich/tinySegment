"""Build both fixed-shape INT8 YOLO backbone programs from calibration JPEGs."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps
import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    get_symmetric_quantization_config, XNNPACKQuantizer,
)
from executorch.exir import to_edge_transform_and_lower
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e

from models.coco import calibration_paths, data_root
from models.storage import sha256
from models.yolo_world_v2_small.baseline.loader import load_detector
from .loader import HEAD_START, PROGRAMS, TAPS, program_dir, read_manifest


class Backbone(torch.nn.Module):
    def __init__(self, world_model):
        super().__init__()
        self.layers = world_model.model[:HEAD_START]

    def forward(self, x):
        features = []
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index in TAPS:
                features.append(x)
        return tuple(features)


@torch.no_grad()
def export_program(backbone, detector, images, shape):
    h, w = shape
    example = (torch.zeros(1, 3, h, w),)
    graph = torch.export.export(backbone, example).module()
    quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True))
    prepared = prepare_pt2e(graph, quantizer)
    for path in images:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
            padded = ImageOps.pad(image, (w, h), method=Image.Resampling.BILINEAR, color=(114, 114, 114))
            prepared(detector.preprocess(padded, max(shape)))
    exported = torch.export.export(convert_pt2e(prepared), example)
    return to_edge_transform_and_lower(exported, partitioner=[XnnpackPartitioner()]).to_executorch()


def build(images, weights_dir=None):
    if not images:
        raise ValueError('Provide at least one calibration image')
    torch.set_num_threads(1)
    detector = load_detector(weights_dir=weights_dir)
    backbone = Backbone(detector.model).eval()
    inputs = dict(detector_sha256=sha256(detector.checkpoint),
                  calibration_images=[dict(file=p.name, sha256=sha256(p)) for p in images])
    destination = program_dir(weights_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix='.build-') as temporary:
        bundle = Path(temporary) / 'xnnpack'
        bundle.mkdir()
        programs = {}
        for shape, filename in PROGRAMS.items():
            path = bundle / filename
            compiled = export_program(backbone, detector, images, shape)
            with path.open('wb') as stream:
                compiled.write_to_file(stream)
            programs[filename] = dict(shape=list(shape), sha256=sha256(path))
        manifest = dict(**inputs, programs=programs)
        (bundle / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        try:
            bundle.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            if read_manifest(destination) != manifest:
                raise FileExistsError(f'A different XNNPACK build exists at {destination}. Use a separate weights root.')
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs='*', type=Path, help='Custom JPEGs instead of the 16 pinned COCO images')
    parser.add_argument('--coco-root', type=Path, help='Cache for the pinned calibration images')
    parser.add_argument('--weights-dir', type=Path)
    args = parser.parse_args()
    if args.images and args.coco_root:
        parser.error('Choose custom JPEGs or --coco-root')
    images = args.images or calibration_paths(args.coco_root or data_root(),
                                               json.loads(Path(__file__).with_name('calibration.json').read_text()))
    print(build(images, args.weights_dir))

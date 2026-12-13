"""Build static INT8 XNNPACK programs for the TinyCLIP text and vision towers."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import tempfile

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    get_symmetric_quantization_config, XNNPACKQuantizer,
)
from executorch.exir import to_edge_transform_and_lower
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

from models.clip_vit_b32.tinyclip.loader import _image_preprocess, load_text_encoder
from models.storage import sha256
from .loader import program_dir, read_manifest
from .rewrite import TextBody, VisionProgram

ROOT = Path(__file__).resolve().parents[3]
CALIBRATION = json.loads((Path(__file__).parent / 'calibration.json').read_text())


def export_quantized(module, example, samples):
    graph = torch.export.export(module, example).module()
    quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True))
    prepared = prepare_pt2e(graph, quantizer)
    for sample in samples:
        prepared(*sample) if isinstance(sample, tuple) else prepared(sample)
    converted = convert_pt2e(prepared)
    quantized = [str(node.target) for node in converted.graph.nodes if 'quant' in str(node.target)]
    if not quantized:
        raise RuntimeError('XNNPACK quantizer produced no quantized ops')
    exported = torch.export.export(converted, example)
    return to_edge_transform_and_lower(exported, partitioner=[XnnpackPartitioner()]).to_executorch()


def token_batches(prompts):
    import clip
    return [clip.tokenize([prompt], truncate=True) for prompt in prompts]


@torch.no_grad()
def build(weights_dir=None, vision_image=None):
    torch.set_num_threads(1)
    stage = load_text_encoder(weights_dir=weights_dir, device='cpu')
    model = stage.model
    prompt = token_batches(CALIBRATION['prompts'][:1])[0]
    reference = model.encode_text(prompt)
    text_source = deepcopy(model._text_encoder)
    hidden = text_source.token_embedding(prompt) + text_source.positional_embedding
    text = TextBody(text_source).eval()
    vision = VisionProgram(deepcopy(model._image_encoder.visual)).eval()
    rewritten = text(hidden, prompt.argmax(dim=-1))
    cosine = torch.nn.functional.cosine_similarity(reference.float(), rewritten.float(), dim=-1).item()
    if cosine < 0.999:
        raise RuntimeError(f'Linear rewrite drifted from TinyCLIP text features: cosine {cosine:.6f}')

    image_path = Path(vision_image or ROOT / 'tests/fixtures/bus.jpg')
    from PIL import Image
    with Image.open(image_path) as source:
        pixels = _image_preprocess(224)(source).unsqueeze(0)
    text_tokens = token_batches(CALIBRATION['prompts'])
    text_samples = [(text_source.token_embedding(tokens) + text_source.positional_embedding,
                     tokens.argmax(dim=-1)) for tokens in text_tokens]
    print(f'Text rewrite cosine {cosine:.6f}. Exporting INT8 programs…', flush=True)
    destination = program_dir(weights_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.build-', dir=destination.parent) as temporary:
        bundle = Path(temporary) / 'int8'
        bundle.mkdir()
        compiled = {
            'text-int8.pte': export_quantized(text, text_samples[0], text_samples),
            'vision-int8.pte': export_quantized(vision, (pixels,), [pixels]),
        }
        programs = {}
        for filename, program in compiled.items():
            path = bundle / filename
            with path.open('wb') as stream:
                program.write_to_file(stream)
            programs[filename] = {'sha256': sha256(path), 'bytes': path.stat().st_size}
        manifest = {
            'checkpoint_sha256': sha256(stage.checkpoint),
            'calibration_prompts': CALIBRATION['prompts'],
            'vision_image': {'file': image_path.name, 'sha256': sha256(image_path)},
            'programs': programs,
        }
        (bundle / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        try:
            bundle.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            if read_manifest(destination) != manifest:
                raise FileExistsError(f'A different INT8 build exists at {destination}. Use a separate weights root.')
    from .loader import load_text_encoder as load_int8
    int8 = load_int8(weights_dir=weights_dir, device='cpu')
    person = int8.encode(['person']).detach().clone()
    bus = int8.encode(['bus']).detach().clone()
    difference = float((person - bus).abs().max())
    if difference < 1e-3:
        raise RuntimeError(f'INT8 text program ignores the prompt: max abs difference {difference}')
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights-dir', type=Path)
    parser.add_argument('--vision-image', type=Path)
    args = parser.parse_args()
    print(build(args.weights_dir, args.vision_image))

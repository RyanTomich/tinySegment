"""Measure the shipped SAM entry blocks and generate the LaTeX report's evidence."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import tempfile

import numpy as np
from PIL import Image, ImageOps
import torch
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    XNNPACKQuantizer,
    get_symmetric_quantization_config,
)
from torchao.quantization.pt2e import HistogramObserver, PerChannelMinMaxObserver
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e

from models.efficientvit_sam_l0.baseline.loader import load_segmenter
from models.efficientvit_sam_l0.int8_stage3_stage4.build import capture, entry, folded_block
from models.efficientvit_sam_l0.int8_stage3_stage4.calibration import calibration_paths
from models.efficientvit_sam_l0.int8_stage3_stage4.loader import program_paths
from models.storage import sha256


ACTIVATIONS = ('X', 'E', 'G', 'D', 'H', 'Y')
LAYERS = ('expansion', 'depthwise', 'projection')


def save_json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + '\n')


def stage_io(sam, path, index):
    with Image.open(path) as image:
        return capture(sam, ImageOps.exif_transpose(image).convert('RGB'), index)


def observe(block, inputs, directory):
    graph = torch.export.export(block, (inputs[0],)).module()
    config = get_symmetric_quantization_config(is_per_channel=True)
    prepared = prepare_pt2e(graph, XNNPACKQuantizer().set_global(config))
    convolutions = [n for n in prepared.graph.nodes if n.target == torch.ops.aten.conv2d.default]
    if len(convolutions) != 3:
        raise ValueError(f'Unexpected prepared graph: {prepared.graph}')
    input_observer = prepared.get_submodule(convolutions[0].args[0].target)
    progress = []
    for count, x in enumerate(inputs, 1):
        prepared(x)
        if count in (1, 8, len(inputs)):
            scale, zero = input_observer.calculate_qparams()
            progress.append(
                dict(
                    images=count,
                    min=float(input_observer.min_val),
                    max=float(input_observer.max_val),
                    scale=scale.item(),
                    zero=zero.item(),
                )
            )
    save_json(directory / 'input_progress.json', progress)
    summary, arrays = {}, {}
    for i, conv in enumerate(convolutions):
        weight = prepared.get_submodule(conv.args[1].target)
        assert isinstance(weight, PerChannelMinMaxObserver)
        scales, zeros = weight.calculate_qparams()
        assert not torch.any(zeros)
        arrays[f'{LAYERS[i]}_scale'] = scales.numpy()
        for label, node in zip(
            ACTIVATIONS[i * 2 : i * 2 + 2], (conv.args[0], next(iter(conv.users))), strict=True
        ):
            obs = prepared.get_submodule(node.target)
            assert isinstance(obs, HistogramObserver)
            lower, upper = obs._non_linear_param_search()
            scale, zero = obs.calculate_qparams()
            low, high = float(obs.min_val), float(obs.max_val)
            summary[label] = dict(
                source=node.args[0].name,
                consumers=[n.name for n in node.users],
                observed=[low, high],
                selected=[float(lower), float(upper)],
                scale=scale.item(),
                zero=zero.item(),
                grid=[(q - zero.item()) * scale.item() for q in (-128, 127)],
            )
            arrays[label + '_edges'] = np.linspace(low, high, obs.bins + 1)
            arrays[label + '_counts'] = obs.histogram.numpy()
    np.savez(directory / 'observers.npz', **arrays)
    save_json(directory / 'calibration.json', summary)


@torch.no_grad()
def collect(coco_root, image, run):
    torch.set_num_threads(1)
    paths = calibration_paths(coco_root)
    sam = load_segmenter()
    programs = program_paths()
    manifest = dict(
        platform=platform.platform(),
        processor=platform.machine(),
        threads=torch.get_num_threads(),
        versions={p: version(p) for p in ('torch', 'torchao', 'executorch', 'numpy')},
        checkpoint=sha256(sam.checkpoint),
        image=str(image),
        image_sha256=sha256(image),
        calibration={p.name: sha256(p) for p in paths},
        programs={i: sha256(p) for i, p in programs.items()},
    )
    if manifest['image_sha256'] in manifest['calibration'].values():
        raise ValueError('The trace image must be held out from calibration.')
    save_json(run / 'manifest.json', manifest)
    for index in (3, 4):
        directory = run / f'stage{index}'
        directory.mkdir()
        print(f'Stage {index}: capturing and calibrating', flush=True)
        inputs = [stage_io(sam, p, index)[0] for p in paths]
        np.save(directory / 'calibration_inputs.npy', torch.cat(inputs).numpy())
        x, y = stage_io(sam, image, index)
        np.savez(directory / 'trace_io.npz', X=x.numpy(), Y=y.numpy())
        observe(folded_block(entry(sam, index)), inputs, directory)
    return sam


def spatial(x):
    """NCHW (one image) to rows of channels, retaining H,W for patch indexing."""
    return x[0].permute(1, 2, 0).contiguous()


def difference(a, b):
    delta = a.double() - b.double()
    return dict(max=float(delta.abs().max()), rmse=float(delta.square().mean().sqrt()))


def depthwise(x, kernel):
    # Nine strided views implement P_c(x) k_c with zero padding in real/centered units.
    h, w, channels = x.shape
    padded = torch.nn.functional.pad(x, (0, 0, 1, 1, 1, 1))
    out = torch.zeros(((h + 1) // 2, (w + 1) // 2, channels), dtype=x.dtype)
    for i in range(3):
        for j in range(3):
            out += padded[i : i + h : 2, j : j + w : 2] * kernel[:, 3 * i + j]
    return out


def floating_trace(block, x):
    from models.efficientvit_sam_l0.int8_stage3_stage4.build import operations

    ops = operations(block)
    raw = {'X': spatial(x)}
    y = x
    for name, layer in zip(('E', 'G', 'D', 'H', 'L', 'Y'), ops.values(), strict=True):
        y = layer(y)
        raw[name] = spatial(y)
    expand, first_gelu, depth, second_gelu, project, norm = ops.values()
    e = raw['X'] @ expand.weight.flatten(1).T + expand.bias
    g = first_gelu(e)
    d = depthwise(g, depth.weight.flatten(1)) + depth.bias
    h = second_gelu(d)
    projection = h @ project.weight.flatten(1).T
    y = (projection - norm.running_mean) * (
        norm.weight / torch.sqrt(norm.running_var + norm.eps)
    ) + norm.bias
    math = dict(E=e, G=g, D=d, H=h, L=projection, Y=y)
    return raw, {key: difference(value, raw[key]) for key, value in math.items()}


def quantize(x, grid):
    return (torch.round(x / grid['scale']) + grid['zero_point']).clamp(-128, 127).to(torch.int8)


def decode(x, grid):
    return (x.float() - grid['zero_point']) * grid['scale']


def pointwise_acc(q, weight, zero):
    h, w, channels = q.shape
    product = torch._int_mm(q.reshape(-1, channels).contiguous(), weight.T.contiguous())
    return (product - zero * weight.sum(dim=1, dtype=torch.int32)).view(h, w, -1)


def integer_trace(layers, x):
    trace = {'X': x}
    for i, layer in enumerate(layers):
        source, target = ACTIVATIONS[2 * i : 2 * i + 2]
        weight = torch.from_numpy(layer['weight'])
        bias = torch.from_numpy(layer['bias'].ravel())
        inp, out = layer['input'], layer['output']
        q = quantize(trace[source], inp)
        if i == 1:
            acc = depthwise(q.int() - inp['zero_point'], weight.int())
        else:
            acc = pointwise_acc(q, weight, inp['zero_point'])
        acc += bias
        scale = torch.from_numpy(layer['weight_scale']) * inp['scale'] / out['scale']
        codes = (torch.round(acc.float() * scale) + out['zero_point']).clamp(-128, 127).to(torch.int8)
        trace.update(
            {source + '_q': q, target + '_acc': acc, target + '_q': codes, target: decode(codes, out)}
        )
        if i < 2:
            trace[ACTIVATIONS[2 * i + 2]] = torch.nn.functional.gelu(trace[target], approximate='tanh')
    return trace


@torch.no_grad()
def calibration_histograms(directory, folded, layers, runtime, measured):
    """Count paired FP32 samples and captured XNNPACK codes on every saved calibration input."""
    observers = json.loads((directory / 'calibration.json').read_text())
    grids = [layer[side] for layer in layers for side in ('input', 'output')]
    histograms, summary = {}, {}
    for key, grid in zip(ACTIVATIONS, grids, strict=True):
        scale, zero = grid['scale'], grid['zero_point']
        low, high = observers[key]['observed']
        # One group spans one code, with eight finer bins for the magnified view.
        first = min(-128, int(np.floor(low / scale + zero)))
        last = max(127, int(np.ceil(high / scale + zero)))
        edges = (np.arange(8 * (last - first + 1) + 1) / 8 + first - 0.5 - zero) * scale
        histograms[key + '_edges'] = edges
        histograms[key + '_fp32'] = np.zeros(len(edges) - 1, dtype=np.int64)
        histograms[key + '_int8'] = np.zeros(256, dtype=np.int64)
        summary[key] = dict(scale=scale, zero=zero)

    inputs = np.load(directory / 'calibration_inputs.npy', mmap_mode='r')
    comparison = dict(images=len(inputs), elements=0, unequal=0, max_abs=0.0)
    replay_unequal = 0
    for sample in inputs:
        x = torch.from_numpy(sample.copy()).unsqueeze(0)
        captured_y, *captured_codes = measured.execute((x,))
        actual = spatial(runtime(x))
        captured_final = spatial(captured_y)
        assert torch.equal(decode(captured_codes[-1][0], layers[-1]['output']), captured_final)
        replay_final = integer_trace(layers, spatial(x))['Y']
        replay_unequal += int(torch.count_nonzero(replay_final - actual))
        delta = (captured_final - actual).abs()
        comparison['elements'] += actual.numel()
        comparison['unequal'] += int(torch.count_nonzero(delta))
        comparison['max_abs'] = max(comparison['max_abs'], float(delta.max()))
        activation = x
        for index, key in enumerate(ACTIVATIONS):
            if index:
                activation = folded[index - 1](activation)
            edges = histograms[key + '_edges']
            # A single-image tensor here has fewer than 2^24 elements, so integer
            # bin counts are exact in the FP32 histc result before widening.
            counts = torch.histc(activation, len(edges) - 1, float(edges[0]), float(edges[-1]))
            codes = captured_codes[index]
            assert codes.dtype == torch.int8 and codes.shape == activation.permute(0, 2, 3, 1).shape
            assert activation.numel() < 2**24 and int(counts.double().sum()) == codes.numel()
            histograms[key + '_fp32'] += counts.numpy().astype(np.int64)
            unsigned = codes.numpy().view(np.uint8).ravel()
            histograms[key + '_int8'] += np.roll(np.bincount(unsigned, minlength=256), 128)
        del captured_codes

    for key in ACTIVATIONS:
        codes = histograms[key + '_int8']
        total = int(codes.sum())
        assert total == int(histograms[key + '_fp32'].sum())
        summary[key].update(
            total=total,
            used=int(np.count_nonzero(codes)),
            endpoints=[int(codes[0]), int(codes[-1])],
        )
    np.savez(directory / 'paired_histograms.npz', **histograms)
    save_json(
        directory / 'paired_histograms.json',
        dict(tensors=summary, runtime=comparison, replay_unequal=replay_unequal),
    )


@torch.no_grad()
def measure_stage(sam, index, directory, program):
    from .program_data import capture_method, read_program
    from models.efficientvit_sam_l0.int8_stage3_stage4.loader import RuntimeBlock

    graph, layers = read_program(program)
    save_json(directory / 'graph.json', graph)
    block = entry(sam, index)
    folded = folded_block(block)
    with np.load(directory / 'trace_io.npz') as data:
        x, y = (torch.from_numpy(data[k]) for k in ('X', 'Y'))
    raw, op_errors = floating_trace(block, x)
    assert torch.equal(raw['Y'], spatial(y))
    save_arrays(directory / 'float.npz', raw)
    replay = integer_trace(layers, raw['X'])
    runtime = RuntimeBlock(program)
    actual = spatial(runtime(x))
    save_arrays(directory / 'integer.npz', dict(**replay, runtime=actual))
    checks, constants = {}, {}
    observers = json.loads((directory / 'calibration.json').read_text())
    with np.load(directory / 'observers.npz') as stats:
        for i, (name, compiled) in enumerate(zip(LAYERS, layers, strict=True)):
            w = folded[2 * i].weight.flatten(1)
            scales = torch.from_numpy(stats[name + '_scale'])
            qweight = torch.ops.quantized_decomposed.quantize_per_channel.default(
                w, scales, torch.zeros_like(scales, dtype=torch.int64), 0, -127, 127, torch.int8
            )
            act_errors = {}
            for key, side in zip(ACTIVATIONS[2 * i : 2 * i + 2], ('input', 'output'), strict=True):
                grid = compiled[side]
                act_errors[key] = dict(
                    scale=grid['scale'] - observers[key]['scale'],
                    zero=grid['zero_point'] - observers[key]['zero'],
                )
            checks[name] = dict(
                activation=act_errors,
                count=w.numel(),
                channels=len(scales),
                scale_max=float(np.max(np.abs(compiled['weight_scale'] - scales.numpy()))),
                code_mismatches=int(np.count_nonzero(compiled['weight'] != qweight.numpy())),
            )
            for key in ('weight', 'bias', 'weight_scale', 'bias_scale'):
                constants[name + '_' + key] = compiled[key]
            constants[name + '_fp'] = w.numpy()
            constants[name + '_fp_bias'] = folded[2 * i].bias.numpy()
    np.savez(directory / 'constants.npz', **constants)
    metrics = dict(
        operators=op_errors,
        folded=difference(folded(x), y),
        checks=checks,
        fp_runtime=difference(raw['Y'], actual),
        replay_runtime=difference(replay['Y'], actual),
        output_count=actual.numel(),
        unequal=int((actual != replay['Y']).sum()),
        coord=dict(
            fp=raw['Y'][8, 8, 0].item(),
            replay=replay['Y'][8, 8, 0].item(),
            runtime=actual[8, 8, 0].item(),
        ),
    )
    save_json(directory / 'results.json', metrics)
    with tempfile.TemporaryDirectory() as temp:
        measured = capture_method(program, graph, Path(temp))
        calibration_histograms(directory, folded, layers, runtime, measured)
    print(
        f'Stage {index}: {metrics["replay_runtime"]}, {metrics["unequal"]} differing outputs', flush=True
    )


def save_arrays(path, tensors):
    np.savez(path, **{k: v.numpy() for k, v in tensors.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coco-root', type=Path, required=True)
    parser.add_argument('--trace-image', type=Path, default=Path('tests/fixtures/bus.jpg'))
    parser.add_argument(
        '--run-dir', type=Path, required=True, help='A new directory for full tensors and metadata'
    )
    parser.add_argument('--report-dir', type=Path, default=Path('reports/efficientvit-sam-quantization'))
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    sam = collect(args.coco_root, args.trace_image, args.run_dir)
    for index, path in program_paths().items():
        measure_stage(sam, index, args.run_dir / f'stage{index}', path)
    from .trace_figures import render

    render(args.run_dir, args.report_dir)


if __name__ == '__main__':
    main()

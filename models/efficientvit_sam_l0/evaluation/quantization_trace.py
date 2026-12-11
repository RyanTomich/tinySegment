"""Measure the shipped SAM entry blocks and generate the LaTeX report's evidence."""

import argparse
from copy import deepcopy
from importlib.metadata import version
from importlib.resources import files
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import matplotlib
import numpy as np
from PIL import Image, ImageOps
import torch
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    XNNPACKQuantizer,
    get_symmetric_quantization_config,
)
from executorch.backends.xnnpack.serialization.xnnpack_graph_serialize import XNNHeader
from executorch.exir._serialize._program import deserialize_pte_binary, serialize_pte_binary
from torchao.quantization.pt2e import HistogramObserver, PerChannelMinMaxObserver
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e

from models.efficientvit_sam_l0.baseline.loader import load_segmenter
from models.efficientvit_sam_l0.int8_stage3_stage4.build import capture, entry, folded_block
from models.efficientvit_sam_l0.int8_stage3_stage4.calibration import calibration_paths
from models.efficientvit_sam_l0.int8_stage3_stage4.loader import program_paths
from models.storage import sha256


matplotlib.use('Agg')
import matplotlib.pyplot as plt


ACTIVATIONS = ('X', 'E', 'G', 'D', 'H', 'Y')
LAYERS = ('expansion', 'depthwise', 'projection')


# Compiled XNNPACK program inspection


def decode_graph(blob, schema, flatc):
    header = XNNHeader.from_bytes(blob[: XNNHeader.EXPECTED_LENGTH])
    assert header.is_valid()
    binary = blob[header.flatbuffer_offset : header.flatbuffer_offset + header.flatbuffer_size]
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'graph.bin'
        path.write_bytes(binary)
        subprocess.run(
            [flatc, '--json', '--strict-json', '--defaults-json', '-o', temp, schema, '--', path],
            check=True,
        )
        graph = json.loads(path.with_suffix('.json').read_text())
        # flatc's JSON printer rounds scalar floats. Read scales at binary precision.
        subprocess.run([flatc, '--python', '-o', temp, schema], check=True)
        sys.path.insert(0, temp)
        try:
            from fb_xnnpack.XNNGraph import XNNGraph
            from fb_xnnpack.XNNQuantizedTensorValue import XNNQuantizedTensorValue
            from fb_xnnpack.PerTensorQuant import PerTensorQuant

            root = XNNGraph.GetRootAs(binary)
            for i, value in enumerate(graph['xvalues']):
                fields = value['xvalue_union']
                if fields.get('quant_params_type') == 'PerTensorQuant':
                    union = root.Xvalues(i).XvalueUnion()
                    tensor = XNNQuantizedTensorValue()
                    tensor.Init(union.Bytes, union.Pos)
                    params = tensor.QuantParams()
                    grid = PerTensorQuant()
                    grid.Init(params.Bytes, params.Pos)
                    fields['quant_params'] = dict(scale=grid.Scale(), zero_point=grid.ZeroPoint())
        finally:
            sys.path.remove(temp)
    return graph


def read_program(path):
    pte = deserialize_pte_binary(path.read_bytes())
    (delegate,) = pte.program.execution_plan[0].delegates
    assert delegate.id == 'XnnpackBackend'
    blob = pte.program.backend_delegate_data[delegate.processed.index].data
    package = files('executorch')
    graph = decode_graph(
        blob, package / 'backends/xnnpack/serialization/schema.fbs', package / 'data/bin/flatc'
    )

    def array(buffer_idx, dtype):
        key = graph['constant_data'][buffer_idx]['named_key']
        index = pte.named_data.pte_data[key].buffer_index
        return np.frombuffer(pte.named_data.buffers[index], dtype=dtype).copy()

    values = [v['xvalue_union'] for v in graph['xvalues']]
    layers = []
    for node in graph['xnodes']:
        if node['xnode_union_type'] not in ('XNNConv2d', 'XNNDepthwiseConv2d'):
            continue
        conv = node['xnode_union']
        layer = {}
        for name, field, dtype in [('weight', 'filter_id', 'i1'), ('bias', 'bias_id', '<i4')]:
            value = values[conv[field]]
            tensor, params = value['tensor_value'], value['quant_params']
            data = array(tensor['constant_buffer_idx'], dtype).reshape(tensor['dims'])
            # Canonical order is output filter, then input channel or patch element.
            layer[name] = np.moveaxis(data, params['channel_dim'], 0).reshape(params['num_scales'], -1)
            layer[name + '_scale'] = array(params['scale_buffer_idx'], '<f4')
        for name, field in [('input', 'input1_id'), ('output', 'output_id')]:
            layer[name] = values[conv[field]]['quant_params']
        layers.append(layer)
    assert len(layers) == 3
    return graph, layers


def capture_method(program_path, graph, directory):
    """Expose existing convolution operands/results as extra outputs of a diagnostic PTE."""
    from executorch.exir.schema import ScalarType
    from executorch.runtime import Runtime

    pte = deserialize_pte_binary(program_path.read_bytes())
    (plan,) = pte.program.execution_plan
    (call,) = plan.chains[0].instructions
    (delegate,) = plan.delegates
    payload = pte.program.backend_delegate_data[delegate.processed.index]
    original = XNNHeader.from_bytes(payload.data[: XNNHeader.EXPECTED_LENGTH])
    assert original.is_valid() and original.constant_data_size == 0  # weights live in named buffers
    assert plan.inputs == [0] and plan.outputs == [1] and call.instr_args.args == [0, 1]

    observed = deepcopy(graph)
    for node in observed['xnodes']:
        if node['xnode_union_type'] not in ('XNNConv2d', 'XNNDepthwiseConv2d'):
            continue
        for field in ('input1_id', 'output_id'):
            value_id = node['xnode_union'][field]
            tensor = observed['xvalues'][value_id]['xvalue_union']['tensor_value']
            assert tensor['datatype'] == 'xnn_datatype_qint8' and tensor['flags'] == 0
            external_id = len(plan.values)
            tensor.update(external_id=external_id, flags=2)  # XNN_VALUE_FLAG_EXTERNAL_OUTPUT
            observed['output_ids'].append(value_id)
            observed['num_externs'] += 1

            # Add an ExecuTorch output in its native NHWC order. Reserve an aligned
            # buffer with trailing space, as in the original static memory plan.
            output = deepcopy(plan.values[1])
            output.val.sizes = tensor['dims']
            output.val.scalar_type = ScalarType.CHAR
            arena = output.val.allocation_info.memory_id
            offset = (plan.non_const_buffer_sizes[arena] + 127) // 128 * 128
            output.val.allocation_info.memory_offset_low = offset
            plan.non_const_buffer_sizes[arena] = offset + int(np.prod(tensor['dims'])) + 128
            plan.values.append(output)
            plan.outputs.append(external_id)
            call.instr_args.args.append(external_id)

    package = files('executorch')
    schema = package / 'backends/xnnpack/serialization/schema.fbs'
    flatc = package / 'data/bin/flatc'
    source = directory / 'capture.json'
    source.write_text(json.dumps(observed))
    subprocess.run([flatc, '-b', '-o', directory, schema, source], check=True)
    binary = source.with_suffix('.bin').read_bytes()
    padded = (len(binary) + 15) // 16 * 16
    header = XNNHeader(
        flatbuffer_offset=32,
        flatbuffer_size=len(binary),
        constant_data_offset=32 + padded,
        constant_data_size=0,
    )
    payload.data = header.to_bytes().ljust(32, bytes(1)) + binary.ljust(padded, bytes(1))
    assert decode_graph(payload.data, schema, flatc) == observed
    target = directory / 'capture.pte'
    with target.open('wb') as stream:
        serialize_pte_binary(pte, extract_delegate_segments=True).write_to_file(stream)
    return Runtime.get().load_program(target).load_method('forward')


# Calibration and activation capture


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


# FP32 and INT8 block comparison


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
def activation_histograms(directory, folded, layers, runtime, measured, inputs, bounds):
    """Count FP32 activations and native XNNPACK codes on the same saved block inputs."""
    grids = [layer[side] for layer in layers for side in ('input', 'output')]
    histograms, summary = {}, {}
    for key, grid in zip(ACTIVATIONS, grids, strict=True):
        scale, zero = grid['scale'], grid['zero_point']
        low, high = bounds[key]
        # One group spans one code, with eight finer bins for the magnified view.
        first = min(-128, int(np.floor(low / scale + zero)))
        last = max(127, int(np.ceil(high / scale + zero)))
        edges = (np.arange(8 * (last - first + 1) + 1) / 8 + first - 0.5 - zero) * scale
        histograms[key + '_edges'] = edges
        histograms[key + '_fp32'] = np.zeros(len(edges) - 1, dtype=np.int64)
        histograms[key + '_int8'] = np.zeros(256, dtype=np.int64)
        summary[key] = dict(scale=scale, zero=zero)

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
        inputs = np.load(directory / 'calibration_inputs.npy', mmap_mode='r')
        bounds = {key: observer['observed'] for key, observer in observers.items()}
        activation_histograms(directory, folded, layers, runtime, measured, inputs, bounds)
    print(
        f'Stage {index}: {metrics["replay_runtime"]}, {metrics["unequal"]} differing outputs', flush=True
    )


def save_arrays(path, tensors):
    np.savez(path, **{k: v.numpy() for k, v in tensors.items()})


# Report figures and tables


LABELS = {
    'X': 'Block input',
    'E': 'Expansion output',
    'G': 'First GELU output',
    'D': 'Depthwise output',
    'H': 'Second GELU output',
    'Y': 'Folded projection output',
}
TEAL, RED, NAVY = '#08776e', '#bb481f', '#22374d'


def read(path):
    return json.loads(path.read_text())


def matrix(x, places=5):
    rows = []
    for row in np.atleast_2d(x):
        rows.append(' & '.join(str(int(v)) if places is None else f'{v:.{places}f}' for v in row))
    return r'\begin{bmatrix}' + r' \\ '.join(rows) + r'\end{bmatrix}'


def table(columns, headings, rows, row_gap=''):
    return '\n'.join(
        [
            r'\begin{tabular}{' + columns + '}',
            r'\toprule',
            ' & '.join(headings) + r' \\ \midrule',
            *[' & '.join(row) + r' \\' + row_gap for row in rows],
            r'\bottomrule\end{tabular}',
        ]
    )


def draw_hist(ax, obs, key, stats):
    edges = obs[key + '_edges']
    counts = obs[key + '_counts']
    # Pool adjacent observer bins for display. Keep the complete histogram in the NPZ.
    grouped = counts.reshape(-1, 8).sum(axis=1)
    ax.stairs(
        np.maximum(grouped, 0.5), edges[::8], baseline=0.5, fill=True, color='#7faab2', linewidth=0.5
    )
    ax.set_yscale('log')
    ax.set_ylim(bottom=0.75)
    for boundary in stats[key]['selected']:
        ax.axvline(boundary, color=RED, linewidth=1.6)
    for boundary in stats[key]['grid']:
        ax.axvline(boundary, color=NAVY, linewidth=1, linestyle=(0, (2, 2)))
    ax.set_xlim(edges[0], edges[-1])
    ax.grid(axis='y', alpha=0.15)
    ax.tick_params(labelsize=8)


def histograms(directory, figures, tables, diagnostics, index):
    stats = read(directory / 'calibration.json')
    with np.load(directory / 'observers.npz') as obs:
        fig, axes = plt.subplots(3, 2, figsize=(7.45, 5.25), layout='constrained')
        for ax, (key, label) in zip(axes.flat, LABELS.items(), strict=True):
            draw_hist(ax, obs, key, stats)
            ax.set_title(f'{key}   {label}', loc='left', fontsize=10)
        fig.supxlabel('FP32 activation value', fontsize=10)
        fig.supylabel('Observer count per displayed bin (log scale)', fontsize=9)
        fig.savefig(diagnostics / f'histograms-{index}.pdf')
        plt.close(fig)
        if index == 3:
            input_example(directory, figures, diagnostics, obs, stats)
    rows = []
    for key, s in stats.items():
        spans = [f'$[{s[v][0]:.3f},{s[v][1]:.3f}]$' for v in ('observed', 'selected', 'grid')]
        rows.append([f'${key}$', *spans, f'{s["scale"]:.7f}', str(s['zero'])])
    (tables / f'grids-{index}.tex').write_text(
        table('lrrrrr', ['Tensor', 'Observed', 'Selected', 'Representable', '$s$', '$z$'], rows)
    )


@matplotlib.rc_context({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral'],
    'mathtext.fontset': 'stix', 'pdf.fonttype': 42,
    'text.color': 'black', 'axes.labelcolor': 'black', 'axes.linewidth': 0.5,
    'axes.spines.top': False, 'axes.spines.right': False,
})
def paired_histograms(run, figures, *, held_out=False):
    """Align each FP32 histogram with the observed INT8 codes in real units."""
    from matplotlib.ticker import MaxNLocator, NullLocator

    titles = ('Input $X$', 'Expand $E$', 'GELU $G$', 'Depthwise $D$',
              'GELU $H$', 'Project $Y$', '$X$ near zero')
    # Draw at the paper's final text width, so the tick labels retain their point size.
    fig = plt.figure(figsize=(5.5, 4.15))
    groups = fig.add_gridspec(2, 1, left=0.096, right=0.982, bottom=0.086,
                              top=0.917, hspace=0.47)
    for group, index, panel in zip(groups, (3, 4), ('a', 'b'), strict=True):
        directory = run / f'stage{index}'
        stats = read(directory / 'paired_histograms.json')['tensors']
        bands = group.subgridspec(2, 1, hspace=0.73)
        grids = [band.subgridspec(2, columns, wspace=0.18, hspace=0.27)
                 for band, columns in zip(bands, (4, 3), strict=True)]
        header_y = group.get_position(fig).y1 + 0.047
        fig.text(0.005, header_y, f'({panel}) Stage {index}', fontsize=9, fontweight='bold')
        if held_out:
            error = read(directory / 'output_error.json')
            fig.text(0.982, header_y, f'Block output RMSE {error["rmse"]:.4f}',
                     ha='right', fontsize=8)
        with np.load(directory / 'paired_histograms.npz') as hist:
            for view, key in enumerate((*LABELS, 'X')):
                band, col = divmod(view, 4)
                grid = grids[band]
                fp = fig.add_subplot(grid[0, col])
                quantized = fig.add_subplot(grid[1, col], sharex=fp, sharey=fp)
                scale, zero = stats[key]['scale'], stats[key]['zero']
                edges = hist[key + '_edges']
                counts = hist[key + '_fp32']
                codes = np.arange(-128, 128)
                frequencies = hist[key + '_int8']
                zoom = view == len(LABELS)
                if zoom:
                    # Eight fine FP32 bins per code, centered on the code for zero.
                    width = 3.5 * scale
                    centers = (edges[:-1] + edges[1:]) / 2
                    bins = np.flatnonzero(np.abs(centers) < width)
                    counts = counts[bins]
                    edges = edges[bins[0]:bins[-1] + 2]
                    keep = np.abs(codes - zero) <= 3
                    codes, frequencies = codes[keep], frequencies[keep]
                else:
                    counts = counts.reshape(-1, 8).sum(axis=1)
                    edges = edges[::8]

                fp.stairs(counts.clip(min=0.5), edges, baseline=0.5, fill=True,
                          color='#92989c', linewidth=0.35)
                used = frequencies > 0
                quantized.vlines((codes[used] - zero) * scale, 0.5, frequencies[used],
                                 color='#17566a', linewidth=0.65 if zoom else 0.32)
                fp.set_title(titles[view], fontsize=8, pad=1.8)
                fp.set_yscale('log')
                fp.set_xlim(edges[0], edges[-1])
                ceiling = 9 if held_out else 8
                fp.set_ylim(0.8, 10**ceiling)
                fp.set_yticks([1, 10**ceiling], labels=['1', f'$10^{ceiling}$'])
                fp.yaxis.set_minor_locator(NullLocator())
                fp.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
                for ax in (fp, quantized):
                    ax.tick_params(length=1.6, width=0.5, pad=1, labelsize=7, labelleft=col == 0,
                                   labelbottom=ax is quantized)
                    ax.grid(axis='y', which='major', alpha=0.16, lw=0.5)
                if col == 0:
                    for ax, name in ((fp, 'FP32'), (quantized, 'INT8')):
                        ax.set_ylabel(name, fontsize=7.5, labelpad=1.3)
                        low, high = ax.get_yticklabels()
                        low.set_va('bottom')
                        high.set_va('top')
    legend = 'Activation value (decoded units)'
    if held_out:
        n = len(read(run / 'manifest.json')['images'])
        legend += f'   ·   Counts pooled over {n} held-out COCO images'
    fig.text(0.52, 0.014, legend, ha='center', fontsize=8)
    fig.savefig(figures / 'paired-histograms.pdf')
    plt.close(fig)


def input_example(directory, figures, diagnostics, obs, stats):
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.4, 2.8), layout='constrained', gridspec_kw={'width_ratios': [1, 1.6]}
    )
    inputs = np.load(directory / 'calibration_inputs.npy', mmap_mode='r')
    values = inputs[0, 0]
    image = left.imshow(values, cmap='viridis', interpolation='nearest')
    left.set(xlabel='Feature column', ylabel='Feature row')
    left.set_title('First calibration image, channel 0', loc='left', fontsize=9)
    fig.colorbar(image, ax=left, shrink=0.74)
    draw_hist(right, obs, 'X', stats)
    right.set_title('All 16 images, all input channels', loc='left', fontsize=9)
    right.set(xlabel='FP32 activation value', ylabel='Observer count')
    fig.savefig(figures / 'calibration-example.pdf')
    plt.close(fig)
    s = stats['X']
    lower, upper = s['selected']
    lines = [
        r'The upper-left $2\times3$ patch in the pictured channel is',
        r'\[X_{0:2,\,0:3,\,0}=' + matrix(values[:2, :3]) + r'.\]',
        rf'The observer saw values from {s["observed"][0]:.4f} to {s["observed"][1]:.4f}. '
        rf'It selected $[a,b]=[{lower:.5f},{upper:.5f}]$. Here both signs occur, giving',
        r'\[s_X=\frac{b-a}{255}='
        + f'{s["scale"]:.8f}'
        + r',\qquad z_X=-128-\operatorname{round}(a/s_X)='
        + str(s['zero'])
        + r'.\]',
        rf'Codes $-128$ and $127$ decode to {s["grid"][0]:.5f} and {s["grid"][1]:.5f}. '
        r'Rounding the zero-point shifts the grid endpoints slightly.',
    ]
    checkpoints = read(directory / 'input_progress.json')
    rows = [
        [
            str(row['images']),
            f'{row["min"]:.4f}',
            f'{row["max"]:.4f}',
            f'{row["scale"]:.8f}',
            str(row['zero']),
        ]
        for row in checkpoints
    ]
    (diagnostics / 'input-progress.tex').write_text(
        table(
            'rrrrr',
            ['Images seen', 'Observed min', 'Observed max', 'Candidate scale', 'Candidate zero'],
            rows,
        )
    )
    (diagnostics / 'input-example.tex').write_text('\n'.join(lines))


def weights(run, figures, diagnostics):
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 3.1), layout='constrained')
    rows = []
    for row, index in enumerate((3, 4)):
        with np.load(run / f'stage{index}/constants.npz') as c:
            for col, name in enumerate(('expansion', 'depthwise', 'projection')):
                ax = axes[row, col]
                scale = c[name + '_weight_scale']
                ax.scatter(
                    np.arange(len(scale)),
                    scale,
                    s=2,
                    alpha=0.48,
                    color=TEAL,
                    linewidths=0,
                    rasterized=True,
                )
                ax.set_yscale('log')
                ax.set_title(f'Stage {index} · {name}', loc='left', fontsize=9)
                ax.tick_params(labelsize=8)
                if name != 'depthwise':
                    w = c[name + '_fp'][0, :3]
                    q = c[name + '_weight'][0, :3]

                    def triple(a, digits):
                        return '$(' + ', '.join(f'{x:.{digits}f}' for x in a) + ')$'

                    rows.append(
                        [f'{index} / {name}', triple(w, 5), triple(q, 0), triple(q * scale[0], 5)]
                    )
    fig.supxlabel('Output filter index', fontsize=9)
    fig.supylabel('Weight scale (log scale)', fontsize=9)
    fig.savefig(figures / 'filter-scales.pdf', dpi=200)
    plt.close(fig)
    (diagnostics / 'pointwise-weights.tex').write_text(
        table('lrrr', ['Layer', '$W$', "$W'$", r'$\widehat W$'], rows)
    )


def worked(directory, diagnostics, index):
    graph = read(directory / 'graph.json')
    convolutions = [
        node['xnode_union']
        for node in graph['xnodes']
        if node['xnode_union_type'] in ('XNNConv2d', 'XNNDepthwiseConv2d')
    ]
    grids = {}
    for conv, labels in zip(convolutions, (('X', 'E'), ('G', 'D'), ('H', 'Y')), strict=True):
        for label, field in zip(labels, ('input1_id', 'output_id'), strict=True):
            grids[label] = graph['xvalues'][conv[field]]['xvalue_union']['quant_params']

    with (
        np.load(directory / 'constants.npz') as c,
        np.load(directory / 'float.npz') as f,
        np.load(directory / 'integer.npz') as q,
    ):
        rows = []
        for key in ('X', 'E', 'G', 'D', 'H', 'L', 'Y'):
            pos = 16 if key in ('X', 'E', 'G') else 8
            sample = (pos, slice(pos, pos + 2), slice(0, 2))
            captured = f[key]
            shape = rf'${captured.shape[0] * captured.shape[1]}\times {captured.shape[2]}$'
            if key == 'L':
                codes, decoded = 'folded into $Y$', '---'
            else:
                integers = q[key + '_q'][sample]
                grid = grids[key]
                values = grid['scale'] * (integers.astype(np.float32) - grid['zero_point'])
                codes = '$' + matrix(integers, None) + '$'
                decoded = '$' + matrix(values, 4) + '$'
            rows.append(['$' + key + '$', shape, '$' + matrix(captured[sample], 4) + '$', codes, decoded])
        lines = [
            r'\begin{center}\small\renewcommand{\arraystretch}{1.23}'
            + table(
                'lrrrr',
                ['Tensor', 'Matrix shape', 'FP32 baseline', 'INT8 codes', 'Decoded replay'],
                rows,
                '[3pt]',
            )
            + r'\end{center}'
        ]
        patch = f['G'][15:18, 15:18, 0]
        kernel = c['depthwise_fp'][0].reshape(3, 3)
        qw = c['depthwise_weight'][0].reshape(3, 3)
        sw = c['depthwise_weight_scale'][0]
        qp = q['G_q'][15:18, 15:18, 0]
        z = grids['G']['zero_point']
        products = (qp.astype('int32') - z) * qw
        bias = c['depthwise_fp_bias'][0]
        bq = int(c['depthwise_bias'][0, 0])
        acc = int(q['D_acc'][8, 8, 0])
        assert bq + products.sum() == acc
        assert abs(float((patch * kernel).sum() + bias) - float(f['D'][8, 8, 0])) < 1e-5
        lines += [
            r'\subsection*{One complete depthwise dot product}',
            r'At $(8,8,0)$ the FP32 operands are the patch of $G$ and the filter $K$.',
            r'\[G_{\rm patch}=' + matrix(patch) + r',\qquad K=' + matrix(kernel) + r'.\]',
            rf'The nine entrywise products sum to {float((patch * kernel).sum()):.7f}. Adding the FP32 bias '
            rf'{bias:.7f} gives $D={float(f["D"][8, 8, 0]):.7f}$. The filter scale is ${sw:.9f}$.',
            r"\[K'=" + matrix(qw, None) + r",\qquad \widehat K=s_w K'=" + matrix(qw * sw) + r'.\]',
            r'The replay takes its input codes from the preceding quantized expansion and FP32 GELU. '
            rf'Subtract $z_G={z}$ from each code before multiplying.',
            r"\[G'_{\rm patch}="
            + matrix(qp, None)
            + r",\qquad (G'_{\rm patch}-z_G)\odot K'="
            + matrix(products, None)
            + r'.\]',
            rf'The products sum to {int(products.sum())}. Adding the stored INT32 bias {bq} gives '
            rf'$A={acc}$. Multiplication by $s_Gs_w/s_D={grids["G"]["scale"] * sw / grids["D"]["scale"]:.9f}$, '
            rf'rounding, and adding $z_D={grids["D"]["zero_point"]}$ gives code '
            rf'${int(q["D_q"][8, 8, 0])}$. It decodes to {float(q["D"][8, 8, 0]):.7f}.',
        ]
        (diagnostics / f'worked-{index}.tex').write_text('\n'.join(lines))


def execution(run, tables):
    stages = [read(run / f'stage{i}/graph.json') for i in (3, 4)]
    names = [
        'Quantize $X$',
        'Transpose',
        'Expand',
        'Decode $E$',
        'GELU',
        'Quantize $G$',
        'Depthwise',
        'Decode $D$',
        'GELU',
        'Quantize $H$',
        'Project',
        'Transpose',
        'Decode $Y$',
    ]
    expected = [
        'Convert',
        'StaticTranspose',
        'Conv2d',
        'Convert',
        'ApproxGelu',
        'Convert',
        'DepthwiseConv2d',
        'Convert',
        'ApproxGelu',
        'Convert',
        'Conv2d',
        'StaticTranspose',
        'Convert',
    ]
    rows = []
    for j, name in enumerate(names):
        sizes = []
        for g in stages:
            node = g['xnodes'][j]
            assert node['xnode_union_type'] == 'XNN' + expected[j]
            vid = node['xnode_union']['output_id']
            v = g['xvalues'][vid]['xvalue_union']
            t = v.get('tensor_value', v)
            dtype = {'xnn_datatype_fp32': 'FP32', 'xnn_datatype_qint8': 'INT8'}[t['datatype']]
            size = np.prod(t['dims']) * (4 if dtype == 'FP32' else 1) / 2**20
            sizes.append(f'{size:g}')
        rows.append([str(j + 1), name, dtype, *sizes])
    (tables / 'execution.tex').write_text(
        table(
            'rllrr', ['Step', 'Operation', 'Output type', 'Stage 3 MiB', 'Stage 4 MiB'], rows
        )
    )


def results(run, diagnostics):
    data = [read(run / f'stage{i}/results.json') for i in (3, 4)]
    rows = []
    for m, name in [
        ('fp_runtime', 'FP32 vs. runtime'),
        ('replay_runtime', 'Replay vs. runtime'),
        ('folded', 'Folded vs. original FP32'),
    ]:
        rows.append([name, *[f'{d[m][key]:.6g}' for d in data for key in ('rmse', 'max')]])
    op_rows = [
        [f'${key}$', *[f'{d["operators"][key]["max"]:.3g}' for d in data]]
        for key in ('E', 'G', 'D', 'H', 'L', 'Y')
    ]
    checks = []
    for d in data:
        layers = d['checks'].values()
        acts = [v for layer in layers for v in layer['activation'].values()]
        checks.append(
            [
                str(sum(v['scale'] != 0 or v['zero'] != 0 for v in acts)) + ' / ' + str(len(acts)),
                f'{max(v["scale_max"] for v in layers):.3g}',
                f'{sum(v["channels"] for v in layers):,}',
                f'{sum(v["code_mismatches"] for v in layers):,} / {sum(v["count"] for v in layers):,}',
                f'{d["unequal"]:,} / {d["output_count"]:,}',
            ]
        )
    check_names = [
        'Activation grids with a mismatch',
        'Largest weight-scale difference',
        'Weight scales checked',
        'Unequal weight codes / total',
        'Unequal replay outputs / total',
    ]
    content = {
        'errors': table('lrrrr', ['Comparison', 'S3 RMSE', 'S3 max', 'S4 RMSE', 'S4 max'], rows),
        'checks': table(
            'lrr',
            ['Verification', 'Stage 3', 'Stage 4'],
            [[n, checks[0][i], checks[1][i]] for i, n in enumerate(check_names)],
        ),
        'op-errors': table('lrr', ['Matrix', 'Stage 3 max', 'Stage 4 max'], op_rows),
        'coordinate': table(
            'lrr',
            ['Output at $(8,8,0)$', 'Stage 3', 'Stage 4'],
            [
                [label, *[f'{d["coord"][key]:.8f}' for d in data]]
                for key, label in [('fp', 'FP32'), ('replay', 'Replay'), ('runtime', 'Runtime')]
            ],
        ),
    }
    total = sum(d['output_count'] for d in data)
    unequal = sum(d['unequal'] for d in data)
    content['agreement'] = (
        f'The integer replay matched {total - unequal:,} of {total:,} '
        'FP32 values returned by the two programs on the held-out image.'
    )
    for key, value in content.items():
        (diagnostics / f'{key}.tex').write_text(value)


def render(run, report):
    figures = report / 'figures'
    tables = report / 'tables'
    diagnostics = run / 'diagnostics'
    for directory in (figures, tables, diagnostics):
        directory.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams.update(
        {
            'font.size': 9,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.labelcolor': NAVY,
            'text.color': NAVY,
            'pdf.fonttype': 42,
        }
    )
    for i in (3, 4):
        histograms(run / f'stage{i}', figures, tables, diagnostics, i)
        worked(run / f'stage{i}', diagnostics, i)
    paired_histograms(run, diagnostics)
    weights(run, figures, diagnostics)
    execution(run, tables)
    results(run, diagnostics)
    output_maps(run, diagnostics)
    manifest = read(run / 'manifest.json')
    versions = manifest['versions']
    hashes = [
        manifest['checkpoint'],
        manifest['image_sha256'],
        manifest['programs']['3'],
        manifest['programs']['4'],
    ]
    names = ['checkpoint', 'trace image', 'stage 3 program', 'stage 4 program']
    identity = ', '.join(f'{name} \\texttt{{{h[:12]}}}' for name, h in zip(names, hashes, strict=True))
    (diagnostics / 'provenance.tex').write_text(
        f'Versions used were PyTorch {versions["torch"]}, torchao {versions["torchao"]}, '
        f'ExecuTorch {versions["executorch"]}. SHA-256 prefixes identify the {identity}.'
    )


def output_maps(run, diagnostics):
    maps = []
    for index in (3, 4):
        directory = run / f'stage{index}'
        with np.load(directory / 'integer.npz') as q, np.load(directory / 'float.npz') as f:
            maps.append(np.sqrt(np.mean(np.square(q['runtime'] - f['Y']), axis=2)))
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), layout='constrained')
    for index, ax, data in zip((3, 4), axes, maps, strict=True):
        im = ax.imshow(
            data, cmap='magma', interpolation='nearest', vmin=0, vmax=max(x.max() for x in maps)
        )
        ax.set(xlabel='Output column', ylabel='Output row', title=f'Stage {index}')
    fig.colorbar(im, ax=axes, label='RMS difference across channels', shrink=0.85)
    fig.savefig(diagnostics / 'output-differences.pdf')
    plt.close(fig)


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
    render(args.run_dir, args.report_dir)


if __name__ == '__main__':
    main()

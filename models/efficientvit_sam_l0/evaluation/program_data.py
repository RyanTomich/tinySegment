"""Read graph types, exact quantization parameters and constants from a shipped .pte."""

from copy import deepcopy
from importlib.resources import files
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from executorch.backends.xnnpack.serialization.xnnpack_graph_serialize import XNNHeader
from executorch.exir._serialize._program import deserialize_pte_binary, serialize_pte_binary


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

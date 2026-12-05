"""Generate report figures and LaTeX tables from a saved numerical trace."""

import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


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


def paired_histograms(run, figures):
    """Align each FP32 histogram with the observed INT8 codes in real units."""
    from matplotlib.ticker import MaxNLocator, NullLocator

    titles = ('Input $X$', 'Expand $E$', 'GELU $G$', 'Depthwise $D$',
              'GELU $H$', 'Project $Y$', '$X$ near zero')
    fig = plt.figure(figsize=(7.05, 5.4))
    groups = fig.add_gridspec(2, 1, left=0.082, right=0.988, bottom=0.065,
                              top=0.96, hspace=0.23)
    for group, index in zip(groups, (3, 4), strict=True):
        directory = run / f'stage{index}'
        stats = read(directory / 'paired_histograms.json')['tensors']
        bands = group.subgridspec(2, 1, hspace=0.48)
        grids = [band.subgridspec(2, columns, wspace=0.14, hspace=0.30)
                 for band, columns in zip(bands, (4, 3), strict=True)]
        fig.text(0.003, group.get_position(fig).y1 + 0.010, f'Stage {index}',
                 fontsize=9, fontweight='bold')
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
                          color='#789ca6', linewidth=0.4)
                used = frequencies > 0
                quantized.vlines((codes[used] - zero) * scale, 0.5, frequencies[used],
                                 color=TEAL, linewidth=0.65 if zoom else 0.32)
                fp.set_title(titles[view], fontsize=8.5, pad=3)
                fp.set_yscale('log')
                fp.set_xlim(edges[0], edges[-1])
                fp.set_ylim(0.8, 1e8)
                fp.set_yticks([1, 1e4, 1e8], labels=['1', '$10^4$', '$10^8$'])
                fp.yaxis.set_minor_locator(NullLocator())
                fp.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
                for ax in (fp, quantized):
                    ax.tick_params(length=1.8, pad=1.2, labelsize=7, labelleft=col == 0,
                                   labelbottom=ax is quantized)
                    ax.grid(axis='y', which='major', alpha=0.16, lw=0.5)
                if col == 0:
                    for ax, name in ((fp, 'FP32'), (quantized, 'INT8')):
                        ax.set_ylabel(name, fontsize=7.5, fontweight='bold')
    fig.text(0.535, 0.005, 'Activation value (decoded units)', ha='center', fontsize=8.5)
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
    paired_histograms(run, figures)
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

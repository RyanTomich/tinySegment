import csv
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image

from benchmarks import single_object as bench
from benchmarks.first_mask import first_mask


class SingleObjectBenchmarkTests(unittest.TestCase):
    def test_one_warmup_per_backend_then_measure_then_validate(self):
        manifest = {
            'prompt': 'bird',
            'fixtures': [{'file': f'{image}.jpg', 'bbox_xywh': [0, 0, 2, 2]} for image in 'abc'],
        }
        paths = {image: Path(f'{image}.jpg') for image in 'abc'}
        models = {backend: ('clip', backend, 'sam') for backend in bench.BACKENDS}
        phases = Mock()
        phases.validate_fixture.return_value = (1.0, np.ones((2, 2), dtype=bool))
        with patch.multiple(bench, first_mask=phases.first_mask, measure=phases.measure,
                            validate_fixture=phases.validate_fixture):
            rows, _ = bench.run_benchmark(models, paths, manifest)

        expected = [call.first_mask(*stages, paths['a'], ['bird']) for stages in models.values()]
        expected.append(call.measure(models, paths, ['bird']))
        expected.extend(call.validate_fixture(stages, path, ['bird'], [0, 0, 2, 2])
                        for stages in models.values() for path in paths.values())
        self.assertEqual(phases.mock_calls, expected)
        self.assertIs(rows, phases.measure.return_value)

    def test_stage_boundaries_and_plain_call(self):
        # The fake clock records which operation completed immediately before each timestamp.
        last_stage = ['jpeg']
        boundaries = []

        def clock():
            boundaries.append(last_stage[0])
            return 100 * len(boundaries)

        def complete(name, result=None):
            def call(*args, **kwargs):
                last_stage[0] = name
                return result
            return call

        text, detector, sam = Mock(), Mock(), Mock()
        text.encode.side_effect = complete('clip', 'embedding')
        detector.detect.side_effect = complete('detector', {'boxes': [[0, 0, 8, 8]]})
        sam.predictor.set_image.side_effect = complete('sam_image')
        sam.predictor.predict.side_effect = complete('sam_mask', 'mask')
        with TemporaryDirectory() as tmp, patch('benchmarks.first_mask.perf_counter_ns', side_effect=clock):
            image = Path(tmp) / 'fixture.jpg'
            Image.new('RGB', (8, 8)).save(image)
            ends = []
            self.assertEqual(first_mask(text, detector, sam, image, ['bird'], stage_ends=ends), 'mask')
            self.assertEqual(boundaries, ['jpeg', 'clip', 'detector', 'sam_image', 'sam_mask'])
            self.assertEqual(ends, [100, 200, 300, 400, 500])
            self.assertEqual(first_mask(text, detector, sam, image, ['bird']), 'mask')
            self.assertEqual(len(boundaries), 5)

    def test_schedule_and_raw_durations(self):
        images = dict.fromkeys(['a', 'b', 'c'])
        models = dict.fromkeys(bench.BACKENDS, (None, None, None))
        now = [0]

        def request(*args, stage_ends):
            for elapsed in (10, 20, 30, 40, 50):
                now[0] += elapsed
                if stage_ends is not None:
                    stage_ends.append(now[0])

        with (patch.object(bench, 'first_mask', side_effect=request),
              patch.object(bench, 'perf_counter_ns', side_effect=lambda: now[0]),
              redirect_stdout(StringIO())):
            rows = bench.measure(models, images, ['bird'])
        self.assertEqual(len(rows), 108)
        self.assertEqual(len({(r['pass'], r['round'], r['image_id'], r['backend']) for r in rows}), 108)
        positions = Counter((r['pass'], r['image_id'], r['backend'], r['backend_position']) for r in rows)
        self.assertEqual(set(positions.values()), {2})
        for row in rows:
            self.assertEqual(row['total_ns'], 150)
            if row['pass'] == 'profile':
                self.assertEqual([row[c] for c in bench.STAGES], [10, 20, 30, 40, 50])
            else:
                self.assertTrue(bench.STAGES.keys().isdisjoint(row))

    def test_report_uses_independent_totals_and_within_image_variance(self):
        images = ['000001', '000002', '000003']
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'measurements.csv'
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=bench.FIELDS)
                writer.writeheader()
                for mode in ('total', 'profile'):
                    for repeat, position, image, backend in bench.schedule(images):
                        ms = 100 * images.index(image) + repeat + 10 * list(bench.BACKENDS).index(backend)
                        row = {'pass': mode, 'round': repeat, 'image_id': image, 'backend': backend,
                               'backend_position': position, 'prompt': 'bird', 'total_ns': ms * 1_000_000}
                        if mode == 'profile':
                            row.update(dict.fromkeys(bench.STAGES, ms * 100_000))
                            row['total_ns'] += 10_000_000
                        writer.writerow(row)
            output = StringIO()
            with redirect_stdout(output):
                bench.report(path)
        report = output.getvalue()
        self.assertIn('| JPEG to first mask | 103.50 ± 1.87 | 113.50 ± 1.87 | 123.50 ± 1.87 |', report)
        self.assertIn('| YOLO detection | 10.35 ± 0.19 |', report)
        self.assertIn('000002 103.50 / 113.50 / 123.50', report)
        self.assertIn('PyTorch FP32 minus ExecuTorch/XNNPACK INT8: -20.00 [-20.00, -20.00]', report)

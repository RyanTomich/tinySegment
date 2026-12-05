import csv
from collections import Counter
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from benchmarks.experiments import single_object as bench
from benchmarks.experiments.first_mask import first_mask


class SingleObjectBenchmarkTests(unittest.TestCase):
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
        with TemporaryDirectory() as tmp, patch('benchmarks.experiments.first_mask.perf_counter_ns', side_effect=clock):
            image = Path(tmp) / 'fixture.jpg'
            Image.new('RGB', (8, 8)).save(image)
            ends = []
            self.assertEqual(first_mask(text, detector, sam, image, ['bird'], stage_ends=ends), 'mask')
            self.assertEqual(boundaries, ['jpeg', 'clip', 'detector', 'sam_image', 'sam_mask'])
            self.assertEqual(ends, [100, 200, 300, 400, 500])
            self.assertEqual(first_mask(text, detector, sam, image, ['bird']), 'mask')
            self.assertEqual(len(boundaries), 5)

    def test_single_object_requires_one_box(self):
        detector = Mock()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fixture.jpg'
            Image.new('RGB', (8, 8)).save(path)
            for count in (0, 2):
                detector.detect.return_value = {'boxes': [[0, 0, 8, 8]] * count}
                with self.subTest(count=count), self.assertRaisesRegex(ValueError, f'expected one detection, got {count}'):
                    first_mask(Mock(), detector, Mock(), path, ['bird'], require_single_box=True)

    def test_schedule_and_csv_durations_exclude_warmups_and_writes(self):
        images = dict.fromkeys(['a', 'b', 'c'])
        models = dict.fromkeys(['pytorch_fp32', 'xnnpack_fp32', 'xnnpack_int8'], (None, None, None))
        now = 0
        stream = StringIO()
        writer = csv.DictWriter(stream, fieldnames=bench.FIELDS)
        writer.writeheader()

        def request(*args, stage_ends=None, require_single_box):
            nonlocal now
            self.assertTrue(require_single_box)
            for elapsed in (10, 20, 30, 40, 50):
                now += elapsed
                if stage_ends is not None:
                    stage_ends.append(now)

        def write_row(row):
            nonlocal now
            now += 1000
            writer.writerow(row)

        with (patch.object(bench, 'first_mask', side_effect=request) as infer,
              patch.object(bench, 'perf_counter_ns', side_effect=lambda: now)):
            bench.measure(models, images, ['bird'], write_row)
        self.assertEqual(infer.call_count, 3 + 108)
        stream.seek(0)
        rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 108)
        self.assertEqual(len({(r['pass'], r['round'], r['image_id'], r['backend']) for r in rows}), 108)
        positions = Counter((r['pass'], r['image_id'], r['backend'], r['backend_position']) for r in rows)
        self.assertEqual(set(positions.values()), {2})
        for row in rows:
            self.assertEqual(int(row['total_ns']), 150)
            if row['pass'] == 'profile':
                self.assertEqual([int(row[c]) for c in bench.STAGES], [10, 20, 30, 40, 50])
            else:
                self.assertTrue(all(row[c] == '' for c in bench.STAGES))

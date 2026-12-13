import csv
from collections import Counter
from io import StringIO
import unittest
from unittest.mock import Mock, patch

from benchmarks.experiments import sam_single_object_latency as bench
from benchmarks.experiments.sam_first_mask import first_mask


class SingleObjectBenchmarkTests(unittest.TestCase):
    def test_stage_boundaries_and_plain_call(self):
        sam = Mock()
        image, box = object(), object()
        ends = []
        with patch('benchmarks.experiments.sam_first_mask.perf_counter_ns', side_effect=[100, 150]) as clock:
            result = first_mask(sam, image, box, stage_ends=ends)
            self.assertIs(result, sam.predictor.predict.return_value)
            sam.predictor.set_image.assert_called_once_with(image)
            sam.predictor.predict.assert_called_once_with(box=box, multimask_output=False)
            self.assertEqual(ends, [100, 150])
            first_mask(sam, image, box)
            self.assertEqual(clock.call_count, 2)

    def test_schedule_and_csv_durations_exclude_warmups_and_writes(self):
        images = {name: (name, object()) for name in ('a', 'b', 'c')}
        models = dict.fromkeys(['pytorch_fp32', 'xnnpack_fp32', 'xnnpack_int8'])
        now = 0
        stream = StringIO()
        writer = csv.DictWriter(stream, fieldnames=bench.FIELDS)
        writer.writeheader()

        def request(sam, image, box, *, stage_ends=None):
            nonlocal now
            self.assertIs(box, images[image][1])
            for elapsed in (40, 50):
                now += elapsed
                if stage_ends is not None:
                    stage_ends.append(now)

        def write_row(row):
            nonlocal now
            now += 1000
            writer.writerow(row)

        with (patch.object(bench, 'first_mask', side_effect=request) as infer,
              patch.object(bench, 'perf_counter_ns', side_effect=lambda: now)):
            bench.measure(models, images, write_row)
        self.assertEqual(infer.call_count, 3 + 108)
        stream.seek(0)
        rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 108)
        self.assertEqual(len({(r['pass'], r['round'], r['image_id'], r['backend']) for r in rows}), 108)
        positions = Counter((r['pass'], r['image_id'], r['backend'], r['backend_position']) for r in rows)
        self.assertEqual(set(positions.values()), {2})
        for row in rows:
            self.assertEqual(int(row['total_ns']), 90)
            if row['pass'] == 'profile':
                self.assertEqual([int(row[c]) for c in bench.STAGES], [40, 50])
            else:
                self.assertTrue(all(row[c] == '' for c in bench.STAGES))

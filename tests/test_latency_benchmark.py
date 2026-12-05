import csv
from io import StringIO
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from benchmarks import latency
from models.efficientvit_sam_l0.baseline.loader import Segmenter


class LatencyBenchmarkTests(TestCase):
    def test_whole_request_and_component_times_for_all_boxes(self):
        for count in (0, 2):
            with self.subTest(count=count):
                now = 0

                def advance(duration, value):
                    def stage(*args, **kwargs):
                        nonlocal now
                        now += duration
                        return value
                    return stage

                image = Image.new('RGB', (8, 8))
                boxes = [[0, 0, 3, 3], [4, 4, 8, 8]][:count]
                text = Mock()
                text.encode.side_effect = advance(20, 'embedding')
                detector = Mock()
                detector.detect.side_effect = advance(30, {'boxes': boxes})
                sam = Segmenter.__new__(Segmenter)
                predictor = sam.predictor = Mock()
                predictor.set_image.side_effect = advance(40, None)
                prediction = (np.ones((1, 8, 8), dtype=bool), [1.0], None)
                predictor.predict.side_effect = advance(50, prediction)

                # Work inside segment_image but outside the five named component calls.
                segment_image = latency.segment_image

                def segment(*args, **kwargs):
                    nonlocal now
                    now += 7
                    return segment_image(*args, **kwargs)

                stream = StringIO()
                writer = csv.DictWriter(stream, fieldnames=['pass', 'sample', 'detections', 'total_ns', *latency.STAGES])
                writer.writeheader()

                def write_row(row):
                    nonlocal now
                    now += 1000
                    writer.writerow(row)

                with (patch.object(latency, 'read_image', advance(10, image)),
                      patch.object(latency, 'segment_image', segment),
                      patch.object(latency, 'perf_counter_ns', side_effect=lambda: now) as clock):
                    latency.profile((text, detector, sam), 'bus.jpg', 'person', image_size=640,
                                    warmups=1, samples=2, write_row=write_row)

                stream.seek(0)
                rows = list(csv.DictReader(stream))
                self.assertEqual([(r['pass'], r['sample']) for r in rows],
                                 [('total', '1'), ('total', '2'), ('stages', '1'), ('stages', '2')])
                self.assertTrue(all(int(r['detections']) == count for r in rows))
                sam_image = 40 if count else 0
                for row in rows[:2]:
                    self.assertEqual(int(row['total_ns']), 67 + sam_image + 50 * count)
                    self.assertTrue(all(row[field] == '' for field in latency.STAGES))
                for row in rows[2:]:
                    self.assertEqual(row['total_ns'], '')
                    self.assertEqual([int(row[field]) for field in latency.STAGES], [10, 20, 30, sam_image, 50 * count])
                self.assertEqual(text.encode.call_count, 5)
                self.assertEqual(predictor.predict.call_count, 5 * count)
                # Two clock reads per whole request, then two per executed stage call.
                self.assertEqual(clock.call_count, 4 + 4 * (3 + bool(count) + count))

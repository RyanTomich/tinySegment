import csv
from io import StringIO
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from benchmarks import pipeline_latency as latency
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
                fields = ['pass', 'sample', 'image_position', 'image', 'prompt', 'detections', 'clip_cache_hit', 'total_ns', *latency.STAGES]
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()

                def write_row(row):
                    nonlocal now
                    now += 1000
                    writer.writerow(row)

                with (patch.object(latency, 'read_image', advance(10, image)),
                      patch.object(latency, 'segment_image', segment),
                      patch.object(latency, 'perf_counter_ns', side_effect=lambda: now) as clock):
                    latency.profile((text, detector, sam), 'bus.jpg', 'person', image_size=640,
                                    warmups=1, samples=3, write_row=write_row)

                stream.seek(0)
                rows = list(csv.DictReader(stream))
                self.assertEqual([(r['pass'], r['sample']) for r in rows],
                                 [(mode, str(run)) for mode in ('total', 'stages') for run in (1, 2, 3)])
                self.assertTrue(all(int(r['detections']) == count for r in rows))
                self.assertEqual([r['clip_cache_hit'] for r in rows], ['False'] * 6)
                sam_image = 40 if count else 0
                for row in rows[:3]:
                    self.assertEqual(int(row['total_ns']), 67 + sam_image + 50 * count)
                    self.assertTrue(all(row[field] == '' for field in latency.STAGES))
                for row in rows[3:]:
                    self.assertEqual(row['total_ns'], '')
                    self.assertEqual([int(row[field]) for field in latency.STAGES], [10, 20, 30, sam_image, 50 * count])
                self.assertEqual(text.encode.call_count, 7)
                self.assertEqual(predictor.predict.call_count, 7 * count)
                # Two clock reads per whole request, then two per executed stage call.
                self.assertEqual(clock.call_count, 6 + 6 * (3 + bool(count) + count))

    def test_three_images_reuse_prompt_within_each_run(self):
        images = ('a.jpg', 'b.jpg', 'c.jpg')
        text, detector, sam = Mock(), Mock(), Mock()
        detector.detect.return_value = {'boxes': []}
        rows = []
        with patch.object(latency, 'read_image', side_effect=lambda path: path):
            latency.profile((text, detector, sam), images[0], 'person', next_images=images[1:],
                            image_size=640, warmups=0, samples=3, write_row=rows.append)
        for mode in ('total', 'stages'):
            measured = [row for row in rows if row['pass'] == mode]
            self.assertEqual([row['image'] for row in measured], list(images) * 3)
            self.assertEqual([row['sample'] for row in measured], [1, 1, 1, 2, 2, 2, 3, 3, 3])
            self.assertEqual([row['image_position'] for row in measured], [1, 2, 3] * 3)
            self.assertEqual([row['clip_cache_hit'] for row in measured], [False, True, True] * 3)
        self.assertTrue(all(row['clip_ns'] == 0 for row in rows if row['pass'] == 'stages' and row['clip_cache_hit']))
        self.assertEqual(text.encode.call_count, 6)
        for stage in (detector.detect, sam.segment):
            self.assertEqual([call.args[0] for call in stage.call_args_list], list(images) * 6)

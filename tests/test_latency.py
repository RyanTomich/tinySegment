"""Measurement boundaries, prompt caching and balanced benchmark schedules."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from benchmarks import clip_text_latency, pipeline_latency as latency
from benchmarks.experiments import sam_first_mask, sam_single_object_latency as single
from models.efficientvit_sam_l0.baseline.loader import Segmenter


class Clock:
    """Only simulated work advances the clock, in nanoseconds."""
    now = 0

    def read(self):
        return self.now

    def timed(self, duration, result=None):
        def run(*args, **kwargs):
            self.now += duration
            return result
        return run


class PipelineLatencyTests(unittest.TestCase):
    def test_total_includes_overhead_and_stages_sum_all_masks(self):
        for count in (0, 2):
            with self.subTest(boxes=count):
                clock = Clock()
                text, detector = Mock(), Mock()
                image = Image.new('RGB', (8, 8))
                boxes = [[0, 0, 3, 3], [4, 4, 8, 8]][:count]
                text.encode.side_effect = clock.timed(20, 'embedding')
                detector.detect.side_effect = clock.timed(30, {'boxes': boxes})
                sam = Segmenter.__new__(Segmenter)
                sam.predictor = Mock()
                sam.predictor.set_image.side_effect = clock.timed(40)
                sam.predictor.predict.side_effect = clock.timed(50, (np.ones((1, 8, 8), bool), [1.], None))
                segment_image = latency.segment_image
                rows = []

                def segment(*args, **kwargs):
                    clock.now += 7  # Request overhead outside any named stage.
                    return segment_image(*args, **kwargs)

                def write(row):
                    clock.now += 1000
                    rows.append(row)

                with (patch.object(latency, 'read_image', clock.timed(10, image)),
                      patch.object(latency, 'segment_image', segment),
                      patch.object(latency, 'perf_counter_ns', clock.read)):
                    latency.profile((text, detector, sam), 'bus.jpg', 'person', image_size=640,
                                    samples=1, write_row=write)
                total, stages = rows
                expected = dict(image_ns=10, clip_ns=20, detector_ns=30,
                                sam_image_ns=40 if count else 0, sam_mask_ns=50 * count)
                self.assertEqual(total['total_ns'], sum(expected.values()) + 7)
                self.assertTrue(expected.keys().isdisjoint(total))
                self.assertNotIn('total_ns', stages)
                self.assertEqual({key: stages[key] for key in expected}, expected)
                self.assertEqual([r['detections'] for r in rows], [count, count])
                self.assertEqual(text.encode.call_count, 3)  # Warmup plus both passes.

    def test_cache_resets_each_run_and_tracks_prompt_changes(self):
        text, detector, sam = Mock(), Mock(), Mock()
        detector.detect.return_value = {'boxes': []}
        rows = []
        with patch.object(latency, 'read_image', side_effect=lambda path: path):
            latency.profile((text, detector, sam), 'a', 'person', next_images=['b'],
                            next_requests=[('c', 'bus'), ('d', 'person')], image_size=640,
                            samples=2, write_row=rows.append)
        for mode in ('total', 'stages'):
            measured = [r for r in rows if r['pass'] == mode]
            self.assertEqual([r['image'] for r in measured], list('abcd') * 2)
            self.assertEqual([r['clip_cache_hit'] for r in measured], [False, True, False, False] * 2)
            if mode == 'stages':
                self.assertTrue(all(r['clip_ns'] == 0 for r in measured if r['clip_cache_hit']))

    def test_sequence_median_uses_per_run_sums(self):
        rows = []
        for sample, times in enumerate(((2, 10), (8, 1), (5, 9)), start=1):
            for position, duration in enumerate(times, start=1):
                request = dict(sample=sample, image_position=position, image='bus.jpg',
                               prompt='person', detections=1, clip_cache_hit='False')
                rows.append({**request, 'pass': 'total', 'total_ns': duration * 1_000_000})
                rows.append({**request, 'pass': 'stages', **dict.fromkeys(latency.STAGES, 0)})
        output = StringIO()
        with redirect_stdout(output):
            latency.print_summary(rows)
        # Median of (12, 9, 14) differs from the sum of per-image medians (5 + 9).
        self.assertRegex(output.getvalue(), r'Median sequence total\s+12(?:\.0+)? ms')


class ClipLatencyTests(unittest.TestCase):
    def test_balanced_order_and_excluded_warmups(self):
        for size in (2, 3):
            with self.subTest(encoders=size):
                clock = Clock()
                calls = []

                def encode(name):
                    calls.append(name)
                    clock.now += 10_000_000 if len(calls) <= size else 1_000_000

                encoders = {i: Mock(encode=lambda labels, name=i: encode(name)) for i in range(size)}
                with patch.object(clip_text_latency, 'perf_counter_ns', clock.read):
                    samples = clip_text_latency.collect(encoders, ['person'], warmups=1, samples=size)
                self.assertEqual(samples, {i: [1.] * size for i in encoders})
                for position in range(size):
                    self.assertCountEqual(calls[size + position::size], encoders)


class SamLatencyTests(unittest.TestCase):
    def test_balanced_schedule_and_first_mask_boundaries(self):
        clock = Clock()
        images = {name: (name, object()) for name in ('a', 'b', 'c')}
        models = {name: Mock() for name in ('fp32', 'compiled', 'int8')}
        for model in models.values():
            model.predictor.set_image.side_effect = clock.timed(40)
            model.predictor.predict.side_effect = clock.timed(50)
        rows = []

        def write(row):
            clock.now += 1000
            rows.append(row)

        with (patch.object(single, 'perf_counter_ns', clock.read),
              patch.object(sam_first_mask, 'perf_counter_ns', clock.read)):
            single.measure(models, images, write)
        for model in models.values():
            predictor = model.predictor
            self.assertEqual(predictor.predict.call_count, single.WARMUPS + 2 * single.ROUNDS * len(images))
            for start, end in zip(predictor.set_image.call_args_list, predictor.predict.call_args_list, strict=True):
                self.assertIs(end.kwargs['box'], images[start.args[0]][1])
                self.assertFalse(end.kwargs['multimask_output'])
        for mode in ('profile', 'total'):
            measured = [r for r in rows if r['pass'] == mode]
            pairs = Counter((r['round'], r['image_id'], r['backend']) for r in measured)
            self.assertEqual(set(pairs.values()), {1})
            positions = Counter((r['image_id'], r['backend'], r['backend_position']) for r in measured)
            self.assertEqual(len(positions), len(images) * len(models) ** 2)
            self.assertEqual(set(positions.values()), {single.ROUNDS // len(models)})
            for row in measured:
                self.assertEqual(row['total_ns'], 90)
                if mode == 'profile':
                    self.assertEqual([row[k] for k in single.STAGES], [40, 50])
                else:
                    self.assertTrue(set(single.STAGES).isdisjoint(row))

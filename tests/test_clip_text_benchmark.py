"""Scheduling for the paired CLIP text-encoding benchmark."""
import unittest
from unittest.mock import patch

from benchmarks.clip_text_latency import collect


class ClipTextBenchmarkTests(unittest.TestCase):
    def test_warmups_alternate_and_are_excluded_from_samples(self):
        calls = []

        class Encoder:
            def __init__(self, name):
                self.name = name

            def encode(self, labels):
                calls.append(self.name)
                return labels

        encoders = {'baseline': Encoder('baseline'), 'tinyclip': Encoder('tinyclip')}
        now = [0]

        def clock():
            now[0] += 1_000_000
            return now[0]

        with patch('benchmarks.clip_text_latency.perf_counter_ns', side_effect=clock):
            samples = collect(encoders, ['person'], warmups=2, samples=4)
        self.assertEqual(calls, ['baseline', 'tinyclip', 'tinyclip', 'baseline',
                                 'baseline', 'tinyclip', 'tinyclip', 'baseline',
                                 'baseline', 'tinyclip', 'tinyclip', 'baseline'])
        self.assertEqual(samples['baseline'], [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(samples['tinyclip'], [1.0, 1.0, 1.0, 1.0])

    def test_three_variants_rotate_the_starting_encoder(self):
        calls = []

        class Encoder:
            def __init__(self, name):
                self.name = name

            def encode(self, labels):
                calls.append(self.name)

        names = ('baseline', 'tinyclip', 'tinyclip_int8')
        encoders = {name: Encoder(name) for name in names}
        with patch('benchmarks.clip_text_latency.perf_counter_ns', side_effect=lambda: 0):
            collect(encoders, ['person'], warmups=0, samples=3)
        self.assertEqual(calls, ['baseline', 'tinyclip', 'tinyclip_int8',
                                 'tinyclip', 'tinyclip_int8', 'baseline',
                                 'tinyclip_int8', 'baseline', 'tinyclip'])

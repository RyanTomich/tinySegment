"""Offline scoring helpers for the quantized Moonshine checkpoint."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from models.moonshine_tiny_streaming_en.evaluation.moonshine_speech_evaluate import (
    load_manifest, normalize, verified_entries, word_errors,
)


class BenchmarkScoringTests(unittest.TestCase):
    def test_normalize_and_edit_distance(self):
        self.assertEqual(normalize('Reachy, USB-C!'), ['reachy', 'usb', 'c'])
        self.assertEqual(word_errors(['a', 'b'], ['a', 'c']), (1, 2))
        self.assertEqual(word_errors(['a'], []), (1, 1))

    def test_manifest_reads_wav_relative_to_the_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / 'clip.wav'
            samples = np.zeros(160, dtype=np.int16)
            with wave.open(str(audio), 'wb') as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(16000)
                handle.writeframes(samples.tobytes())
            manifest = root / 'clips.jsonl'
            manifest.write_text(json.dumps({'audio': 'clip.wav', 'text': 'hello'}) + '\n', encoding='utf-8')
            clips = load_manifest(manifest)
            self.assertEqual(clips[0]['text'], 'hello')
            self.assertEqual(clips[0]['audio'].shape, (160,))

    def test_checkpoint_identity_rejects_a_different_revision(self):
        with self.assertRaisesRegex(ValueError, 'quantized_26_11_02'):
            with patch('models.moonshine_tiny_streaming_en.evaluation.moonshine_speech_evaluate.manifest_entries',
                       return_value=[{'file': 'x', 'url': 'https://example.invalid/other/adapter.ort', 'sha256': 'abc'}]):
                verified_entries(Path('.'))

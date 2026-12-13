"""Depth-pruned INT8 CLIP text encoder."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from models.clip_vit_b32.pruned_int8.loader import load_text_encoder
from models.clip_vit_b32.text_quant.model import TextTower, quantize_tower
from tinysegment.pipeline import VARIANTS, load_stage


class PrunedClipInt8Tests(unittest.TestCase):
    def test_variant_is_registered(self):
        self.assertIn('pruned', VARIANTS['clip'])
        self.assertIn('pruned_int8', VARIANTS['clip'])

    def test_missing_fp32_artifact_names_the_build(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, 'pruned.build'):
                load_stage('clip', 'pruned', weights_dir=directory)

    def test_six_layer_tower_quantizes_and_reloads(self):
        source = TextTower(layers=6)
        quantized = quantize_tower(source, 8)
        self.assertEqual(len(quantized.transformer), 6)
        restored = TextTower(8, layers=6)
        restored.load_state_dict(quantized.state_dict())
        tokens = torch.zeros(1, 77, dtype=torch.long)
        tokens[0, 0] = 49406
        tokens[0, 1] = 1000
        tokens[0, 2] = 49407
        with torch.inference_mode():
            left = quantized.encode_text(tokens)
            right = restored.encode_text(tokens)
        torch.testing.assert_close(left, right)

    def test_missing_artifact_names_the_build(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, 'pruned_int8.build'):
                load_stage('clip', 'pruned_int8', weights_dir=directory)

    def test_checksum_mismatch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / 'clip_vit_b32' / 'pruned_int8' / 'artifacts'
            root.mkdir(parents=True)
            (root / 'text-int8.pt').write_bytes(b'weights')
            manifest = {
                'kept_layers': [0, 2, 4, 6, 8, 10],
                'artifact': {'file': 'text-int8.pt', 'sha256': '0' * 64, 'bytes': 7},
            }
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                load_text_encoder(weights_dir=directory)


if __name__ == '__main__':
    unittest.main()

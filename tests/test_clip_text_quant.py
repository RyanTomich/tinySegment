"""Weight-only CLIP text quantization and variant registration."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from models.clip_vit_b32.text_quant.model import TextTower
from models.clip_vit_b32.text_quant.quantize import quantize_matrix
from models.clip_vit_b32.int8.loader import load_text_encoder as load_int8
from models.clip_vit_b32.xnnpack_int8.loader import load_text_encoder as load_xnnpack
from models.clip_vit_b32.xnnpack_int8.loader import read_manifest
from tinysegment.pipeline import VARIANTS, load_stage


class ClipTextQuantTests(unittest.TestCase):
    def test_symmetric_round_trip_stays_within_half_a_bin(self):
        weight = torch.tensor([[1.0, -2.0, 0.5], [0.0, 0.0, 0.0]])
        for bits, qmax in ((8, 127), (16, 32767)):
            codes, scale = quantize_matrix(weight, bits)
            restored = codes.float() * scale.unsqueeze(1)
            self.assertEqual(tuple(codes.shape), (2, 3))
            self.assertTrue(torch.equal(restored[1], torch.zeros(3)))
            self.assertLess(float((restored[0] - weight[0]).abs().max()), float(scale[0]) * 0.5 + 1e-5)
            self.assertLessEqual(int(codes.abs().max()), qmax)

    def test_scale_is_independent_per_row(self):
        weight = torch.tensor([[1.0, -1.0], [0.1, -0.1]])
        _, scale = quantize_matrix(weight, 8)
        self.assertGreater(float(scale[0]), float(scale[1]))

    def test_quantized_state_dict_reloads(self):
        original = TextTower(8)
        restored = TextTower(8)
        restored.load_state_dict(original.state_dict())
        self.assertTrue(torch.equal(original.token_embedding.codes, restored.token_embedding.codes))

    def test_variants_are_registered(self):
        for name in ('int16', 'int8', 'xnnpack_int8'):
            self.assertIn(name, VARIANTS['clip'])

    def test_missing_weight_artifact_names_the_build(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, 'int8.build'):
                load_stage('clip', 'int8', weights_dir=directory)
            with self.assertRaisesRegex(FileNotFoundError, 'int16.build'):
                load_stage('clip', 'int16', weights_dir=directory)

    def test_weight_checksum_mismatch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / 'clip_vit_b32' / 'int8' / 'artifacts'
            root.mkdir(parents=True)
            (root / 'text-int8.pt').write_bytes(b'weights')
            manifest = {'artifact': {'file': 'text-int8.pt', 'sha256': '0' * 64, 'bytes': 7}}
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                load_int8(weights_dir=directory)

    def test_missing_program_names_the_build(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, 'xnnpack_int8.build'):
                load_xnnpack(weights_dir=directory)

    def test_static_program_requires_cpu(self):
        with self.assertRaisesRegex(ValueError, 'CPU'):
            load_xnnpack(device='cuda')

    def test_static_program_checksum_mismatch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'text-int8.pte').write_bytes(b'program')
            (root / 'token-int8.pt').write_bytes(b'tokens')
            manifest = {
                'programs': {'text-int8.pte': {'sha256': '0' * 64, 'bytes': 7}},
                'token_table': {'file': 'token-int8.pt', 'sha256': '0' * 64, 'bytes': 6},
            }
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                read_manifest(root)


if __name__ == '__main__':
    unittest.main()

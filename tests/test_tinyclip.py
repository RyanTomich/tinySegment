"""TinyCLIP text-stage selection and checkpoint loading."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from models.clip_vit_b32.tinyclip.loader import load_text_encoder
from models.clip_vit_b32.tinyclip.model import TinyCLIP
from tinysegment.pipeline import VARIANTS, load_stage


class TinyCLIPTests(unittest.TestCase):
    def test_variant_is_selectable(self):
        self.assertIn('tinyclip', VARIANTS['clip'])

    def test_missing_checkpoint_names_setup(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, 'setup-weights --tinyclip'):
                load_stage('clip', 'tinyclip', weights_dir=directory)

    def test_published_checksum_is_required(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'clip_vit_b32/tinyclip/artifacts/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M.pt'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'not a checkpoint')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                load_text_encoder(weights_dir=directory)

    def test_dataparallel_prefix_loads(self):
        model = TinyCLIP()
        weights = {}
        for key, value in model.state_dict().items():
            if key.endswith('_qkv_same_embed_dim'):
                continue
            head, _, tail = key.partition('.')
            weights[f'{head}.module.{tail}'] = value.half()
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'tinyclip.pt'
            torch.save({'state_dict': weights}, path)
            stage = load_text_encoder(checkpoint=path)
            features = stage.encode(['red bus', 'a person'])
        self.assertEqual(tuple(features.shape), (1, 2, 512))
        self.assertTrue(torch.allclose(features.norm(dim=-1), torch.ones(1, 2), atol=1e-5))
        self.assertFalse(stage.model.training)
        self.assertEqual(stage.metadata['variant'], 'tinyclip')

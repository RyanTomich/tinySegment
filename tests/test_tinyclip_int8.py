"""Linear attention rewrite and INT8 program contracts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn

from models.clip_vit_b32.tinyclip_int8.loader import load_text_encoder, read_manifest
from models.clip_vit_b32.tinyclip_int8.rewrite import linear_attention_from


class TinyCLIPInt8Tests(unittest.TestCase):
    def test_linear_attention_matches_fused_weights(self):
        fused = nn.MultiheadAttention(32, 4)
        explicit = linear_attention_from(fused)
        tokens = torch.randn(5, 2, 32)
        mask = torch.triu(torch.full((5, 5), float('-inf')), diagonal=1)
        with torch.no_grad():
            expected = fused(tokens, tokens, tokens, need_weights=False, attn_mask=mask)[0]
            actual = explicit(tokens, tokens, tokens, need_weights=False, attn_mask=mask)[0]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_missing_program_names_the_build(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, 'tinyclip_int8.build'):
                load_text_encoder(weights_dir=directory)

    def test_requires_cpu(self):
        with self.assertRaisesRegex(ValueError, 'CPU'):
            load_text_encoder(device='cuda')

    def test_program_checksum_mismatch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('text-int8.pte', 'vision-int8.pte'):
                (root / name).write_bytes(b'program')
            manifest = {'programs': {name: {'sha256': '0' * 64, 'bytes': 7}
                                     for name in ('text-int8.pte', 'vision-int8.pte')}}
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                read_manifest(root)

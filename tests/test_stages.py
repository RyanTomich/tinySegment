"""Numerical and input/output contracts of the three vision stages."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from models.clip_vit_b32.pruned_xnnpack_int8.build import PrunedBody
from models.clip_vit_b32.text_quant.model import CONTEXT, TextTower, quantize_tower
from models.clip_vit_b32.text_quant.quantize import QuantizedLinear, quantize_matrix
from models.clip_vit_b32.tinyclip.model import TinyCLIP
from models.clip_vit_b32.tinyclip_int8.rewrite import linear_attention_from
from models.efficientvit_sam_l0.baseline.loader import Segmenter
from models.yolo_world_v2_small.baseline.loader import Detector
from tinysegment.pipeline import load_stage


class TextEncoderTests(unittest.TestCase):
    def test_tinyclip_loads_prefixed_weights_and_normalizes_nonempty_prompts(self):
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
            stage = load_stage('clip', 'tinyclip', checkpoint=path)
            with self.assertRaises(ValueError):
                stage.encode([' '])
            features = stage.encode(['red bus', 'a person'])
        self.assertEqual(tuple(features.shape), (1, 2, 512))
        self.assertTrue(torch.allclose(features.norm(dim=-1), torch.ones(1, 2), atol=1e-5))
        self.assertFalse(stage.model.training)
        self.assertEqual(stage.metadata['variant'], 'tinyclip')

    def test_linear_attention_matches_fused_weights(self):
        fused = nn.MultiheadAttention(32, 4)
        explicit = linear_attention_from(fused)
        tokens = torch.randn(5, 2, 32)
        mask = torch.triu(torch.full((5, 5), float('-inf')), diagonal=1)
        with torch.no_grad():
            expected = fused(tokens, tokens, tokens, need_weights=False, attn_mask=mask)[0]
            actual = explicit(tokens, tokens, tokens, need_weights=False, attn_mask=mask)[0]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


class QuantizationTests(unittest.TestCase):
    def test_per_row_quantization_stays_within_half_a_bin(self):
        weight = torch.tensor([[1., -2., .5], [.1, -.1, .01], [0., 0., 0.]])
        for bits, qmax in ((8, 127), (16, 32767)):
            with self.subTest(bits=bits):
                codes, scale = quantize_matrix(weight, bits)
                restored = codes.float() * scale[:, None]
                self.assertGreater(scale[0], scale[1])
                self.assertLessEqual(int(codes.int().abs().max()), qmax)
                self.assertTrue(((restored - weight).abs() <= scale[:, None] / 2 + 1e-6).all())
                torch.testing.assert_close(restored[2], weight[2])

    @patch('models.clip_vit_b32.text_quant.model.VOCAB', 16)
    @torch.no_grad()
    def test_pruned_tower_preserves_embeddings_through_reload_and_export(self):
        # Small synthetic vocabulary, two different end-token positions.
        tokens = torch.zeros(2, CONTEXT, dtype=torch.long)
        tokens[0, :3] = torch.tensor([14, 3, 15])
        tokens[1, :4] = torch.tensor([14, 2, 7, 15])
        source = TextTower(layers=6, mlp_width=64)
        nn.init.normal_(source.positional_embedding, std=0.01)
        quantized = quantize_tower(source, 8)
        restored = TextTower(8, layers=6, mlp_width=64)
        restored.load_state_dict(quantized.state_dict())
        expected = quantized.encode_text(tokens)
        torch.testing.assert_close(restored.encode_text(tokens), expected)

        hidden = restored.token_embedding(tokens) + restored.positional_embedding
        body = PrunedBody(restored)
        self.assertFalse(any(isinstance(m, QuantizedLinear) for m in body.modules()))
        self.assertTrue(torch.isfinite(body.transformer[0].attn_mask).all())
        torch.testing.assert_close(body(hidden, tokens.argmax(dim=1)), expected)


class DetectorTests(unittest.TestCase):
    def test_embeddings_must_be_finite_and_match_labels(self):
        detector = Detector(nn.Linear(1, 1), Path('unused.pt'), 'detector')
        for features in (torch.zeros(1, 1, 512), torch.zeros(1, 2, 256), torch.full((1, 2, 512), torch.nan)):
            with self.subTest(shape=features.shape), self.assertRaisesRegex(ValueError, 'Embeddings'):
                detector.detect(Image.new('RGB', (8, 8)), features, ['person', 'bus'])

    def test_demo_letterbox_maps_landscape_boxes_back_to_the_camera(self):
        detector = Detector(nn.Linear(1, 1), Path('unused.pt'), 'detector')
        image = Image.new('RGB', (800, 450))
        tensor = detector.preprocess(image, (640, 480))
        self.assertEqual(tuple(tensor.shape), (1, 3, 640, 480))
        # Resized frame occupies rows 185..454, with 0.6 detector pixels per camera pixel.
        boxes = torch.tensor([[60, 215, 300, 395, .9, 0], [30, 10, 90, 80, .8, 0]])
        with patch('ultralytics.utils.nms.non_max_suppression', return_value=[boxes]):
            result = detector.postprocess(None, tensor.shape[2:], image.size, 1)
        np.testing.assert_allclose(result['boxes'], [[100, 50, 500, 350]], rtol=1e-6)
        self.assertEqual(result['class_ids'], [0])


class SegmenterTests(unittest.TestCase):
    def test_masks_and_scores_follow_box_order_and_union(self):
        image = Image.new('RGB', (13, 17))
        boxes = [[1, 2, 5, 8], [3, 4, 9, 11]]
        masks = np.zeros((2, 17, 13), bool)
        for mask, (x1, y1, x2, y2) in zip(masks, boxes, strict=True):
            mask[y1:y2, x1:x2] = True
        for count in (0, 2):
            with self.subTest(count=count):
                stage = Segmenter.__new__(Segmenter)
                predictor = stage.predictor = Mock()
                predictor.predict.side_effect = [(mask[None], [score], None)
                                                 for mask, score in zip(masks, [.4, .7], strict=True)]
                result = stage.segment(image, boxes[:count])
                self.assertEqual(predictor.set_image.call_count, int(count > 0))
                self.assertEqual(predictor.predict.call_count, count)
                for invocation, box in zip(predictor.predict.call_args_list, boxes[:count], strict=True):
                    np.testing.assert_array_equal(invocation.kwargs['box'], box)
                np.testing.assert_array_equal(result['masks'], masks[:count], strict=True)
                np.testing.assert_array_equal(result['combined_mask'], masks[:count].any(axis=0), strict=True)
                np.testing.assert_array_equal(result['scores'], np.array([.4, .7][:count], np.float32), strict=True)

    def test_invalid_boxes(self):
        stage = Segmenter.__new__(Segmenter)
        for boxes in ([[1, 2, 0, 4]], [[0, 0, float('nan'), 4]], [1, 2, 3, 4]):
            with self.subTest(boxes=boxes), self.assertRaises(ValueError):
                stage.segment(Image.new('RGB', (10, 10)), boxes)

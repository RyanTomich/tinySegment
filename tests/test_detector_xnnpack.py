from contextlib import redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from models.storage import sha256
from models.yolo_world_v2_small.xnnpack_int8 import loader as xnnpack
from tinysegment.cli import main
from tinysegment.pipeline import load_stage


class XnnpackLoaderTests(unittest.TestCase):
    def test_demo_letterbox_maps_landscape_boxes_back_to_the_camera(self):
        detector = xnnpack.XnnpackDetector(torch.nn.Linear(1, 1), Path('unused.pt'), 'detector')
        image = Image.new('RGB', (800, 450))
        tensor = detector.preprocess(image, (640, 480))
        self.assertEqual(tuple(tensor.shape), (1, 3, 640, 480))
        # Resized frame occupies rows 185..454, with 0.6 detector pixels per camera pixel.
        boxes = torch.tensor([[60, 215, 300, 395, .9, 0], [30, 10, 90, 80, .8, 0]])
        with patch('ultralytics.utils.nms.non_max_suppression', return_value=[boxes]):
            result = detector.postprocess(None, tensor.shape[2:], image.size, 1)
        np.testing.assert_allclose(result['boxes'], [[100, 50, 500, 350]], rtol=1e-6)
        self.assertEqual(result['class_ids'], [0])

    def test_retired_onnx_selector(self):
        with self.assertRaisesRegex(ValueError, 'Available: baseline, xnnpack_int8'):
            load_stage('detector', 'int8')

    def test_device_and_storage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = root / 'yolo_world_v2_small/xnnpack_int8/artifacts'
            with patch.dict(os.environ, TINYSEGMENT_WEIGHTS_DIR=tmp):
                self.assertEqual(xnnpack.program_dir(), expected)
            self.assertEqual(xnnpack.program_dir(root), expected)
            with self.assertRaisesRegex(FileNotFoundError, r'xnnpack_int8\.build\b'):
                load_stage('detector', 'xnnpack_int8', weights_dir=root)
            with self.assertRaisesRegex(ValueError, 'CPU'):
                load_stage('detector', 'xnnpack_int8', device='mps', weights_dir=root)

    def test_bundle_integrity_and_output_aliases(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'models'
            bundle = xnnpack.program_dir(root)
            bundle.mkdir(parents=True)
            manifest = {'detector_sha256': 'wrong', 'programs': {}}
            for shape, name in xnnpack.PROGRAMS.items():
                path = bundle / name
                path.write_bytes(name.encode())
                manifest['programs'][name] = dict(shape=list(shape), sha256=sha256(path))
            manifest_path = bundle / 'manifest.json'
            manifest_path.write_text(json.dumps(manifest))
            self.assertEqual(xnnpack.read_manifest(bundle), manifest)
            with patch.object(xnnpack, 'load_baseline', return_value=Mock(checkpoint=path)):
                with self.assertRaisesRegex(ValueError, 'checkpoint does not match'):
                    load_stage('detector', 'xnnpack_int8', weights_dir=root)
            for input_path in (manifest_path, path):
                alias = Path(tmp) / (input_path.stem + '-alias.json')
                os.link(input_path, alias)
                with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
                    main(['detect', 'unused.jpg', '--variant', 'xnnpack_int8', '--embeddings', 'unused.npz',
                          '--weights-dir', str(root), '--output', str(alias)])
                self.assertIn('different file from every input', errors.getvalue())
            path.write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                xnnpack.read_manifest(bundle)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                xnnpack.read_manifest(bundle)


@unittest.skipUnless(os.environ.get('TINYSEGMENT_XNNPACK_INTEGRATION') == '1',
                     'requires the XNNPACK YOLO programs and baseline checkpoints')
class XnnpackInferenceTests(unittest.TestCase):
    @torch.inference_mode()
    def test_head_replay_and_prompted_detections(self):
        from models.yolo_world_v2_small.xnnpack_int8.build import Backbone
        from torchvision.ops import box_iou

        native = load_stage('detector')
        eager = xnnpack.BackboneAndHead(Backbone(native.model), native.model).eval()
        compiled = load_stage('detector', 'xnnpack_int8')
        self.assertLess(sum(p.numel() for p in compiled.model.parameters()),
                        sum(p.numel() for p in native.model.parameters()))
        encoder = load_stage('clip')
        with Image.open(Path(__file__).parent / 'fixtures/bus.jpg') as source:
            image = source.convert('RGB')
        prompts = [('person',), ('bus',), ('person', 'bus'), ('bus', 'person')]
        embeddings = {p: encoder.encode(p) for p in prompts}
        for size in (640, 320):
            tensor = native.preprocess(image, size)
            for labels, features in embeddings.items():
                with self.subTest(size=size, labels=labels):
                    torch.testing.assert_close(eager(tensor, features)[0], native.forward(tensor, features)[0],
                                               atol=0, rtol=0)
                    reference = native.detect(image, features, labels, image_size=size)
                    actual = compiled.detect(image, features, labels, image_size=size)
                    self.assertEqual(actual['labels'], list(labels))
                    self.assertEqual(actual['image_size'], list(image.size))
                    self.assertEqual(set(actual['class_ids']), set(range(len(labels))))
                    overlaps = box_iou(torch.tensor(actual['boxes']), torch.tensor(reference['boxes']))
                    ids = torch.tensor(actual['class_ids'])[:, None] == torch.tensor(reference['class_ids'])
                    matches = (overlaps > .85) & ids
                    self.assertTrue(matches.any(dim=1).all())
                    self.assertGreaterEqual(int(matches.any(dim=0).sum()), len(reference['boxes']) - 1)
                    if labels == ('person', 'bus'):
                        ordered = actual
                    if labels == ('bus', 'person'):
                        self.assertEqual(ordered['class_ids'], [1 - i for i in actual['class_ids']])
                        np.testing.assert_allclose(ordered['boxes'], actual['boxes'], atol=.01)
        with self.assertRaisesRegex(ValueError, '640x640.*640x480.*320x256'):
            compiled.detect(Image.new('RGB', (640, 640)), embeddings[('bus',)], ['bus'])

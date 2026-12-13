"""Opt-in real-weight, compiled inference and train/export/validation tests."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from models import coco
from models.clip_vit_b32.pruned_xnnpack_int8 import VARIANT as PRUNED_CLIP
from models.yolo_world_v2_small.xnnpack_int8 import loader as xnnpack
from tinysegment.pipeline import load_stage

ROOT = Path(__file__).resolve().parents[1]

# Each subprocess rejects network connections and file access to sibling projects.
# This proves independence without renaming or modifying another repository.
ISOLATED = r"""
import os, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
command = sys.argv[2:]
def audit(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo'):
        raise RuntimeError('Network disabled by independence test')
    if event == 'open' and isinstance(args[0], (str, bytes)):
        path = Path(os.fsdecode(args[0])).resolve()
        if (root / 'runs') in path.parents or path == root / 'runs':
            raise RuntimeError('Inference accessed experiment history: '+str(path))
        if root.parent in path.parents and root not in path.parents and path != root:
            raise RuntimeError('Sibling project access blocked: '+str(path))
sys.addaudithook(audit)
from tinysegment.cli import main
main(command)
if command[0] == 'detect':
    assert 'clip' not in sys.modules and 'efficientvit' not in sys.modules
if command[0] == 'segment':
    assert 'clip' not in sys.modules and 'ultralytics' not in sys.modules
for name in ('clip', 'ultralytics', 'efficientvit', 'segment_anything'):
    module = sys.modules.get(name)
    if module is not None:
        assert root / 'models' in Path(module.__file__).resolve().parents, module.__file__
"""


@unittest.skipUnless(
    os.environ.get('TINYSEGMENT_INTEGRATION') == '1', 'set TINYSEGMENT_INTEGRATION=1 for real checkpoints'
)
class BaselineTests(unittest.TestCase):
    def cli(self, *args, expected=0):
        environment = dict(
            os.environ,
            YOLO_CONFIG_DIR=str(ROOT / '.runtime/tests'),
            MPLCONFIGDIR=str(ROOT / '.runtime/matplotlib'),
        )
        result = subprocess.run(
            [sys.executable, '-c', ISOLATED, str(ROOT), *map(str, args)],
            cwd=tempfile.gettempdir(),
            env=environment,
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(result.returncode, expected, result.stdout + '\n' + result.stderr)
        return result

    def test_independent_stages(self):
        image = ROOT / 'tests/fixtures/bus.jpg'
        with TemporaryDirectory() as directory:
            out = Path(directory)
            self.cli('encode-text', 'person', 'bus', '--output', out / 'text.npz')
            with np.load(out / 'text.npz') as data:
                self.assertEqual(data['embeddings'].shape, (1, 2, 512))
                np.testing.assert_allclose(np.linalg.norm(data['embeddings'], axis=-1), 1, atol=1e-6)
            self.cli('detect', image, '--embeddings', out / 'text.npz', '--output', out / 'boxes.json')
            detections = json.loads((out / 'boxes.json').read_text())
            self.assertEqual(detections['labels'], ['person', 'bus'])
            self.assertGreater(len(detections['boxes']), 1)
            self.cli('segment', image, '--boxes', out / 'boxes.json', '--output', out / 'masks.npz')
            with np.load(out / 'masks.npz') as masks:
                self.assertEqual(masks['masks'].shape, (len(detections['boxes']), 1080, 810))
                self.assertTrue(masks['combined_mask'].any())
            bad = out / 'bad.pt'
            bad.write_bytes(b'not a checkpoint')
            for model in ['clip', 'detector', 'segmenter']:
                self.cli('inspect', model, '--checkpoint', bad, expected=2)

    def test_model_access_and_state_roundtrip(self):
        from tinysegment import load_text_encoder, load_detector, load_segmenter

        for loader in [load_text_encoder, load_detector, load_segmenter]:
            stage = loader()
            self.assertIsInstance(stage.model, torch.nn.Module)
            self.assertFalse(stage.model.training)
            with TemporaryDirectory() as directory:
                path = Path(directory) / 'state.pt'
                torch.save(stage.model.state_dict(), path)
                result = stage.model.load_state_dict(torch.load(path, weights_only=True), strict=True)
                self.assertEqual(result.missing_keys, [])
                self.assertEqual(result.unexpected_keys, [])
            del stage


@unittest.skipUnless(
    os.environ.get('TINYSEGMENT_XNNPACK_INTEGRATION') == '1',
    'requires ExecuTorch, source checkpoints and compiled bundles',
)
class XnnpackTests(unittest.TestCase):
    def test_compiled_embeddings_match_pruned_source(self):
        from executorch.exir._serialize._program import deserialize_pte_binary
        from models.storage import sha256

        source = load_stage('clip', 'pruned_int8')
        stage = load_stage('clip', PRUNED_CLIP)
        self.assertEqual(stage.metadata['checkpoint_sha256'], sha256(source.checkpoint))
        plan = deserialize_pte_binary(stage.checkpoint.read_bytes()).program.execution_plan[0]
        self.assertIn('XnnpackBackend', [delegate.id for delegate in plan.delegates])
        labels = ['person', 'bus', 'my keys']
        vectors = stage.encode(labels)
        self.assertEqual(tuple(vectors.shape), (1, 3, 512))
        torch.testing.assert_close(vectors.norm(dim=-1), torch.ones(1, 3))
        cosine = torch.cosine_similarity(vectors, source.encode(labels), dim=-1)
        self.assertGreater(float(cosine.min()), 0.99)

    @torch.inference_mode()
    def test_head_replay_and_prompted_detections(self):
        from models.yolo_world_v2_small.xnnpack_int8.build import Backbone
        from torchvision.ops import box_iou

        native = load_stage('detector')
        eager = xnnpack.BackboneAndHead(Backbone(native.model), native.model).eval()
        compiled = load_stage('detector', 'xnnpack_int8')
        self.assertLess(
            sum(p.numel() for p in compiled.model.parameters()),
            sum(p.numel() for p in native.model.parameters()),
        )
        encoder = load_stage('clip')
        with Image.open(Path(__file__).parent / 'fixtures/bus.jpg') as source:
            image = source.convert('RGB')
        prompts = [('person',), ('bus',), ('person', 'bus'), ('bus', 'person')]
        embeddings = {p: encoder.encode(p) for p in prompts}
        for size in (640, 320):
            tensor = native.preprocess(image, size)
            for labels, features in embeddings.items():
                with self.subTest(size=size, labels=labels):
                    torch.testing.assert_close(
                        eager(tensor, features)[0], native.forward(tensor, features)[0], atol=0, rtol=0
                    )
                    reference = native.detect(image, features, labels, image_size=size)
                    actual = compiled.detect(image, features, labels, image_size=size)
                    self.assertEqual(actual['labels'], list(labels))
                    self.assertEqual(actual['image_size'], list(image.size))
                    self.assertEqual(set(actual['class_ids']), set(range(len(labels))))
                    overlaps = box_iou(torch.tensor(actual['boxes']), torch.tensor(reference['boxes']))
                    ids = torch.tensor(actual['class_ids'])[:, None] == torch.tensor(reference['class_ids'])
                    matches = (overlaps > 0.85) & ids
                    self.assertTrue(matches.any(dim=1).all())
                    self.assertGreaterEqual(int(matches.any(dim=0).sum()), len(reference['boxes']) - 1)
                    if labels == ('person', 'bus'):
                        ordered = actual
                    if labels == ('bus', 'person'):
                        self.assertEqual(ordered['class_ids'], [1 - i for i in actual['class_ids']])
                        np.testing.assert_allclose(ordered['boxes'], actual['boxes'], atol=0.01)
        with self.assertRaisesRegex(ValueError, '640x640.*640x480.*320x256'):
            compiled.detect(Image.new('RGB', (640, 640)), embeddings[('bus',)], ['bus'])


@unittest.skipUnless(os.environ.get('TINYSEGMENT_QAT_TEST_CHECKPOINT'), 'requires a pruned SAM checkpoint')
class FineTuningTests(unittest.TestCase):
    def test_one_training_image_to_generic_validation(self):
        from argparse import Namespace
        from models.efficientvit_sam_l0.evaluation import sam_coco_evaluate as evaluation
        from models.efficientvit_sam_l0.finetuning import load_bundle, train

        # Exercise both train and val code paths with distinct synthetic image IDs.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'annotations').mkdir()
            for index, split in enumerate(('train', 'val'), 1):
                image = Image.new('RGB', (80, 60), 'black')
                image.paste('white', (10, 10, 50, 40))
                name = f'{index:012}.jpg'
                (root / f'{split}2017').mkdir()
                image.save(root / f'{split}2017' / name)
                info = dict(id=index, file_name=name, height=60, width=80)
                ann = dict(
                    id=index,
                    image_id=index,
                    category_id=1,
                    iscrowd=0,
                    area=1200,
                    segmentation=[[10, 10, 50, 10, 50, 40, 10, 40]],
                    bbox=[10, 10, 40, 30],
                )
                data = dict(images=[info], annotations=[ann], categories=[dict(id=1, name='object')])
                (root / 'annotations' / f'instances_{split}2017.json').write_text(json.dumps(data))
            args = Namespace(
                checkpoint=Path(os.environ['TINYSEGMENT_QAT_TEST_CHECKPOINT']),
                output=root / 'run',
                coco_root=root,
                device='cpu',
                epochs=1,
                lr=1e-5,
                seed=0,
                box_chunk=1,
                limit_images=None,
                save_every=1,
                resume=None,
            )
            digest = coco.sha256(root / 'annotations/instances_train2017.json')
            with patch.object(train, 'TRAIN_ANNOTATIONS_SHA256', digest):
                train.train(args)
            stage = load_bundle(args.output / 'bundle')
            digest = coco.sha256(root / 'annotations/instances_val2017.json')
            with patch.object(evaluation, 'ANNOTATIONS_SHA256', digest):
                report = evaluation.validate_segmenter(stage, coco_root=root)
            self.assertEqual(report['variants']['segmenter']['groups']['all']['instances'], 1)
            self.assertTrue((args.output / 'progress.pt').is_file())

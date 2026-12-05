"""COCO split, offline scoring and cache publication contracts."""
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from models.efficientvit_sam_l0.evaluation import coco, coco_data


class SplitTests(unittest.TestCase):
    def test_pinned_manifests(self):
        def read(name):
            return json.loads(coco_data.MANIFESTS[name].read_text())

        legacy, fixed = read('legacy100'), read('fixed1000')
        self.assertEqual((len(legacy), sum(map(len, legacy.values()))), (100, 742))
        self.assertEqual(len(fixed), 1000)
        self.assertTrue(all(fixed[key] == ids for key, ids in legacy.items()))
        ids = [i for values in fixed.values() for i in values]
        self.assertEqual(len(ids), 7585)
        self.assertEqual(len(ids), len(set(ids)))
        calibration = coco_data.DIRECTORY.parent / 'int8_stage3_stage4' / 'calibration.json'
        excluded = {int(Path(name).stem) for name in json.loads(calibration.read_text())}
        self.assertTrue(excluded.isdisjoint(map(int, fixed)))

    def test_all_variants_discovers_a_new_registry_entry(self):
        from tinysegment.pipeline import CHECKPOINT_REQUIRED, VARIANTS

        with patch.dict(VARIANTS['segmenter'], {'prototype': Mock()}), patch.object(coco, 'run') as run:
            with patch('sys.argv', ['coco', 'run', '--all-variants']):
                coco.main()
            # Variants without default weights are skipped unless given a checkpoint.
            expected = {n for n in VARIANTS['segmenter'] if ('segmenter', n) not in CHECKPOINT_REQUIRED}
            self.assertEqual(set(run.call_args.args[1]), expected)
            self.assertIn('prototype', expected)
            with patch('sys.argv', ['coco', 'run', '--variant', 'prototype', '--variant', 'baseline']):
                coco.main()
            self.assertEqual(list(run.call_args.args[1]), ['prototype', 'baseline'])

    def test_pruned_variant_takes_a_checkpoint(self):
        with patch.object(coco, 'run') as run:
            with patch('sys.argv', ['coco', 'run', '--variant', 'baseline', '--variant', 'pruned',
                                    '--checkpoint', 'pruned=runs/pruning/models/x/model.pt']):
                coco.main()
            args, names = run.call_args.args
            self.assertEqual(list(names), ['baseline', 'pruned'])
            self.assertEqual(args.checkpoints, {'pruned': Path('runs/pruning/models/x/model.pt')})
            with patch('sys.argv', ['coco', 'run', '--all-variants', '--checkpoint', 'pruned=m.pt']):
                coco.main()
            self.assertIn('pruned', run.call_args.args[1])
            for argv in (['--variant', 'pruned'], ['--variant', 'baseline', '--checkpoint', 'pruned=m.pt'],
                         ['--variant', 'pruned', '--checkpoint', 'nope=m.pt']):
                with patch('sys.argv', ['coco', 'run', *argv]), patch('sys.stderr'), \
                        self.assertRaises(SystemExit):
                    coco.main()

    def test_interrupted_download_can_be_retried(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'image.jpg'

            def interrupted(stream):
                stream.write(b'incomplete')
                raise OSError('connection dropped')

            with self.assertRaisesRegex(OSError, 'connection dropped'):
                coco_data.prepare_file(path, interrupted, Mock())
            self.assertEqual(list(path.parent.iterdir()), [])
            def verify(file):
                self.assertEqual(file.read_bytes(), b'complete')

            coco_data.prepare_file(path, lambda stream: stream.write(b'complete'), verify)
            self.assertEqual(path.read_bytes(), b'complete')


@unittest.skipUnless(find_spec('pycocotools'), 'install the eval extra')
class ScoringTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.info = {'id': 42, 'file_name': '42.jpg', 'width': 140, 'height': 110}
        # Unsorted annotation IDs, one crowd annotation, and exact size boundaries.
        anns = []
        for ann_id, x, side, crowd in [(7, 32, 96, 0), (3, 0, 2, 0), (5, 0, 32, 0), (8, 3, 1, 1)]:
            anns.append({'id': ann_id, 'image_id': 42, 'category_id': 1, 'iscrowd': crowd,
                         'area': side**2, 'bbox': [x, 1, side, side],
                         'segmentation': [[x, 1, x + side, 1, x + side, 1 + side, x, 1 + side]]})
        self.annotation_bytes = json.dumps({'images': [self.info], 'annotations': anns,
                                            'categories': [{'id': 1, 'name': 'box'}]}).encode()
        annotation_path = self.root / coco_data.ANNOTATIONS
        annotation_path.parent.mkdir()
        annotation_path.write_bytes(self.annotation_bytes)
        self.jpeg = self.root / 'val2017' / self.info['file_name']
        self.jpeg.parent.mkdir()
        Image.new('RGB', (140, 110)).save(self.jpeg)
        self.enterContext(patch.object(coco_data, 'ANNOTATIONS_SHA256', sha256(self.annotation_bytes).hexdigest()))
        self.dataset = coco_data.load_dataset(self.root, 'full-held-out')

    def test_segment_only_prototype_and_paired_deltas(self):
        class Boxes:
            def segment(self, image, boxes):
                self.boxes = boxes
                masks = np.zeros((len(boxes), image.height, image.width), dtype=bool)
                for mask, (x1, y1, x2, y2) in zip(masks, boxes, strict=True):
                    mask[y1:y2, x1:x2] = True
                return {'masks': masks, 'scores': np.ones(len(boxes))}

        stage = Boxes()
        baseline = coco.score_segmenter(stage, self.dataset)
        self.assertEqual(stage.boxes, [[0, 1, 2, 3], [0, 1, 32, 33], [32, 1, 128, 97]])
        self.assertEqual(baseline['instance_iou'], {3: 1, 5: 1, 7: 1})
        report = coco.validate_segmenter(stage, coco_root=self.root, name='prototype')
        self.assertEqual(report['split'], 'full-held-out')
        self.assertEqual(report['images'], 1)
        self.assertEqual(report['variants']['prototype'], baseline)
        masks = np.zeros((3, 110, 140), dtype=bool)
        masks[0, 1, :2] = True
        candidate = Mock(spec=['segment'])
        candidate.segment.return_value = {'masks': masks, 'scores': np.zeros(3)}
        experiment = coco.score_segmenter(candidate, self.dataset)
        candidate.segment.assert_called_once()
        coco.compare_to_baseline({'prototype': experiment, 'baseline': baseline})
        self.assertEqual(experiment['instance_iou'], {3: 0.5, 5: 0, 7: 0})
        self.assertAlmostEqual(experiment['groups']['all']['delta_points'], 100 / 6 - 100)
        for group, score in [('small', 50), ('medium', 0), ('large', 0)]:
            self.assertEqual(experiment['groups'][group]['instances'], 1)
            self.assertEqual(experiment['groups'][group]['miou_pct'], score)

    def test_bad_prediction_and_missing_image_identify_variant_and_image(self):
        stage = Mock(spec=['segment'])
        stage.segment.return_value = {'masks': np.ones((1, 1), bool), 'scores': np.zeros(3)}
        with self.assertRaisesRegex(RuntimeError, 'trial, COCO image 42.*boolean mask'):
            coco.score_segmenter(stage, self.dataset, name='trial')
        self.jpeg.unlink()
        with self.assertRaisesRegex(RuntimeError, 'trial, COCO image 42.*42.jpg'):
            coco.score_segmenter(stage, self.dataset, name='trial')

    def test_setup_from_empty_then_offline_cache(self):
        jpeg = self.jpeg.read_bytes()

        def fetch(url, stream):
            if url.endswith('.zip'):
                with ZipFile(stream, 'w') as archive:
                    archive.writestr(str(coco_data.ANNOTATIONS), self.annotation_bytes)
            else:
                self.assertTrue(url.endswith('/val2017/42.jpg'))
                stream.write(jpeg)

        root = self.root / 'new'
        with patch.object(coco_data, 'download', side_effect=fetch) as download:
            coco_data.setup_dataset(root, 'full-held-out')
            self.assertEqual(download.call_count, 2)
            download.reset_mock()
            coco_data.setup_dataset(root, 'full-held-out')
            download.assert_not_called()

    def test_reject_annotation_change_before_scoring(self):
        (self.root / coco_data.ANNOTATIONS).write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            coco_data.load_dataset(self.root, 'full-held-out')

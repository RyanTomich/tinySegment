"""Prediction formats, comparable evaluation runs and vision and speech metrics."""
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np
from PIL import Image

from benchmarks import pipeline_accuracy as accuracy
from models.efficientvit_sam_l0.evaluation import sam_coco_evaluate as coco
from models.moonshine_tiny_streaming_en.evaluation.moonshine_speech_evaluate import (
    load_manifest, normalize, verified_entries, word_errors,
)


class PipelineAccuracyTests(unittest.TestCase):
    def test_sam_report_matches_models_and_selected_instances(self):
        common = dict(split='fixed1000', manifest_sha256='fixed', annotations_sha256='annotations')
        config = dict(common, baseline={'segmenter': 'base'}, sam={
            'checkpoint_sha256': 'pruned', 'programs': {'stage3-int8.pte': 'a', 'stage4-int8.pte': 'b'}})
        row = dict(checkpoint_sha256='pruned', instance_iou={'10': .1, '20': .7, '21': .9},
                   metadata={'stage3_program': {'sha256': 'a'}, 'stage4_program': {'sha256': 'b'}})
        report = dict(common, variants={accuracy.SAM: row})
        self.assertEqual(accuracy.report_ious(report, accuracy.SAM, config, [20, 21]), {'20': .7, '21': .9})
        with self.assertRaisesRegex(ValueError, 'instance IoU'):
            accuracy.report_ious(report, accuracy.SAM, config, [30])
        with self.assertRaisesRegex(ValueError, 'annotations'):
            accuracy.report_ious(dict(report, annotations_sha256='changed'), accuracy.SAM, config, [20])
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            accuracy.report_ious(report, accuracy.SAM, dict(config, sam=dict(config['sam'], checkpoint_sha256='x')), [20])
        row['metadata']['stage4_program']['sha256'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'stage 4'):
            accuracy.report_ious(report, accuracy.SAM, config, [20])

    def test_detection_category_mapping_and_box_coordinates(self):
        result = dict(boxes=[[2, 3, 5, 7]], scores=[.42], class_ids=[1])
        self.assertEqual(accuracy.detection_rows(9, result, [1, 17]),
                         [dict(image_id=9, category_id=17, score=.42, bbox=[2, 3, 3, 4])])

    def test_resume_after_empty_and_interrupted_image(self):
        index = SimpleNamespace(imgs={i: {'file_name': f'{i}.jpg'} for i in (1, 2, 3)})
        data = coco.Dataset(Path('.'), index, 'fixed1000', {1: [10], 2: [20], 3: [30]}, 'hash')
        with TemporaryDirectory() as tmp, patch.object(accuracy, 'read_image'):
            root = Path(tmp) / 'run'
            config = dict(image_ids=[1, 2, 3])
            path = accuracy.open_run(root, config) / 'detections' / 'A'
            with self.assertRaises(InterruptedError):
                accuracy.predict(data, path, Mock(), Mock(side_effect=[[], InterruptedError()]))
            self.assertEqual(accuracy.open_run(root, config), root)
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                accuracy.open_run(root, dict(image_ids=[1, 2]))
            loader = Mock()
            predict = Mock(side_effect=lambda stage, image, i: [{'image_id': i}])
            expected = [{'image_id': 2}, {'image_id': 3}]
            self.assertEqual(accuracy.predict(data, path, loader, predict), expected)
            self.assertEqual(accuracy.predict(data, path, loader, predict), expected)
            loader.assert_called_once()
            self.assertEqual(predict.call_count, 2)

    def test_paired_deltas(self):
        rows = list(accuracy.summary(dict(A=40, B=38, C=41, D=39),
                                     {'A': {'miou_pct': 78}, 'D': {'miou_pct': 75}}, dict(A=32, D=30)))
        self.assertEqual([r[2:] for r in rows],
                         [(40, 38, -2), (40, 41, 1), (40, 39, -1), (78, 75, -3), (32, 30, -2)])

    @unittest.skipUnless(find_spec('pycocotools'), 'requires eval extra')
    def test_instance_masks_preserve_detector_ranking_and_orientation(self):
        from pycocotools import mask as mask_api
        stage = Mock()
        image = Image.new('RGB', (5, 8))
        self.assertEqual(accuracy.mask_rows(stage, image, []), [])
        stage.segment.assert_not_called()
        masks = np.zeros((2, 8, 5), bool)
        masks[0, 3:7, 2:] = True
        masks[1, :2, :2] = True
        stage.segment.return_value = dict(masks=masks, scores=[.1, .95])
        det = [dict(image_id=9, category_id=17, score=.7, bbox=[2, 3, 3, 4]),
               dict(image_id=9, category_id=1, score=.4, bbox=[0, 0, 2, 2])]
        results = accuracy.mask_rows(stage, image, det)
        stage.segment.assert_called_once_with(image, [[2, 3, 5, 7], [0, 0, 2, 2]])
        for row, source, mask in zip(results, det, masks, strict=True):
            np.testing.assert_array_equal(mask_api.decode(row.pop('segmentation')), mask)
            self.assertEqual(row, {k: v for k, v in source.items() if k != 'bbox'})

    @unittest.skipUnless(find_spec('pycocotools'), 'requires eval extra')
    def test_empty_predictions_count_as_misses(self):
        from pycocotools.coco import COCO
        from models.yolo_world_v2_small.xnnpack_int8.yolo_evaluate import score_predictions
        coco = COCO()
        coco.dataset = dict(images=[dict(id=1, height=5, width=5)], categories=[dict(id=1)],
                            annotations=[dict(id=1, image_id=1, category_id=1, bbox=[0, 0, 2, 2],
                                              area=4, iscrowd=0, segmentation=[[0, 0, 0, 2, 2, 2, 2, 0]])])
        coco.createIndex()
        for mode in ('bbox', 'segm'):
            self.assertEqual(score_predictions(coco, [1], [], mode)['ap_pct'], 0)


class EvaluationSelectionTests(unittest.TestCase):
    def test_evaluation_discovers_variants_and_requires_matching_checkpoints(self):
        from tinysegment.pipeline import VARIANTS

        def select(*options):
            with patch('sys.argv', ['sam_coco_evaluate', 'run', *options]), patch.object(coco, 'run') as run:
                coco.main()
                return run.call_args.args

        with patch.dict(VARIANTS['segmenter'], {'prototype': Mock()}):
            _, names = select('--all-variants')
            self.assertIn('prototype', names)
            self.assertNotIn('pruned', names)
            _, names = select('--all-variants', '--checkpoint', 'pruned=m.pt')
            self.assertIn('pruned', names)
        args, names = select('--variant', 'baseline', '--variant', 'pruned', '--checkpoint', 'pruned=m.pt')
        self.assertEqual(names, ['baseline', 'pruned'])
        self.assertEqual(args.checkpoints, {'pruned': Path('m.pt')})
        for options in (['--variant', 'pruned'], ['--variant', 'baseline', '--checkpoint', 'pruned=m.pt'],
                        ['--variant', 'pruned', '--checkpoint', 'nope=m.pt']):
            with self.subTest(options=options), patch('sys.stderr'), self.assertRaises(SystemExit):
                select(*options)


@unittest.skipUnless(find_spec('pycocotools'), 'install the eval extra')
class SamScoringTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        info = {'id': 42, 'file_name': '42.jpg', 'width': 140, 'height': 110}
        # Unsorted annotation IDs, one crowd annotation, and exact size boundaries.
        anns = []
        for ann_id, x, side, crowd in [(7, 32, 96, 0), (3, 0, 2, 0), (5, 0, 32, 0), (8, 3, 1, 1)]:
            anns.append({'id': ann_id, 'image_id': 42, 'category_id': 1, 'iscrowd': crowd,
                         'area': side**2, 'bbox': [x, 1, side, side],
                         'segmentation': [[x, 1, x + side, 1, x + side, 1 + side, x, 1 + side]]})
        annotations = json.dumps({'images': [info], 'annotations': anns,
                                  'categories': [{'id': 1, 'name': 'box'}]}).encode()
        annotation_path = self.root / coco.ANNOTATIONS
        annotation_path.parent.mkdir()
        annotation_path.write_bytes(annotations)
        self.jpeg = self.root / 'val2017' / info['file_name']
        self.jpeg.parent.mkdir()
        Image.new('RGB', (140, 110)).save(self.jpeg)
        self.enterContext(patch.object(coco, 'ANNOTATIONS_SHA256', sha256(annotations).hexdigest()))
        self.dataset = coco.load_dataset(self.root, 'full-held-out')

    def test_segment_only_prototype_and_paired_deltas(self):
        class Boxes:
            def segment(self, image, boxes):
                self.boxes = boxes
                masks = np.zeros((len(boxes), image.height, image.width), dtype=bool)
                for mask, (x1, y1, x2, y2) in zip(masks, boxes, strict=True):
                    mask[y1:y2, x1:x2] = True
                return {'masks': masks, 'scores': np.ones(len(boxes))}

        stage = Boxes()
        report = coco.validate_segmenter(stage, coco_root=self.root, name='prototype')
        baseline = report['variants']['prototype']
        self.assertEqual(stage.boxes, [[0, 1, 2, 3], [0, 1, 32, 33], [32, 1, 128, 97]])
        self.assertEqual(baseline['instance_iou'], {3: 1, 5: 1, 7: 1})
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


class SpeechScoringTests(unittest.TestCase):
    def test_normalize_and_edit_distance(self):
        self.assertEqual(normalize('Reachy, USB-C!'), ['reachy', 'usb', 'c'])
        self.assertEqual(word_errors(['a', 'b'], ['a', 'c']), (1, 2))
        self.assertEqual(word_errors(['a'], []), (1, 1))

    def test_manifest_reads_wav_relative_to_the_file(self):
        with TemporaryDirectory() as directory:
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

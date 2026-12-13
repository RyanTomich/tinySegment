"""Dataset integrity, offline setup and disjoint calibration and evaluation splits."""
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from PIL import Image

from benchmarks.pipeline_accuracy import selected_dataset
from models import coco
from models.efficientvit_sam_l0.evaluation import sam_coco_evaluate as evaluation
from models.efficientvit_sam_l0.pruned import calibration


class DownloadTests(unittest.TestCase):
    def test_subset_setup_verifies_archives_and_reuses_installed_files(self):
        contents = {
            'annotations/annotations_trainval2017.zip': {'annotations/instances_train2017.json': b'train',
                                                         'annotations/instances_val2017.json': b'val',
                                                         'annotations/captions_train2017.json': b'skip'},
            'zips/val2017.zip': {'val2017/000000000001.jpg': b'image'},
            'zips/train2017.zip': {'train2017/000000000002.jpg': b'image2'},
        }
        archives = {}
        for name, files in contents.items():
            buffer = BytesIO()
            with ZipFile(buffer, 'w') as archive:
                for path, data in files.items():
                    archive.writestr(path, data)
            archives[name] = buffer.getvalue()
        hashes = {name: sha256(data).hexdigest() for name, data in archives.items()}

        def fetch(url, stream):
            stream.write(archives[url.removeprefix(coco.BASE_URL + '/')])

        with TemporaryDirectory() as tmp, patch.object(coco, 'ARCHIVES', hashes), \
                patch.object(coco, 'download', side_effect=fetch) as download:
            root = Path(tmp)
            coco.setup(root, 'val')
            self.assertEqual(download.call_count, 2)
            self.assertFalse((root / 'train2017').exists())
            self.assertFalse((root / 'annotations/captions_train2017.json').exists())
            coco.setup(root, 'both')
            self.assertEqual(download.call_count, 3)
            path = root / 'train2017/000000000002.jpg'
            self.assertEqual(path.read_bytes(), b'image2')
            path.write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError, 'differs'):
                coco.setup(root, 'train')

    def test_interrupted_download_can_be_retried(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'image.jpg'

            def interrupted(stream):
                stream.write(b'incomplete')
                raise OSError('connection dropped')

            with self.assertRaisesRegex(OSError, 'connection dropped'):
                coco.prepare_file(path, interrupted, Mock())
            self.assertEqual(list(path.parent.iterdir()), [])

            def verify(file):
                self.assertEqual(file.read_bytes(), b'complete')

            coco.prepare_file(path, lambda stream: stream.write(b'complete'), verify)
            self.assertEqual(path.read_bytes(), b'complete')

    def test_calibration_order_reuse_and_integrity(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        names = ['b.jpg', 'a.jpg']
        paths = [root / 'val2017' / name for name in names]
        paths[0].parent.mkdir(parents=True)
        paths[0].write_bytes(b'jpeg')
        checksums = dict.fromkeys(names, sha256(b'jpeg').hexdigest())
        with patch('models.coco.download', side_effect=lambda url, stream: stream.write(b'jpeg')) as download:
            self.assertEqual(coco.calibration_paths(root, checksums), paths)
            self.assertEqual(coco.calibration_paths(root, checksums), paths)
            download.assert_called_once()
            paths[1].write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                coco.calibration_paths(root, checksums)


class PruningCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        images = [{'id': i, 'file_name': f'{i}.jpg', 'width': 20, 'height': 10} for i in range(1, 7)]
        anns = [{'id': 10 * i, 'image_id': i, 'iscrowd': int(i == 6), 'area': 4, 'bbox': [0, 0, 2, 2]}
                for i in range(1, 7)]
        self.source = json.dumps({'images': images, 'annotations': anns, 'categories': []}).encode()
        jpeg = BytesIO()
        Image.new('RGB', (20, 10)).save(jpeg, 'JPEG')
        self.jpeg = jpeg.getvalue()
        self.enterContext(patch.object(calibration, 'TRAIN_ANNOTATIONS_SHA256', sha256(self.source).hexdigest()))
        self.enterContext(patch.dict(calibration.ROLE_COUNTS, {'calib': 3, 'heldout': 1}))

    def fetch(self, url, stream):
        if url.endswith('.zip'):
            with ZipFile(stream, 'w') as archive:
                archive.writestr(calibration.TRAIN_ANNOTATIONS.as_posix(), self.source)
        else:
            self.assertIn('/train2017/', url)
            stream.write(self.jpeg)

    def test_setup_from_empty_then_offline_cache(self):
        with self.assertRaisesRegex(FileNotFoundError, 'setup'):
            calibration.CalibrationSet(self.root)
        with patch.object(coco, 'download', side_effect=self.fetch) as download:
            calibration.setup_calibration(self.root)
            self.assertEqual(download.call_count, 5)  # The archive and four images.
            download.reset_mock()
            calibration.setup_calibration(self.root)
            download.assert_not_called()
        sets = [calibration.CalibrationSet(self.root, role) for role in calibration.ROLES]
        self.assertEqual([len(s) for s in sets], [3, 1])
        ids = [entry['id'] for s in sets for entry in s.entries]
        self.assertEqual(len(set(ids)), 4)
        self.assertNotIn(6, ids)  # Only a crowd annotation.
        pairs = [[i, sha256(self.jpeg).hexdigest()] for i in ids[:3]]
        self.assertEqual(sets[0].fingerprint(masks=False)['images_sha256'],
                         sha256(json.dumps(pairs, separators=(',', ':')).encode()).hexdigest())

    def test_rejects_other_source_annotations(self):
        path = self.root / calibration.TRAIN_ANNOTATIONS
        path.parent.mkdir()
        path.write_bytes(b'{}')
        with patch.object(coco, 'download') as download, \
                self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            calibration.setup_calibration(self.root)
        download.assert_not_called()
        self.assertFalse((self.root / calibration.MANIFEST_FILE).exists())


class EvaluationSplitTests(unittest.TestCase):
    def test_pinned_manifests(self):
        def read(name):
            return json.loads(evaluation.MANIFESTS[name].read_text())

        legacy, fixed = read('legacy100'), read('fixed1000')
        self.assertEqual((len(legacy), sum(map(len, legacy.values()))), (100, 742))
        self.assertEqual(len(fixed), 1000)
        self.assertTrue(all(fixed[key] == ids for key, ids in legacy.items()))
        ids = [i for values in fixed.values() for i in values]
        self.assertEqual(len(ids), 7585)
        self.assertEqual(len(ids), len(set(ids)))
        calibration = evaluation.DIRECTORY.parent / 'int8_stage3_stage4' / 'calibration.json'
        excluded = {int(Path(name).stem) for name in json.loads(calibration.read_text())}
        self.assertTrue(excluded.isdisjoint(map(int, fixed)))

    def test_excludes_calibration_before_limiting(self):
        index = SimpleNamespace(imgs={i: {'file_name': f'{i}.jpg'} for i in (1, 2, 3)})
        source = evaluation.Dataset(Path('.'), index, 'fixed1000', {1: [10], 2: [20, 21], 3: [30]}, 'hash')
        data = selected_dataset(source, [{'file': '1.jpg'}], 1)
        self.assertEqual(data.selection, {2: [20, 21]})
        self.assertEqual(len(source.selection), 3)

    @unittest.skipUnless(find_spec('pycocotools'), 'requires eval extra')
    def test_verified_dataset_can_be_reused_offline(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        jpeg = BytesIO()
        Image.new('RGB', (8, 8)).save(jpeg, 'JPEG')
        info = dict(id=42, file_name='42.jpg', width=8, height=8)
        ann = dict(id=1, image_id=42, category_id=1, area=4, bbox=[0, 0, 2, 2], iscrowd=0,
                   segmentation=[[0, 0, 0, 2, 2, 2, 2, 0]])
        annotations = json.dumps(dict(images=[info], annotations=[ann], categories=[])).encode()
        self.enterContext(patch.object(evaluation, 'ANNOTATIONS_SHA256', sha256(annotations).hexdigest()))

        def fetch(url, stream):
            if url.endswith('.zip'):
                with ZipFile(stream, 'w') as archive:
                    archive.writestr(str(evaluation.ANNOTATIONS), annotations)
            else:
                self.assertTrue(url.endswith('/val2017/42.jpg'))
                stream.write(jpeg.getvalue())

        with patch.object(evaluation, 'download', side_effect=fetch) as download:
            data = evaluation.setup_dataset(root, 'full-held-out')
            self.assertEqual(data.selection, {42: [1]})
            self.assertTrue((root / 'val2017/42.jpg').is_file())
            download.reset_mock()
            evaluation.setup_dataset(root, 'full-held-out')
            download.assert_not_called()
        (root / evaluation.ANNOTATIONS).write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            evaluation.load_dataset(root, 'full-held-out')

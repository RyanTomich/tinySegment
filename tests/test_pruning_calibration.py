"""Pruning calibration selection and setup contracts."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from models.efficientvit_sam_l0.evaluation import coco_data
from models.efficientvit_sam_l0.pruned import calibration


class SetupTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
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
        with patch.object(coco_data, 'download', side_effect=self.fetch) as download:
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
        with patch.object(coco_data, 'download') as download, \
                self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            calibration.setup_calibration(self.root)
        download.assert_not_called()
        self.assertFalse((self.root / calibration.MANIFEST_FILE).exists())

    def test_requires_setup(self):
        with self.assertRaisesRegex(FileNotFoundError, 'setup'):
            calibration.CalibrationSet(self.root)


if __name__ == '__main__':
    unittest.main()

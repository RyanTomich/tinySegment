"""Offline COCO setup tests and an opt-in train/export/validate round trip."""
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from models import coco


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
            buffer = io.BytesIO()
            with ZipFile(buffer, 'w') as archive:
                for path, data in files.items():
                    archive.writestr(path, data)
            archives[name] = buffer.getvalue()
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in archives.items()}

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


@unittest.skipUnless(os.environ.get('TINYSEGMENT_QAT_TEST_CHECKPOINT'), 'requires a pruned SAM checkpoint')
class BundleTests(unittest.TestCase):
    def test_one_training_image_to_generic_validation(self):
        from argparse import Namespace
        from PIL import Image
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
                ann = dict(id=index, image_id=index, category_id=1, iscrowd=0, area=1200,
                           segmentation=[[10, 10, 50, 10, 50, 40, 10, 40]], bbox=[10, 10, 40, 30])
                data = dict(images=[info], annotations=[ann], categories=[dict(id=1, name='object')])
                (root / 'annotations' / f'instances_{split}2017.json').write_text(json.dumps(data))
            args = Namespace(checkpoint=Path(os.environ['TINYSEGMENT_QAT_TEST_CHECKPOINT']), output=root/'run',
                             coco_root=root, device='cpu', epochs=1, lr=1e-5, seed=0, box_chunk=1,
                             limit_images=None, save_every=1, resume=None)
            digest = coco.sha256(root / 'annotations/instances_train2017.json')
            with patch.object(train, 'TRAIN_ANNOTATIONS_SHA256', digest):
                train.train(args)
            stage = load_bundle(args.output / 'bundle')
            digest = coco.sha256(root / 'annotations/instances_val2017.json')
            with patch.object(evaluation, 'ANNOTATIONS_SHA256', digest):
                report = evaluation.validate_segmenter(stage, coco_root=root)
            self.assertEqual(report['variants']['segmenter']['groups']['all']['instances'], 1)
            self.assertTrue((args.output / 'progress.pt').is_file())

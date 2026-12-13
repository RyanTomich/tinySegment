"""Fetch official COCO 2017 instance data for SAM and YOLO into a shared directory."""
import argparse
import math
import os
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile
import zlib

from models.storage import sha256

BASE_URL = 'https://s3.amazonaws.com/images.cocodataset.org'
# Published SHA-256 values from TensorFlow Datasets' url_checksums/coco.txt.
ARCHIVES = {
    'annotations/annotations_trainval2017.zip': '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268',
    'zips/train2017.zip': '69a8bb58ea5f8f99d24875f21416de2e9ded3178e903f1f7603e283b9e06d929',
    'zips/val2017.zip': '4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05',
}
TRAIN_ANNOTATIONS_SHA256 = '610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d'


def data_root():
    if os.environ.get('COCO_ROOT'):
        return Path(os.environ['COCO_ROOT']).expanduser()
    models = Path(__file__).resolve().parent
    if (models.parent / 'pyproject.toml').is_file():
        return models / 'data' / 'coco2017'
    return Path.home() / '.cache' / 'tinysegment' / 'coco'


def eligible(ann):
    return (not ann['iscrowd'] and ann['area'] > 0 and ann['segmentation']
            and all(map(math.isfinite, ann['bbox'])) and min(ann['bbox'][2:]) > 0)


def download(url, stream):
    with urlopen(url, timeout=60) as response:
        shutil.copyfileobj(response, stream)


def prepare_file(path, write, verify):
    """Publish a verified file atomically, including when setup runs concurrently."""
    if path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Close the temporary file before verifying it: Windows cannot reopen an open NamedTemporaryFile.
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with temporary.open('wb') as stream:
            write(stream)
        verify(temporary)
        try:
            os.link(temporary, path)
        except FileExistsError:
            verify(path)
    finally:
        temporary.unlink(missing_ok=True)


def calibration_paths(root, checksums):
    """Fetch just the pinned val2017 JPEGs, preserving the calibration order."""
    paths = []
    for name, expected in checksums.items():
        path = root / 'val2017' / name

        def verify(candidate):
            if sha256(candidate) != expected:
                raise ValueError(f'Calibration checksum mismatch: {name}')

        prepare_file(path, lambda stream: download(f'{BASE_URL}/val2017/{name}', stream), verify)
        paths.append(path)
    return paths


def read_image(path, info):
    from PIL import Image
    with Image.open(path) as source:
        if source.size != (info['width'], info['height']):
            raise ValueError(f'Unexpected dimensions for COCO image {info["id"]}: {path}')
        return source.convert('RGB')  # COCO boxes use the stored raster orientation.


def extract_archive(root, archive, split):
    """Only install named annotation JSONs or the official split's JPEGs."""
    annotations = {f'annotations/instances_{name}2017.json' for name in ('train', 'val')}
    with ZipFile(archive) as bundle:
        for info in bundle.infolist():
            if split == 'annotations':
                selected = info.filename in annotations
            else:
                selected = re.fullmatch(rf'{split}2017/[0-9]{{12}}\.jpg', info.filename)
            if not selected:
                continue

            def write(stream):
                with bundle.open(info) as source:
                    shutil.copyfileobj(source, stream)

            def verify(path):
                crc = 0
                with path.open('rb') as stream:
                    while chunk := stream.read(1024 * 1024):
                        crc = zlib.crc32(chunk, crc)
                if path.stat().st_size != info.file_size or crc != info.CRC:
                    raise ValueError(f'Existing data differs from the official archive: {path}')

            prepare_file(root / info.filename, write, verify)


def setup(root, split):
    for relative, digest in ARCHIVES.items():
        kind = Path(relative).stem.removesuffix('2017')
        if relative.startswith('annotations/'):
            kind = 'annotations'
        if kind != 'annotations' and split not in (kind, 'both'):
            continue
        archive = root / 'archives' / Path(relative).name

        def verify(path):
            if sha256(path) != digest:
                raise ValueError(f'Archive SHA-256 mismatch: {path}')

        print(f'Preparing {archive.name} in {root}', flush=True)
        prepare_file(archive, lambda stream: download(f'{BASE_URL}/{relative}', stream), verify)
        extract_archive(root, archive, kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('train', 'val', 'both'), default='val')
    parser.add_argument('--coco-root', type=Path, default=data_root())
    args = parser.parse_args()
    setup(args.coco_root.expanduser(), args.split)


if __name__ == '__main__':
    main()

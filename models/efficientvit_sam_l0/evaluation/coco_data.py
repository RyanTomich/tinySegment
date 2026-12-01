"""COCO val2017 splits and explicit, resumable dataset setup."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile, TemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image
from tqdm import tqdm

from models.storage import sha256

DIRECTORY = Path(__file__).resolve().parent
CACHE = Path.home() / '.cache' / 'tinysegment' / 'coco'
ANNOTATIONS = Path('annotations/instances_val2017.json')
ANNOTATIONS_SHA256 = 'e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f'
BASE_URL = 'https://s3.amazonaws.com/images.cocodataset.org'
MANIFESTS = {'legacy100': DIRECTORY / 'coco_val2017_100.json',
             'fixed1000': DIRECTORY / 'coco_val2017_1000.json'}
SPLITS = (*MANIFESTS, 'full-held-out')


def eligible(ann):
    return (not ann['iscrowd'] and ann['area'] > 0 and ann['segmentation']
            and all(map(math.isfinite, ann['bbox'])) and min(ann['bbox'][2:]) > 0)


def held_out_annotations(coco):
    calibration = DIRECTORY.parent / 'int8_stage3_stage4' / 'calibration.json'
    excluded = {int(Path(name).stem) for name in json.loads(calibration.read_text())}
    selected = {}
    for image_id in sorted(coco.imgs.keys() - excluded):
        ids = sorted(a['id'] for a in coco.imgToAnns[image_id] if eligible(a))
        if ids:
            selected[image_id] = ids
    return selected


def verify_annotations(path):
    if sha256(path) != ANNOTATIONS_SHA256:
        raise ValueError(f'Expected official COCO val2017 instance annotations at {path} (SHA-256 mismatch)')


@dataclass
class Dataset:
    root: Path
    coco: object
    split: str
    selection: dict[int, list[int]]
    manifest_sha256: str


def load_dataset(root=CACHE, split='fixed1000'):
    """Open a prepared dataset offline and validate its image and annotation selection."""
    try:
        from pycocotools.coco import COCO
    except ImportError as exc:
        raise RuntimeError("Install the eval extra with python -m pip install -e '.[eval]'") from exc
    root = Path(root).expanduser()
    annotations = root / ANNOTATIONS
    if not annotations.is_file():
        raise FileNotFoundError(f'Missing {annotations}. Run the COCO setup command first.')
    verify_annotations(annotations)
    coco = COCO(str(annotations))
    selection = held_out_annotations(coco)
    if split == 'full-held-out':
        digest = hashlib.sha256(json.dumps(selection, separators=(',', ':')).encode()).hexdigest()
    else:
        if split not in MANIFESTS:
            raise ValueError(f'Unknown COCO split {split!r}')
        manifest = MANIFESTS[split]
        pinned = {int(k): v for k, v in json.loads(manifest.read_text()).items()}
        for image_id, ids in pinned.items():
            if ids != selection.get(image_id):
                raise ValueError(f'{split}: ineligible image or annotation mismatch for image {image_id}')
        selection = pinned
        digest = sha256(manifest)
    return Dataset(root, coco, split, selection, digest)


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


def download_annotations(destination):
    with TemporaryFile() as archive:
        download(f'{BASE_URL}/annotations/annotations_trainval2017.zip', archive)
        with ZipFile(archive) as bundle, bundle.open(ANNOTATIONS.as_posix()) as source:
            shutil.copyfileobj(source, destination)


def read_image(path, info):
    with Image.open(path) as source:
        if source.size != (info['width'], info['height']):
            raise ValueError(f'Unexpected dimensions for COCO image {info["id"]}: {path}')
        return source.convert('RGB')  # COCO boxes use the stored raster orientation.


def setup_dataset(root=CACHE, split='fixed1000'):
    root = Path(root).expanduser()
    prepare_file(root / ANNOTATIONS, download_annotations, verify_annotations)
    dataset = load_dataset(root, split)

    def prepare_image(image_id):
        info = dataset.coco.imgs[image_id]
        name = info['file_name']
        try:
            prepare_file(root / 'val2017' / name,
                         lambda stream: download(f'{BASE_URL}/val2017/{name}', stream),
                         lambda path: read_image(path, info))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f'COCO setup failed for image {image_id} ({name}): {exc}') from exc

    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in tqdm(pool.map(prepare_image, dataset.selection), total=len(dataset.selection),
                      desc=f'Setup {split}', unit='image'):
            pass
    return dataset

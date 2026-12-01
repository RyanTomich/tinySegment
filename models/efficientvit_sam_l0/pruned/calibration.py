"""Calibration and held-out records from a seeded COCO train2017 subset.

``CalibrationSet`` walks the images of the manifest that setup writes, with one ``role`` ("calib",
512 images, or "heldout", 256 images) in manifest order. A missing image raises before any record
is built.

Preprocessing is the predictor's own. The image is opened with PIL and converted to RGB without EXIF
transposition (COCO coordinates refer to the stored raster, as in ``evaluation/coco_data.py``), then
fed to ``EfficientViTSam.transform`` (``SamResize(512)``, ``ToTensor``, ``Normalize``,
``SamPad(512)``) exactly as ``EfficientViTSamPredictor.set_image`` does. The transform comes from an
``EfficientViTSam`` instance built around stub modules, so the code path is the upstream one; the
predictor of that stub model also maps the boxes (``apply_boxes_torch``) and sets ``input_size``.

Geometry of the decoder target. ``predictor.input_size`` is the resized image size in the 1024
prompt frame (``ResizeLongestSide.get_preprocess_shape(h, w, 1024)``); the 512 network input is the
same image at half that scale. The decoder's low-resolution logits are 256x256 and cover the padded
1024x1024 prompt frame, one logit per 4x4 block of that frame (2x2 pixels of the 512 input), and
``model.postprocess_masks`` maps them back: bilinear to 1024x1024, crop to ``input_size``, bilinear to
the original size. The low-resolution target inverts that chain: the ground-truth mask (float, at
the original size) is resized bilinearly to ``input_size`` (antialiased when shrinking), zero-padded
to 1024x1024 at the bottom and right (the corner padding of ``SamPad``), and area-averaged over 4x4
blocks to 256x256. The result is the fraction of each logit cell covered by the object. ``valid``
marks the cells that overlap the resized image (outside it the padding is always background).

Each record holds:

* ``x``: float32 (1, 3, 512, 512) network input, equal to the predictor's preprocessed tensor.
* ``original_size``: (H, W) of the stored raster; ``input_size``: (h, w) in the 1024 prompt frame;
  ``resized_size``: (h, w) of the image inside the 512 input.
* ``boxes``: float32 (B, 4) xyxy in the 1024 prompt frame (``predictor.apply_boxes_torch``) and
  ``boxes_xyxy`` the same boxes in original pixels; ``ann_ids`` and ``areas`` of the B instances.
* ``masks``: bool (B, H, W) ground truth (``COCO.annToMask``) at the original size.
* ``target``: float32 (B, 1, 256, 256) low-resolution target; ``valid``: float32 (1, 1, 256, 256).

Boxes: up to ``max_boxes`` (default 4) annotations per image from the manifest's ``ann_ids``
(non-crowd, area >= 1, positive box), the largest ``area`` first, ties by annotation id.

Data setup. The images are COCO train2017, so they never overlap the val2017 benchmark in
``evaluation/``. They live beside it, in the same root (``$COCO_ROOT``, else the benchmark's
``~/.cache/tinysegment/coco``)::

    python -m models.efficientvit_sam_l0.pruned.calibration setup [--coco-root DIR]

reads the official ``instances_train2017.json`` (from ``annotations/`` when present, else from the
official annotations archive, with the evaluation's download helpers) and checks its SHA-256. It
samples 768 image ids with ``random.Random(0)`` from the sorted ids of images with an eligible
annotation (non-crowd, area >= 1, positive box); the first 512 are "calib", the last 256 "heldout".
It writes ``annotations/instances_train2017_calib768.json`` (those images' entries of the official
file) and ``annotations/calibration_train2017.json`` (the manifest: the images in sampled order),
then fetches the images into ``train2017_subset/``, checking that each decodes at its annotated size.
"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import random

import numpy as np

MANIFEST_FILE = Path('annotations') / 'calibration_train2017.json'
ANNOTATION_FILE = Path('annotations') / 'instances_train2017_calib768.json'
TRAIN_ANNOTATIONS = Path('annotations') / 'instances_train2017.json'
TRAIN_ANNOTATIONS_SHA256 = '610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d'
IMAGE_DIR = 'train2017_subset'
SEED = 0
ROLE_COUNTS = {'calib': 512, 'heldout': 256}
ROLES = tuple(ROLE_COUNTS)
LOW_RES = 256
PROMPT_FRAME = 1024

_HASHED = {}     # Resolved path -> (size, mtime_ns, sha256) of files hashed in this process.
_COCO = {}       # Resolved annotation path -> pycocotools COCO object.
_TOOLS = {}


def default_coco_root():
    """``$COCO_ROOT``, else the COCO cache of the shared evaluation (``evaluation.coco_data.CACHE``)."""
    configured = os.environ.get('COCO_ROOT')
    if configured:
        return Path(configured).expanduser()
    from models.efficientvit_sam_l0.evaluation.coco_data import CACHE
    return CACHE


def read_manifest(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Run the calibration setup command first.')
    return json.loads(path.read_text(encoding='utf-8'))


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def cached_sha256(path):
    """``file_sha256`` remembered per process while the file's size and mtime are unchanged."""
    path = Path(path)
    stat = path.stat()
    key = str(path.resolve())
    known = _HASHED.get(key)
    if known is None or known[:2] != (stat.st_size, stat.st_mtime_ns):
        known = _HASHED[key] = (stat.st_size, stat.st_mtime_ns, file_sha256(path))
    return known[2]


def preprocessing_tools():
    """Return ``(transform, predictor)`` from an ``EfficientViTSam`` built around stub modules.

    ``transform`` is the model's own ``EfficientViTSam.transform``; ``predictor`` is an
    ``EfficientViTSamPredictor`` whose ``set_image`` runs that transform and stores the preprocessed
    tensor as ``features`` (the stub encoder is the identity).
    """
    if not _TOOLS:
        import torch
        from torch import nn
        from efficientvit.models.efficientvit.sam import EfficientViTSam, EfficientViTSamPredictor

        class Passthrough(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(0), requires_grad=False)  # For get_device().

            def forward(self, x):
                return x

        stub = EfficientViTSam(Passthrough(), nn.Identity(), nn.Identity(), image_size=(PROMPT_FRAME, 512)).eval()
        _TOOLS.update(model=stub, transform=stub.transform, predictor=EfficientViTSamPredictor(stub))
    return _TOOLS['transform'], _TOOLS['predictor']


def load_rgb(path, width=None, height=None):
    """Decode an image as an RGB uint8 array without EXIF transposition."""
    from PIL import Image
    with Image.open(path) as source:
        rgb = source.convert('RGB')
    if width is not None and rgb.size != (width, height):
        raise ValueError(f'{path} decodes to {rgb.size}, manifest says {(width, height)}')
    return np.array(rgb, dtype=np.uint8)  # A writable copy, so ToTensor never warns.


def _coco(annotation_path):
    key = str(Path(annotation_path).resolve())
    if key not in _COCO:
        from pycocotools.coco import COCO
        with contextlib.redirect_stdout(io.StringIO()):
            _COCO[key] = COCO(key)
    return _COCO[key]


def select_annotations(anns, max_boxes):
    """Largest ``area`` first, ties by annotation id, at most ``max_boxes``."""
    ordered = sorted(anns, key=lambda ann: (-float(ann['area']), int(ann['id'])))
    return ordered[:max_boxes] if max_boxes is not None else ordered


def low_res_target(masks, input_size, *, frame=PROMPT_FRAME, size=LOW_RES):
    """Map (B, H, W) masks to the decoder's (B, 1, 256, 256) grid; see the module docstring.

    Returns ``(target, valid)``: float32 coverage fractions and the (1, 1, 256, 256) mask of
    cells that overlap the resized image.
    """
    import torch
    import torch.nn.functional as F
    masks = torch.as_tensor(masks)
    if masks.ndim != 3:
        raise ValueError('masks must be (B, H, W)')
    h, w = int(input_size[0]), int(input_size[1])
    if frame % size or h > frame or w > frame:
        raise ValueError(f'input_size {input_size} does not fit the {frame} prompt frame')
    factor = frame // size
    soft = masks.to(torch.float32)[:, None]
    shrinking = h < soft.shape[-2] or w < soft.shape[-1]
    if len(soft):
        resized = F.interpolate(soft, (h, w), mode='bilinear', align_corners=False, antialias=shrinking)
    else:
        resized = soft.new_zeros((0, 1, h, w))
    padded = F.pad(resized.clamp(0, 1), (0, frame - w, 0, frame - h))
    target = F.avg_pool2d(padded, factor) if len(padded) else padded.new_zeros((0, 1, size, size))
    region = torch.zeros(1, 1, frame, frame)
    region[..., :h, :w] = 1
    valid = (F.avg_pool2d(region, factor) > 0).to(torch.float32)
    return target.contiguous(), valid


class CalibrationSet:
    """Records of one manifest ``role``, in manifest order; see the module docstring.

    ``limit`` keeps the first ``limit`` images of the role. ``cache`` keeps each image's resized
    uint8 raster (the ``SamResize`` output, about 0.5 MiB) and its masks as RLE in memory, so later
    passes skip decoding; ``x`` is rebuilt from the cached raster with the remaining transforms,
    which gives the same tensor. ``masks=False`` builds records with only the image fields, for
    passes that never read boxes or targets.
    """

    def __init__(self, coco_root=None, role='calib', limit=None, cache=True, max_boxes=4, *,
                 manifest=None, masks=True, _shared=None):
        if role not in ROLES:
            raise ValueError(f'role must be one of {ROLES}, not {role!r}')
        if max_boxes is not None and max_boxes < 1:
            raise ValueError('max_boxes must be positive')
        self.coco_root = Path(coco_root if coco_root is not None else default_coco_root()).expanduser()
        self.role, self.max_boxes, self.cache, self.with_masks = role, max_boxes, cache, masks
        self.manifest_path = Path(manifest) if manifest is not None else self.coco_root / MANIFEST_FILE
        if _shared is not None:
            self._manifest, entries, self._cache = _shared
        else:
            self._manifest = read_manifest(self.manifest_path)
            entries = [entry for entry in self._manifest['images'] if entry['role'] == role]
            self._cache = {}
        if limit is not None:
            if limit < 0 or limit > len(entries):
                raise ValueError(f'limit {limit} is outside [0, {len(entries)}] for role {role!r}')
            entries = entries[:limit]
        self.entries = entries
        self.image_dir = self.coco_root / self._manifest['image_dir']
        self.annotation_path = self.coco_root / ANNOTATION_FILE
        self._verify()

    # Identity

    def describe(self):
        """JSON-friendly identity of this set (for build records and score caches)."""
        return {'role': self.role, 'images': len(self), 'max_boxes': self.max_boxes,
                'manifest': self.manifest_path.name, 'manifest_sha256': cached_sha256(self.manifest_path),
                'image_dir': str(self.image_dir), 'annotations': str(self.annotation_path),
                'first_id': self.entries[0]['id'] if self.entries else None,
                'last_id': self.entries[-1]['id'] if self.entries else None,
                **self.fingerprint()}

    def fingerprint(self, *, masks=None):
        """What the records' content depends on, independent of where the files are stored.

        ``images_sha256`` hashes the ordered ``[id, file sha256]`` pairs of the image files. With
        ``masks`` (default: whether this set builds mask fields) it adds ``max_boxes`` and the
        annotation file's SHA-256, which fix the boxes and targets. Score caches key on this.
        """
        masks = self.with_masks if masks is None else masks
        pairs = [[int(e['id']), cached_sha256(self.image_dir / e['file_name'])] for e in self.entries]
        listing = json.dumps(pairs, separators=(',', ':'))
        result = {'role': self.role, 'count': len(self),
                  'images_sha256': hashlib.sha256(listing.encode('utf-8')).hexdigest()}
        if masks:
            result['max_boxes'] = self.max_boxes
            result['annotations_sha256'] = cached_sha256(self.annotation_path) if self.entries else None
        return result

    def head(self, count, *, masks=None):
        """The first ``count`` records as a set that shares this one's cache and verification."""
        return CalibrationSet(self.coco_root, self.role, count, self.cache, self.max_boxes,
                              manifest=self.manifest_path, masks=self.with_masks if masks is None else masks,
                              _shared=(self._manifest, self.entries, self._cache))

    def __len__(self):
        return len(self.entries)

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

    def images(self):
        """Yield only the (1, 3, 512, 512) inputs."""
        for index in range(len(self)):
            yield self._image(index)[0]

    # Records

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        entry = self.entries[index]
        x, resized_size, cached = self._image(index)
        original_size = (int(entry['height']), int(entry['width']))
        record = {'id': entry['id'], 'file_name': entry['file_name'], 'x': x,
                  'original_size': original_size, 'resized_size': resized_size,
                  'input_size': cached['input_size']}
        if self.with_masks:
            record.update(self._annotations(index, entry, cached))
        return record

    def _image(self, index):
        import torch
        entry = self.entries[index]
        cached = self._cache.get(entry['id'])
        transform, predictor = preprocessing_tools()
        resize, rest = transform.transforms[0], transform.transforms[1:]
        if cached is None or 'raster' not in cached:
            rgb = load_rgb(self.image_dir / entry['file_name'], entry['width'], entry['height'])
            from segment_anything.utils.transforms import ResizeLongestSide
            input_size = ResizeLongestSide.get_preprocess_shape(rgb.shape[0], rgb.shape[1], PROMPT_FRAME)
            cached = dict(cached or {}, raster=resize(rgb), input_size=tuple(int(v) for v in input_size))
            if self.cache:
                self._cache[entry['id']] = cached
        raster = cached['raster']
        tensor = raster
        for step in rest:
            tensor = step(tensor)
        x = tensor.unsqueeze(0).to(torch.float32).contiguous()
        return x, (int(raster.shape[0]), int(raster.shape[1])), cached

    def _annotations(self, index, entry, cached):
        import torch
        from pycocotools import mask as mask_utils
        if 'rles' not in cached:
            coco = _coco(self.annotation_path)
            missing = [ann_id for ann_id in entry['ann_ids'] if ann_id not in coco.anns]
            if missing:
                raise ValueError(f'{self.annotation_path} lacks annotations {missing[:5]} of image {entry["id"]}')
            anns = select_annotations([coco.anns[ann_id] for ann_id in entry['ann_ids']], self.max_boxes)
            masks = [coco.annToMask(ann) for ann in anns]
            cached['ann_ids'] = [int(ann['id']) for ann in anns]
            cached['areas'] = [float(ann['area']) for ann in anns]
            cached['xyxy'] = np.asarray([[x, y, x + w, y + h] for x, y, w, h in (ann['bbox'] for ann in anns)],
                                        dtype=np.float32).reshape(-1, 4)
            cached['rles'] = [mask_utils.encode(np.asfortranarray(m.astype(np.uint8))) for m in masks]
            if self.cache:
                self._cache[entry['id']] = cached
        original_size = (int(entry['height']), int(entry['width']))
        if cached['rles']:
            masks = np.stack([mask_utils.decode(rle) for rle in cached['rles']]).astype(bool)
        else:
            masks = np.zeros((0, *original_size), dtype=bool)
        _, predictor = preprocessing_tools()
        predictor.original_size, predictor.input_size = original_size, cached['input_size']
        xyxy = torch.as_tensor(cached['xyxy'])
        boxes = predictor.apply_boxes_torch(xyxy).to(torch.float32)
        target, valid = low_res_target(torch.from_numpy(masks), cached['input_size'])
        return {'boxes': boxes, 'boxes_xyxy': xyxy.clone(), 'ann_ids': list(cached['ann_ids']),
                'areas': list(cached['areas']), 'masks': torch.from_numpy(masks), 'target': target,
                'valid': valid}

    # Verification

    def _verify(self):
        missing = [entry['file_name'] for entry in self.entries
                   if not (self.image_dir / entry['file_name']).is_file()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} calibration images are missing from {self.image_dir}, '
                                    f'for example {missing[:3]}')
        if self.with_masks and self.entries and not self.annotation_path.is_file():
            raise FileNotFoundError(f'Missing calibration annotations: {self.annotation_path}')


def batches(data, count=None, batch_size=1):
    """Yield stacked (b, 3, 512, 512) inputs from records, a CalibrationSet or bare tensors."""
    import torch
    source = data.images() if isinstance(data, CalibrationSet) else data
    pending, seen = [], 0
    for item in source:
        if count is not None and seen >= count:
            break
        x = item['x'] if isinstance(item, dict) else item
        pending.append(x if x.ndim == 4 else x[None])
        seen += pending[-1].shape[0]
        if sum(t.shape[0] for t in pending) >= batch_size:
            yield torch.cat(pending)
            pending = []
    if pending:
        yield torch.cat(pending)


# Data setup


def eligible(ann):
    return not ann['iscrowd'] and ann['area'] >= 1 and min(ann['bbox'][2:]) > 0


def select_images(source):
    """Manifest entries for the seeded sample of the official train2017 annotations, in sample order."""
    ann_ids = {}
    for ann in source['annotations']:
        if eligible(ann):
            ann_ids.setdefault(ann['image_id'], []).append(ann['id'])
    roles = [role for role, count in ROLE_COUNTS.items() for _ in range(count)]
    sampled = random.Random(SEED).sample(sorted(ann_ids), len(roles))
    images = {image['id']: image for image in source['images']}
    return [{'id': image_id, 'role': role,
             **{key: images[image_id][key] for key in ('file_name', 'width', 'height')},
             'ann_ids': sorted(ann_ids[image_id])}
            for image_id, role in zip(sampled, roles, strict=True)]


def manifest_header():
    """The selection rule, recorded in the manifest and checked when it is reused."""
    return {'split': 'train2017', 'seed': SEED, **ROLE_COUNTS, 'image_dir': IMAGE_DIR,
            'source_annotations_sha256': TRAIN_ANNOTATIONS_SHA256}


def verify_manifest(path):
    manifest = read_manifest(path)
    roles = [entry['role'] for entry in manifest.get('images', [])]
    if (any(manifest.get(key) != value for key, value in manifest_header().items())
            or roles != [role for role, count in ROLE_COUNTS.items() for _ in range(count)]):
        raise ValueError(f'{path} does not match the calibration selection; move it aside and rerun setup')


def verify_source(path):
    if file_sha256(path) != TRAIN_ANNOTATIONS_SHA256:
        raise ValueError(f'Expected official COCO train2017 instance annotations at {path} (SHA-256 mismatch)')


def read_source(root):
    """The verified official train2017 annotations, from ``root`` or else from the official archive."""
    from tempfile import TemporaryDirectory, TemporaryFile
    from zipfile import ZipFile
    from models.efficientvit_sam_l0.evaluation.coco_data import BASE_URL, download

    with TemporaryDirectory() as directory:
        path = Path(root) / TRAIN_ANNOTATIONS
        if not path.is_file():
            with TemporaryFile() as archive:
                download(f'{BASE_URL}/annotations/annotations_trainval2017.zip', archive)
                with ZipFile(archive) as bundle:
                    path = Path(bundle.extract(TRAIN_ANNOTATIONS.as_posix(), directory))
        verify_source(path)
        return json.loads(path.read_text(encoding='utf-8'))


def _manifest_ids(manifest):
    return {int(entry['id']): entry for entry in manifest['images']}


def write_calibration_annotations(stream, manifest, source):
    """Write the manifest images' entries of the official train2017 instance annotations."""
    ids = _manifest_ids(manifest)
    subset = {key: value for key, value in source.items() if key not in ('images', 'annotations')}
    subset['images'] = [image for image in source['images'] if image['id'] in ids]
    subset['annotations'] = [ann for ann in source['annotations'] if ann['image_id'] in ids]
    stream.write(json.dumps(subset, separators=(',', ':')).encode('utf-8'))


def verify_calibration_annotations(path, manifest):
    """Every manifest image is present at its size, with every manifest annotation."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    ids = _manifest_ids(manifest)
    images = {image['id']: image for image in data.get('images', [])}
    anns = {ann['id']: ann for ann in data.get('annotations', [])}
    for image_id, entry in ids.items():
        image = images.get(image_id)
        if image is None or (image['width'], image['height']) != (entry['width'], entry['height']):
            raise ValueError(f'{path}: image {image_id} is missing or has other dimensions than the manifest')
        missing = [ann_id for ann_id in entry['ann_ids'] if anns.get(ann_id, {}).get('image_id') != image_id]
        if missing:
            raise ValueError(f'{path}: image {image_id} lacks manifest annotations {missing[:5]}')


def setup_calibration(coco_root=None):
    """Select, fetch and verify the calibration images and annotations; return the root."""
    from concurrent.futures import ThreadPoolExecutor
    from tqdm import tqdm
    from models.efficientvit_sam_l0.evaluation.coco_data import BASE_URL, download, prepare_file, read_image

    root = Path(coco_root if coco_root is not None else default_coco_root()).expanduser()
    manifest_path, annotations = root / MANIFEST_FILE, root / ANNOTATION_FILE
    if not (manifest_path.is_file() and annotations.is_file()):
        source = read_source(root)
        selected = {**manifest_header(), 'images': select_images(source)}
        prepare_file(annotations, lambda stream: write_calibration_annotations(stream, selected, source),
                     lambda path: verify_calibration_annotations(path, selected))
        prepare_file(manifest_path, lambda stream: stream.write(json.dumps(selected).encode('utf-8')),
                     verify_manifest)
    verify_manifest(manifest_path)
    manifest = read_manifest(manifest_path)
    verify_calibration_annotations(annotations, manifest)

    def prepare_image(entry):
        name = entry['file_name']
        try:
            prepare_file(root / IMAGE_DIR / name,
                         lambda stream: download(f'{BASE_URL}/train2017/{name}', stream),
                         lambda path: read_image(path, entry))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f'Calibration setup failed for image {entry["id"]} ({name}): {exc}') from exc

    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in tqdm(pool.map(prepare_image, manifest['images']), total=len(manifest['images']),
                      desc='Setup calibration', unit='image'):
            pass
    return root


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='Prepare the pruning calibration subset of COCO train2017.')
    commands = parser.add_subparsers(dest='command', required=True)
    setup = commands.add_parser('setup', help='Fetch and verify the calibration images and annotations')
    setup.add_argument('--coco-root', type=Path, default=None,
                       help='Data root (default: $COCO_ROOT, else ~/.cache/tinysegment/coco)')
    args = parser.parse_args(argv)
    try:
        root = setup_calibration(args.coco_root)
        print(f'Prepared {sum(ROLE_COUNTS.values())} calibration images at {root}')
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()

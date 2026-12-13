"""Package or install the pinned CPU pipeline. Baseline downloads stay in storage.py."""
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from models.storage import default_weights_dir, sha256


BUNDLE = Path('outputs/tinysegment-pipeline-v1.zip')
FILES = json.loads(Path(__file__).with_name('pipeline-v1.json').read_text())


def verify(path, entry):
    if path.stat().st_size != entry['bytes'] or sha256(path) != entry['sha256']:
        raise ValueError(f'Pipeline v1 checksum mismatch: {path}. Use a separate weights directory for other builds.')


def pack(root, destination):
    for name, entry in FILES.items():
        verify(root / name, entry)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, 'x') as archive:
        for name in FILES:
            archive.write(root / name, name)


def install(source, weights_dir=None):
    root = Path(weights_dir or default_weights_dir()).expanduser()
    missing = []
    for name, entry in FILES.items():
        path = root / name
        if path.exists():
            verify(path, entry)
        else:
            missing.append(name)
    if not missing:
        print(f'Verified pipeline v1 in {root}')
        return

    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix='.build-pipeline-') as directory:
        staging = Path(directory)
        if str(source).startswith('https://'):
            bundle = staging / BUNDLE.name
            with urlopen(source, timeout=60) as response, bundle.open('xb') as stream:
                shutil.copyfileobj(response, stream)
        else:
            bundle = Path(source).expanduser()
            if not bundle.is_file():
                raise FileNotFoundError(f'Missing {bundle}. Supply --pipeline ZIP_OR_HTTPS_URL or follow the README source build.')

        # Only write paths from the repository manifest. Verify all inputs before publishing any.
        try:
            with ZipFile(bundle) as archive:
                for name in missing:
                    if archive.getinfo(name).file_size != FILES[name]['bytes']:
                        raise ValueError(f'Unexpected pipeline v1 file size: {name}')
                    staged = staging / name
                    staged.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(name) as src, staged.open('xb') as dst:
                        shutil.copyfileobj(src, dst)
                    verify(staged, FILES[name])
        except (BadZipFile, KeyError) as exc:
            raise ValueError(f'Invalid pipeline v1 archive: {exc}') from exc
        for name in missing:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(staging / name, target)
            except FileExistsError:
                verify(target, FILES[name])
    print(f'Installed pipeline v1 in {root}')


if __name__ == '__main__':
    pack(default_weights_dir(), BUNDLE)
    print(BUNDLE)

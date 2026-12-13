"""Weight installation and prediction output protection."""
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from models.clip_vit_b32.tinyclip.loader import managed_checkpoint
from models.clip_vit_b32.tinyclip_int8 import loader as tiny
from models.clip_vit_b32.xnnpack_int8 import loader as clip
from models.efficientvit_sam_l0.int8_stage3_stage4 import INT8_VARIANT, PRUNED_INT8_VARIANT
from models.efficientvit_sam_l0.int8_stage3_stage4.loader import program_paths
from models.storage import MANIFEST, checkpoint_path, sha256, setup_weights, validate_output_path
from models.yolo_world_v2_small.xnnpack_int8 import loader as yolo
from tinysegment.cli import main
from tinysegment.pipeline import default_pruned_checkpoint


class WeightSafetyTests(unittest.TestCase):
    def test_output_protection_including_aliases(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            weights = root / 'weights'
            original = weights / MANIFEST['segmenter']['file']
            original.parent.mkdir(parents=True)
            original.write_bytes(b'original')
            candidate = root / 'candidate.bin'
            candidate.write_bytes(b'candidate')
            alias = root / 'alias.png'
            try:
                alias.symlink_to(original)
            except OSError:
                alias = None  # Creating a symlink needs an extra Windows privilege.
            hardlink = root / 'hardlink.png'
            os.link(original, hardlink)
            protected = [weights / 'new.png', original, hardlink, root / 'unknown.pt', candidate]
            if alias is not None:
                protected.append(alias)
            for output in protected:
                with self.assertRaises(ValueError):
                    validate_output_path(output, weights_dir=weights, inputs=[candidate])
            self.assertEqual(original.read_bytes(), b'original')
            validate_output_path(root / 'output.png', weights_dir=weights, inputs=[candidate])

    def test_baseline_setup_requires_an_intact_readonly_checkpoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with self.assertRaisesRegex(FileNotFoundError, 'setup-weights'):
                checkpoint_path('segmenter', root)
            path = root / 'test.pt'
            path.write_bytes(b'baseline')
            manifest = {'segmenter': {'file': 'test.pt', 'sha256': sha256(path)}}
            with patch('models.storage.MANIFEST', manifest):
                setup_weights(root)
                self.assertEqual(path.stat().st_mode & 0o222, 0)
                self.assertEqual(checkpoint_path('segmenter', weights_dir=root), path)
                path.chmod(0o644)
                path.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    checkpoint_path('segmenter', weights_dir=root)
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    checkpoint_path('segmenter', weights_dir=root, checkpoint=path)
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    setup_weights(root)
                self.assertEqual(path.read_bytes(), b'changed')

    def test_speech_download_is_explicit_and_rejects_partial_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            source.write_bytes(b'speech')
            target = root / 'models'
            entry = {'file': 'moonshine_tiny_streaming_en/baseline/artifacts/test.ort',
                     'url': source.as_uri(), 'sha256': sha256(source)}
            with patch('models.storage.MANIFEST', {}), patch('models.storage.manifest_entries', return_value=[entry]):
                setup_weights(target)
                self.assertFalse(target.exists())
                source.write_bytes(b'truncated')
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    setup_weights(target, speech=True)
                self.assertFalse((target / entry['file']).exists())
                source.write_bytes(b'speech')
                setup_weights(target, speech=True)
                self.assertEqual((target / entry['file']).read_bytes(), b'speech')

    def test_cli_rejects_aliases_before_loading_models(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        weights = root / 'models'
        load_stage = self.enterContext(patch('tinysegment.cli.load_stage'))
        load_models = self.enterContext(patch('tinysegment.cli.load_models'))

        def check(command, paths):
            for path in paths:
                with self.subTest(file=path), patch('sys.stderr', new_callable=StringIO) as errors:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b'original')
                    alias = root / 'prediction.png'
                    os.link(path, alias)
                    try:
                        with self.assertRaises(SystemExit) as caught:
                            main([*map(str, command), '--weights-dir', str(weights), '--output', str(alias)])
                        self.assertEqual(caught.exception.code, 2)
                        self.assertIn('different file', errors.getvalue())
                        self.assertEqual(path.read_bytes(), b'original')
                    finally:
                        alias.unlink()

        checkpoint = root / 'experiment.bin'
        check(['encode-text', 'person', '--checkpoint', checkpoint], [checkpoint])
        for variant in ('xnnpack_int8', 'pruned_xnnpack_int8'):
            directory = clip.program_dir(weights, variant=variant)
            check(['encode-text', 'person', '--variant', variant],
                  [directory / name for name in ('manifest.json', clip.PROGRAM, clip.TOKEN)])
        programs = [tiny.program_dir(weights) / name for name in ('manifest.json', *tiny.PROGRAMS)]
        check(['encode-text', 'person', '--variant', 'tinyclip_int8'], [*programs, managed_checkpoint(weights)])
        check(['detect', 'unused.jpg', '--embeddings', 'unused.npz', '--variant', 'xnnpack_int8'],
              [yolo.program_dir(weights) / name for name in ('manifest.json', *yolo.PROGRAMS.values())])
        for variant in (INT8_VARIANT, PRUNED_INT8_VARIANT):
            directory = root / variant
            files = list(program_paths(directory).values())
            if variant == PRUNED_INT8_VARIANT:
                files.append(directory / 'manifest.json')
            check(['segment', 'unused.jpg', '--boxes', 'unused.json', '--variant', variant,
                   '--segmenter-program-dir', directory], files)
        paths = program_paths(weights_dir=weights, variant=PRUNED_INT8_VARIANT)
        check(['run', 'unused.jpg', 'person', '--segmenter-variant', PRUNED_INT8_VARIANT],
              [default_pruned_checkpoint(weights), *paths.values()])
        load_stage.assert_not_called()
        load_models.assert_not_called()

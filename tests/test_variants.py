"""Stage dispatch, compatibility of model artifacts and compiled block installation."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from efficientvit.models.nn.ops import OpSequential
from torch import nn

from models.clip_vit_b32.pruned_xnnpack_int8 import VARIANT as PRUNED_CLIP
from models.clip_vit_b32.tinyclip.loader import managed_checkpoint
from models.clip_vit_b32.tinyclip_int8 import loader as tiny
from models.clip_vit_b32.xnnpack_int8.loader import PROGRAM, TOKEN
from models.efficientvit_sam_l0.int8_stage3_stage4 import INT8_VARIANT, PRUNED_INT8_VARIANT
from models.efficientvit_sam_l0.int8_stage3_stage4 import loader as sam
from models.storage import sha256, variant_artifacts
from models.yolo_world_v2_small.xnnpack_int8 import loader as yolo
from tinysegment.pipeline import load_stage


class DispatchTests(unittest.TestCase):
    def test_invalid_stage_and_program_combinations(self):
        with self.assertRaisesRegex(ValueError, 'detector'):
            load_stage('detector', INT8_VARIANT)
        with self.assertRaisesRegex(ValueError, 'program directory'):
            load_stage('segmenter', 'baseline', program_dir='unused')
        for name in ('pruned', PRUNED_INT8_VARIANT):
            with self.subTest(variant=name), self.assertRaisesRegex(ValueError, 'checkpoint'):
                load_stage('segmenter', name)

    def test_compiled_variants_require_cpu(self):
        compiled = {'clip': ('tinyclip_int8', 'xnnpack_int8', PRUNED_CLIP),
                    'detector': ('xnnpack_int8',), 'segmenter': (INT8_VARIANT, PRUNED_INT8_VARIANT)}
        for stage, names in compiled.items():
            for name in names:
                with self.subTest(stage=stage, variant=name), self.assertRaisesRegex(ValueError, 'CPU'):
                    load_stage(stage, name, device='mps')

    def test_missing_artifacts_identify_build_or_setup(self):
        root = self.enterContext(TemporaryDirectory())
        for name in ('int8', 'int16', 'pruned', 'pruned_int8', 'tinyclip', 'tinyclip_int8', 'xnnpack_int8', PRUNED_CLIP):
            hint = '--checkpoint' if name == 'tinyclip' else name + r'\.build'
            with self.subTest(variant=name), self.assertRaisesRegex(FileNotFoundError, hint):
                load_stage('clip', name, weights_dir=root)
        with patch.dict(os.environ, TINYSEGMENT_WEIGHTS_DIR=root):
            self.assertEqual(yolo.program_dir(), Path(root) / 'yolo_world_v2_small/xnnpack_int8/artifacts')
            with self.assertRaisesRegex(FileNotFoundError, r'xnnpack_int8\.build'):
                load_stage('detector', 'xnnpack_int8')


class ClipArtifactTests(unittest.TestCase):
    def test_checkpoint_integrity(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        for name in ('tinyclip', 'int8', 'pruned_int8'):
            with self.subTest(variant=name):
                directory = variant_artifacts(name, root, stage='clip')
                directory.mkdir(parents=True)
                if name == 'tinyclip':
                    managed_checkpoint(root).write_bytes(b'corrupted')
                else:
                    artifact = directory / 'text-int8.pt'
                    artifact.write_bytes(b'weights')
                    entry = dict(file=artifact.name, sha256='0' * 64, bytes=7)
                    (directory / 'manifest.json').write_text(json.dumps(dict(artifact=entry)))
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    load_stage('clip', name, weights_dir=root)

    def test_tinyclip_rejects_corrupt_program(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        directory = tiny.program_dir(root)
        directory.mkdir(parents=True)
        programs = {}
        for name in tiny.PROGRAMS:
            path = directory / name
            path.write_bytes(b'program')
            programs[name] = dict(sha256=sha256(path), bytes=7)
        (directory / 'manifest.json').write_text(json.dumps(dict(programs=programs)))
        (directory / tiny.PROGRAMS[-1]).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            load_stage('clip', 'tinyclip_int8', weights_dir=root)

    def test_standalone_bundle_size_identity_and_checksums(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / 'clip_vit_b32' / PRUNED_CLIP / 'artifacts'
            root.mkdir(parents=True)
            entries = {}
            for filename in (PROGRAM, TOKEN):
                path = root / filename
                path.write_bytes(filename.encode())
                entries[filename] = {'bytes': path.stat().st_size, 'sha256': sha256(path)}
            manifest = dict(variant=PRUNED_CLIP, programs={PROGRAM: entries[PROGRAM]},
                            token_table=entries[TOKEN], kept_layers=[0, 2, 4, 6, 8, 10],
                            checkpoint_sha256='a' * 64, resident_bytes=123)
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with patch('models.clip_vit_b32.xnnpack_int8.loader.CompiledText', return_value=nn.Identity()):
                stage = load_stage('clip', PRUNED_CLIP, weights_dir=directory)
            self.assertEqual(stage.metadata['variant'], PRUNED_CLIP)
            self.assertEqual(stage.metadata['kept_layers'], manifest['kept_layers'])
            self.assertEqual(stage.metadata['artifact_bytes'], sum(e['bytes'] for e in entries.values()))
            with self.assertRaisesRegex(ValueError, 'Expected a xnnpack_int8'):
                load_stage('clip', 'xnnpack_int8', checkpoint=root)
            for filename in (TOKEN, PROGRAM):
                with self.subTest(filename=filename):
                    (root / filename).write_bytes(b'corrupted')
                    with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                        load_stage('clip', PRUNED_CLIP, checkpoint=root / PROGRAM)
                    (root / filename).write_bytes(filename.encode())


class DetectorArtifactTests(unittest.TestCase):
    def test_bundle_integrity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'models'
            bundle = yolo.program_dir(root)
            bundle.mkdir(parents=True)
            manifest = {'detector_sha256': 'wrong', 'programs': {}}
            for shape, name in yolo.PROGRAMS.items():
                path = bundle / name
                path.write_bytes(name.encode())
                manifest['programs'][name] = dict(shape=list(shape), sha256=sha256(path))
            manifest_path = bundle / 'manifest.json'
            manifest_path.write_text(json.dumps(manifest))
            self.assertEqual(yolo.read_manifest(bundle), manifest)
            with patch.object(yolo, 'load_baseline', return_value=Mock(checkpoint=path)):
                with self.assertRaisesRegex(ValueError, 'checkpoint does not match'):
                    load_stage('detector', 'xnnpack_int8', weights_dir=root)
            path.write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                yolo.read_manifest(bundle)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                yolo.read_manifest(bundle)


class SamProgramTests(unittest.TestCase):
    def test_storage_requires_both_sam_programs(self):
        for missing, present in ((3, 4), (4, 3)):
            with self.subTest(stage=missing), TemporaryDirectory() as root:
                directory = Path(root) / 'efficientvit_sam_l0/int8_stage3_stage4/artifacts'
                directory.mkdir(parents=True)
                (directory / f'stage{present}-int8.pte').touch()
                with self.assertRaisesRegex(FileNotFoundError, f'stage{missing}-int8'):
                    load_stage('segmenter', INT8_VARIANT, weights_dir=root)

    def test_combined_loader_installs_each_program_in_its_own_entry(self):
        stages = [OpSequential([nn.Identity(), nn.Identity()]) for _ in range(5)]
        stage = SimpleNamespace(model=SimpleNamespace(image_encoder=SimpleNamespace(
            backbone=SimpleNamespace(stages=stages))), metadata={})
        expected = [list(s.op_list) for s in stages]
        with TemporaryDirectory() as tmp:
            paths = {i: Path(tmp).resolve() / f'stage{i}-int8.pte' for i in (3, 4)}
            programs = {path: nn.Identity() for path in paths.values()}
            for i, path in paths.items():
                path.write_bytes(f'stage {i}'.encode())
                expected[i][0] = programs[path]
            with patch.object(sam, 'load_segmenter', return_value=stage), \
                    patch.object(sam, 'RuntimeBlock', side_effect=programs.__getitem__):
                selected = load_stage('segmenter', 'int8_stage3_stage4', program_dir=tmp,
                                      checkpoint='custom.pth')
                self.assertIs(selected, stage)
                sam.load_segmenter.assert_called_once_with(weights_dir=None, checkpoint='custom.pth',
                                                                device='cpu')
            for i, path in paths.items():
                self.assertEqual(stage.metadata[f'stage{i}_program']['path'], str(path.resolve()))
        self.assertEqual([list(s.op_list) for s in stages], expected)

    def test_pruned_programs_are_bound_to_the_checkpoint(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        paths = sam.program_paths(weights_dir=root, variant=PRUNED_INT8_VARIANT)
        paths[3].parent.mkdir(parents=True)
        for path in paths.values():
            path.write_bytes(path.name.encode())
        programs = {p.name: sha256(p) for p in paths.values()}
        manifest = paths[3].with_name('manifest.json')
        stage = Mock(metadata={'pruned': {'sha256': 'correct'}})
        with patch('models.efficientvit_sam_l0.pruned.loader.load_segmenter', return_value=stage), \
                patch.object(sam, 'RuntimeBlock') as runtime:
            for checkpoint, hashes in [('wrong', programs), ('correct', {**programs, paths[4].name: 'wrong'})]:
                with self.subTest(checkpoint=checkpoint):
                    manifest.write_text(json.dumps(dict(checkpoint_sha256=checkpoint, programs=hashes)))
                    with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                        load_stage('segmenter', PRUNED_INT8_VARIANT, weights_dir=root, checkpoint='custom.pt')
            runtime.assert_not_called()

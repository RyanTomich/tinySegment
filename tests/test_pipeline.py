"""Pipeline composition, prompt reuse and standalone CLI inputs."""
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image

from tinysegment.cli import main
from tinysegment.pipeline import cached_text_encoder, load_models, render_overlay, segment_image


class PipelineTests(unittest.TestCase):
    def test_full_pipeline_default_models_and_checkpoint_overrides(self):
        root = Path('/example/weights')
        with patch('tinysegment.pipeline.load_stage') as load:
            load_models(weights_dir=root)
            self.assertEqual([c.args for c in load.call_args_list],
                             [('clip', 'pruned_xnnpack_int8'), ('detector', 'xnnpack_int8'),
                              ('segmenter', 'pruned_int8_stage3_stage4')])
            self.assertEqual(load.call_args.kwargs['checkpoint'], root / 'efficientvit_sam_l0/pruned/prune50/best/model.pt')
            load_models(segmenter_checkpoint='custom.pt')
            self.assertEqual(load.call_args.kwargs['checkpoint'], 'custom.pt')
            load_models(segmenter_variant='baseline')
            self.assertIsNone(load.call_args.kwargs['checkpoint'])

    def test_cache_reuses_only_the_last_ordered_query(self):
        text = Mock()
        encode = cached_text_encoder(text)
        labels = ('person', 'bus')
        reverse = labels[::-1]
        for query in (labels, labels, reverse, labels):
            encode(query)
        self.assertEqual(text.encode.call_args_list, [call(labels), call(reverse), call(labels)])

    def test_segmenter_receives_clean_image_and_boxes_in_detection_order(self):
        image = Image.new('RGB', (10, 10))
        boxes = [[1, 2, 5, 8], [0, 0, 3, 4]]
        detector, segmenter = Mock(), Mock()
        embeddings = object()
        detector.detect.return_value = {'boxes': boxes}
        result = segment_image(image, ('bus',), embeddings, detector, segmenter)
        detector.detect.assert_called_once_with(image, embeddings, ('bus',), .25, .7, 640)
        segmenter.segment.assert_called_once_with(image, boxes)
        self.assertEqual(result, (detector.detect.return_value, segmenter.segment.return_value))
        self.assertFalse(np.asarray(image).any())

    def test_no_detections_overlay(self):
        image = Image.new('RGB', (13, 17), (12, 34, 56))
        overlay = render_overlay(image, [], np.zeros((17, 13), bool))
        np.testing.assert_array_equal(overlay, image.convert('RGBA'))


class CliTests(unittest.TestCase):
    def test_clip_defaults_and_override(self):
        with patch('tinysegment.cli.execute') as execute:
            command = ['run', 'bus.jpg', 'person']
            main(command)
            self.assertEqual(execute.call_args.args[0].clip_variant, 'pruned_xnnpack_int8')
            main([*command, '--clip-variant', 'baseline'])
            self.assertEqual(execute.call_args.args[0].clip_variant, 'baseline')
            main(['encode-text', 'person', '--output', 'text.npz'])
            self.assertEqual(execute.call_args.args[0].variant, 'baseline')

        with patch('tinysegment.demo.server.serve') as serve:
            main(['demo'])
            self.assertEqual(serve.call_args.kwargs['clip_variant'], 'pruned_xnnpack_int8')
            main(['demo', '--clip-variant', 'baseline'])
            self.assertEqual(serve.call_args.kwargs['clip_variant'], 'baseline')

    def test_cli_uses_exif_corrected_rgb_coordinates(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'image.jpg'
            image = Image.new('L', (13, 17))
            exif = image.getexif()
            exif[274] = 6
            image.save(path, exif=exif)
            boxes = Path(directory) / 'boxes.json'
            boxes.write_text(json.dumps({'image_size': [17, 13], 'boxes': []}))
            with patch('tinysegment.cli.load_stage') as load:
                segment = load.return_value.segment
                segment.return_value = {'combined_mask': np.zeros((13, 17), bool)}
                main(['segment', str(path), '--boxes', str(boxes),
                      '--output', str(Path(directory) / 'mask.npz')])
            frame, _ = segment.call_args.args
            self.assertEqual((frame.size, frame.mode), ((17, 13), 'RGB'))

            boxes.write_text(json.dumps({'image_size': [13, 17], 'boxes': []}))
            output = Path(directory) / 'bad.npz'
            with (patch('tinysegment.cli.load_stage') as load, patch('sys.stderr', new_callable=StringIO) as errors,
                  self.assertRaises(SystemExit) as caught):
                main(['segment', str(path), '--boxes', str(boxes), '--output', str(output)])
            self.assertEqual(caught.exception.code, 2)
            self.assertIn('image_size', errors.getvalue())
            load.assert_not_called()
            self.assertFalse(output.exists())

"""Website HTTP responses for a controlled camera frame and spoken target."""
from io import BytesIO
import json
from threading import Event, Thread
import unittest
from unittest.mock import Mock, patch
from urllib.request import urlopen

import numpy as np
from PIL import Image

from tinysegment.demo.app import Demo
from tinysegment.demo.server import make_server
from tinysegment.pipeline import render_overlay


class DemoServerTests(unittest.TestCase):
    def test_camera_stream_waits_for_startup_and_serves_multiple_jpegs(self):
        demo = Demo()
        with make_server(demo, port=0) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f'http://127.0.0.1:{server.server_port}/camera.mjpg'
                with urlopen(url, timeout=3) as response:
                    self.assertEqual(response.headers.get_param('boundary'), 'frame')
                    for value in (25, 75):
                        demo.camera._publish(np.full((8, 8, 3), value, dtype=np.uint8))
                        self.assertEqual(response.readline(), b'--frame\r\n')
                        self.assertEqual(response.readline(), b'Content-Type: image/jpeg\r\n')
                        self.assertEqual(response.readline(), f'Content-Length: {len(demo.camera.jpeg)}\r\n'.encode())
                        self.assertEqual(response.readline(), b'\r\n')
                        with Image.open(BytesIO(response.read(len(demo.camera.jpeg)))) as frame:
                            self.assertEqual(frame.getpixel((0, 0)), (value, value, value))
                        self.assertEqual(response.readline(), b'\r\n')
                    demo.camera.stop()
                    self.assertEqual(response.read(), b'--frame--\r\n')
            finally:
                demo.camera.stop()
                server.shutdown()
                thread.join()

    def test_repeated_spoken_commands_detect_on_successive_frames(self):
        demo = Demo()
        text, detector, sam = Mock(), Mock(), Mock()
        with patch('tinysegment.demo.app.load_models', return_value=(text, detector, sam)):
            demo._load_vision()
        detector.detect.return_value = {'boxes': []}
        sam.segment.return_value = {'combined_mask': np.zeros((8, 8), dtype=bool)}
        frames = [np.full((8, 8, 3), value, dtype=np.uint8) for value in (50, 100)]
        command = 'Hey Bob, find a person'
        completed = []
        with patch('tinysegment.demo.app.time') as clock:
            for timestamp, line in enumerate((command, command, ''), start=1):
                clock.perf_counter.return_value = timestamp
                stream = Mock(finished_lines=[line] if line else [], live_text=line, opened_at=0)
                demo.speech._close_stream(stream)

            # Both commands arrived before the detector was available to consume them.
            demo._requests.put(None)
            def encode(labels):
                clock.perf_counter.return_value += 0.0104
                return text.encode.return_value

            def segment(image, boxes):
                clock.perf_counter.return_value += 0.0204
                return sam.segment.return_value

            def render(image, boxes, mask):
                clock.perf_counter.return_value += 0.5
                return render_overlay(image, boxes, mask)

            def record_look(*args):
                completed.append(demo.mask_snapshot())
                return {}

            text.encode.side_effect = encode
            sam.segment.side_effect = segment
            with (
                patch.object(demo.camera, 'latest', side_effect=frames),
                patch('tinysegment.demo.app.render_overlay', render),
                patch.object(demo, '_look', record_look),
            ):
                demo._segment_loop()
        text.encode.assert_called_once_with(('person',))
        self.assertEqual([latency for _, _, latency in completed], [31, 20])
        self.assertNotEqual(completed[0][1], completed[1][1])
        self.assertEqual([row['text'] for row in demo.focus.snapshot()['transcripts']], [command, command])
        self.assertEqual([args.args[2] for args in detector.detect.call_args_list], [('person',), ('person',)])
        for entry, detection in zip(demo.focus.snapshot()['transcripts'], detector.detect.call_args_list, strict=True):
            highlighted = [part['text'] for part in entry['fragments'] if part['kind'] == 'object']
            self.assertEqual(highlighted, list(detection.args[2]))
        self.assertEqual([args.args[0].getpixel((0, 0)) for args in sam.segment.call_args_list],
                         [(50, 50, 50), (100, 100, 100)])
        with Image.open(BytesIO(demo.mask_png)) as snapshot:
            self.assertEqual(snapshot.getpixel((0, 0)), (100, 100, 100, 255))

    def test_camera_state_and_segmentation_snapshot(self):
        demo = Demo()
        frame = np.full((16, 12, 3), (30, 50, 90), dtype=np.uint8)
        demo.camera._publish(frame)
        text, detector, sam = Mock(), Mock(), Mock()
        detector.detect.return_value = {'boxes': [[1, 2, 8, 11]]}
        mask = np.zeros(frame.shape[:2], dtype=bool)
        mask[2:11, 1:8] = True
        sam.segment.return_value = {'combined_mask': mask}
        with patch('tinysegment.demo.app.load_models', return_value=(text, detector, sam)):
            demo._load_vision()

        target = demo.focus.finish('Hey Bob, find my keys')
        self.assertIsNone(demo.state()['vision']['mask_version'])
        finished = Event()
        def record_look(*args):
            finished.set()
            return {}

        with patch.object(demo, '_look', side_effect=record_look):
            worker = Thread(target=demo._segment_loop, daemon=True)
            worker.start()
            try:
                demo.request_segment(target)
                self.assertTrue(finished.wait(5), demo.vision_status)
            finally:
                demo.stop()
                worker.join(timeout=2)
        text.encode.assert_called_once_with(('keys',))
        with make_server(demo, port=0) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f'http://127.0.0.1:{server.server_port}'
                with urlopen(url, timeout=5) as page:
                    self.assertIn(b'TinySegment', page.read())
                with urlopen(url + '/api/state', timeout=5) as response:
                    state = json.load(response)
                    self.assertEqual(state['camera']['status'], 'live')
                    self.assertEqual(state['focus']['phrase'], 'keys')
                    self.assertEqual(state['vision']['status'], 'ready')
                    self.assertEqual(state['vision']['detections'], 1)
                with urlopen(url + '/camera.jpg', timeout=5) as response:
                    camera = Image.open(BytesIO(response.read()))
                    self.assertEqual((camera.format, camera.size), ('JPEG', (12, 16)))
                    np.testing.assert_allclose(camera.getpixel((0, 0)), (90, 50, 30), atol=2)
                with urlopen(url + '/mask.png', timeout=5) as response:
                    self.assertEqual(response.headers['X-Mask-Version'], state['vision']['mask_version'])
                    self.assertEqual(int(response.headers['X-Mask-Latency-Ms']), demo.mask_latency_ms)
                    overlay = Image.open(BytesIO(response.read()))
                    self.assertEqual((overlay.format, overlay.mode, overlay.size), ('PNG', 'RGBA', (12, 16)))
                    self.assertNotEqual(overlay.getpixel((2, 3)), overlay.getpixel((11, 15)))
            finally:
                server.shutdown()
                thread.join()

"""Speech, camera lifecycle, queued inference and the website's snapshot endpoints."""
from http.client import HTTPResponse
from io import BytesIO
import json
from socket import socketpair
from threading import Thread
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from PIL import Image

from tinysegment.demo.app import Demo
from tinysegment.demo.camera import Camera
from tinysegment.demo.focus import Focus
from tinysegment.demo.server import handler_for


class FocusTests(unittest.TestCase):
    def test_commands_and_transcript_clearing(self):
        focus = Focus()
        for wake in ('hey bob', 'Hi, Bob', 'Okay Bob', 'Bob'):
            with self.subTest(wake=wake):
                line = f'{wake}, where are my keys?'
                self.assertEqual(focus.finish(line), 'keys')
                parts = focus.snapshot()['transcripts'][-1]['fragments']
                self.assertEqual(''.join(p['text'] for p in parts), line)
                self.assertEqual([p['text'] for p in parts if p['kind'] != 'plain'], [wake, 'keys'])
        self.assertEqual(focus.finish('hey Bob, help me find my keys'), 'keys')
        for line in ('the keys are on the table', 'I told Bob to find my keys', 'Hi Bob!', 'Bob, find the'):
            self.assertIsNone(focus.finish(line))
        focus.clear_transcripts()
        state = focus.snapshot()
        self.assertEqual(state['transcripts'], [])
        self.assertEqual(state['heard'], '')
        self.assertEqual(state['phrase'], 'keys')


class CameraTests(unittest.TestCase):
    def test_viewers_skip_to_the_latest_frame(self):
        camera = Camera()
        slow, fast = camera.jpeg_frames(), camera.jpeg_frames()
        for value in (10, 20, 30):
            camera._publish(np.full((8, 8, 3), value, np.uint8))
            self.assertIs(next(fast), camera.jpeg)
            if value != 20:
                self.assertIs(next(slow), camera.jpeg)
        camera.stop()
        self.assertIsNone(next(slow, None))

    def test_backend_order_and_release(self):
        for platform, backends in (
            ('darwin', [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]),
            ('win32', [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]),
            ('linux', [cv2.CAP_ANY]),
        ):
            with self.subTest(platform=platform):
                camera = Camera(3)
                captures = [Mock() for _ in backends]
                captures[0].isOpened.return_value = False
                if platform == 'win32':
                    captures[1].read.return_value = (True, np.empty(0))
                captures[-1].isOpened.return_value = True
                frame = np.full((6, 8, 3), 80, dtype=np.uint8)

                def read_first_frame():
                    camera._stop.set()
                    return True, frame

                captures[-1].read.side_effect = read_first_frame
                with (patch('sys.platform', platform),
                      patch('cv2.VideoCapture', side_effect=captures) as open_capture):
                    camera._run()
                self.assertEqual(open_capture.call_args_list, [call(3, backend) for backend in backends])
                for capture in captures:
                    capture.release.assert_called_once()
                self.assertEqual(camera.status, 'live')
                np.testing.assert_array_equal(camera.latest(), frame)
                jpeg = cv2.imdecode(np.frombuffer(camera.jpeg, np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(jpeg.shape, frame.shape)

    def test_error_identifies_camera_and_backends(self):
        camera = Camera(4)
        failed = Mock()
        failed.read.side_effect = cv2.error('unavailable')
        with patch('sys.platform', 'darwin'), patch('cv2.VideoCapture', return_value=failed):
            camera._run()
        self.assertEqual(camera.status, 'error')
        for detail in ('camera 4', 'AVFOUNDATION', 'ANY'):
            self.assertIn(detail, camera.error)
        self.assertEqual(failed.release.call_count, 2)

    def test_reachy_reader_bypasses_webcam_discovery(self):
        camera = Camera()
        frame = np.ones((4, 8, 3), dtype=np.uint8)

        def read():
            camera._stop.set()
            return frame

        with patch('cv2.VideoCapture') as open_capture:
            camera.start(reader=read)
            camera._thread.join(timeout=2)
            camera.stop()
        open_capture.assert_not_called()
        np.testing.assert_array_equal(camera.latest(), frame)


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.demo = Demo(clip_variant='baseline')
        self.addCleanup(self.demo.stop)
        self.enterContext(patch('tinysegment.demo.app.print'))
        self.text, self.detector, self.sam = Mock(), Mock(), Mock()
        models = self.text, self.detector, self.sam
        with patch('tinysegment.demo.app.load_models', return_value=models) as load:
            self.demo._load_vision()
        self.assertEqual(load.call_args.kwargs['clip_variant'], 'baseline')

    def test_repeated_commands_use_fresh_frames_and_ignore_silence(self):
        demo = self.demo
        self.detector.detect.return_value = {'boxes': []}
        self.sam.segment.return_value = {'combined_mask': np.zeros((8, 8), bool)}
        command = 'Hey Bob, find a person'
        # Both commands arrive before the worker can read a frame.
        for lines in ([command, command], []):
            demo.speech._close_stream(Mock(finished_lines=lines, live_text='', opened_at=0))
        self.assertEqual([line['text'] for line in demo.focus.snapshot()['transcripts']], [command, command])
        demo._requests.put(None)
        frames = [np.full((8, 8, 3), value, np.uint8) for value in (50, 100)]
        snapshots = []

        def record_snapshot(*args):
            snapshots.append(demo.mask_snapshot())
            return {}

        with (patch.object(demo.camera, 'latest', side_effect=frames),
              patch.object(demo, '_look', side_effect=record_snapshot),
              patch('tinysegment.demo.app.time') as clock):
            clock.perf_counter.side_effect = [0, .0104, .0308, 1, 1, 1.0204]
            demo._segment_loop()
        self.assertEqual([latency for _, _, latency in snapshots], [31, 20])
        self.assertNotEqual(snapshots[0][1], snapshots[1][1])
        self.text.encode.assert_called_once_with(('person',))
        self.assertEqual([c.args[2] for c in self.detector.detect.call_args_list], [('person',), ('person',)])
        self.assertEqual([c.args[0].getpixel((0, 0)) for c in self.sam.segment.call_args_list],
                         [(50, 50, 50), (100, 100, 100)])
        with Image.open(BytesIO(demo.mask_png)) as snapshot:
            self.assertEqual(snapshot.getpixel((0, 0)), (100, 100, 100, 255))

    def test_camera_stream_waits_for_frames_and_closes_on_stop(self):
        camera = self.demo.camera
        client, server = socketpair()
        with client, server, HTTPResponse(client) as response:
            client.settimeout(3)
            client.sendall(b'GET /camera.mjpg HTTP/1.0\r\n\r\n')
            worker = Thread(target=handler_for(self.demo), args=(server, ('localhost', 0), None), daemon=True)
            worker.start()
            response.begin()
            self.assertEqual(response.headers.get_param('boundary'), 'frame')
            for value in (25, 75):
                camera._publish(np.full((8, 8, 3), value, np.uint8))
                self.assertEqual(response.readline(), b'--frame\r\n')
                self.assertEqual(response.readline(), b'Content-Type: image/jpeg\r\n')
                self.assertEqual(response.readline(), f'Content-Length: {len(camera.jpeg)}\r\n'.encode())
                self.assertEqual(response.read(len(camera.jpeg) + 4), b'\r\n' + camera.jpeg + b'\r\n')
            camera.stop()
            self.assertEqual(response.readline(), b'--frame--\r\n')
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())

    def test_camera_and_mask_snapshots_before_and_after_detection(self):
        demo = self.demo
        handler = handler_for(demo)

        def get(path, status=200):
            # Exercise the HTTP protocol without opening a listening port.
            client, server = socketpair()
            with client, server:
                client.settimeout(3)
                server.settimeout(3)
                client.sendall(f'GET {path} HTTP/1.0\r\n\r\n'.encode())
                handler(server, ('localhost', 0), None)
                with HTTPResponse(client) as response:
                    response.begin()
                    self.assertEqual(response.status, status)
                    return response.read(), response.headers

        get('/camera.jpg', 503)
        get('/mask.png', 204)
        demo.camera._publish(np.full((16, 12, 3), (30, 50, 90), dtype=np.uint8))
        self.detector.detect.return_value = {'boxes': [[1, 2, 8, 11]]}
        mask = np.zeros((16, 12), bool)
        mask[2:11, 1:8] = True
        self.sam.segment.return_value = {'combined_mask': mask}
        demo.request_segment(demo.focus.finish('Hey Bob, find my keys'))
        demo._requests.put(None)
        demo._segment_loop()
        state = json.loads(get('/api/state')[0])
        self.assertEqual(state['camera']['status'], 'live')
        self.assertEqual(state['focus']['phrase'], 'keys')
        self.assertEqual(state['vision']['status'], 'ready')
        self.assertEqual(state['vision']['detections'], 1)
        with Image.open(BytesIO(get('/camera.jpg?t=1')[0])) as camera:
            self.assertEqual((camera.format, camera.size), ('JPEG', (12, 16)))
            np.testing.assert_allclose(camera.getpixel((0, 0)), (90, 50, 30), atol=2)
        png, headers = get('/mask.png')
        self.assertEqual(headers['X-Mask-Version'], state['vision']['mask_version'])
        self.assertEqual(int(headers['X-Mask-Latency-Ms']), demo.mask_latency_ms)
        with Image.open(BytesIO(png)) as overlay:
            self.assertEqual((overlay.format, overlay.mode, overlay.size), ('PNG', 'RGBA', (12, 16)))
            self.assertNotEqual(overlay.getpixel((2, 3)), overlay.getpixel((11, 15)))

"""Website HTTP responses for a controlled camera frame and spoken target."""
from io import BytesIO
from threading import Thread
import unittest
from unittest.mock import Mock, patch
from urllib.request import urlopen

import numpy as np
from PIL import Image

from tinysegment.demo.app import Demo
from tinysegment.demo.server import make_server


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
        demo._models = text, detector, sam
        detector.detect.return_value = {'boxes': []}
        sam.segment.return_value = {'combined_mask': np.zeros((8, 8), dtype=bool)}
        frames = [np.full((8, 8, 3), value, dtype=np.uint8) for value in (50, 100)]
        command = 'Hey Bob, find a person'
        for line in (command, command, ''):
            stream = Mock(finished_lines=[line] if line else [], live_text=line, opened_at=0)
            demo.speech._close_stream(stream)

        # Both commands arrived before the detector was available to consume them.
        demo._requests.put(None)
        with patch.object(demo.camera, 'latest', side_effect=frames):
            demo._segment_loop()
        self.assertEqual([row['text'] for row in demo.focus.snapshot()['transcripts']], [command, command])
        self.assertEqual([args.args[2] for args in detector.detect.call_args_list], [('person',), ('person',)])
        for entry, detection in zip(demo.focus.snapshot()['transcripts'], detector.detect.call_args_list, strict=True):
            highlighted = [part['text'] for part in entry['fragments'] if part['kind'] == 'object']
            self.assertEqual(highlighted, list(detection.args[2]))
        self.assertEqual([args.args[0].getpixel((0, 0)) for args in sam.segment.call_args_list],
                         [(50, 50, 50), (100, 100, 100)])
        with Image.open(BytesIO(demo.mask_png)) as snapshot:
            self.assertEqual(snapshot.getpixel((0, 0)), (100, 100, 100, 255))

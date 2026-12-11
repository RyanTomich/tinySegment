"""Website HTTP responses for a controlled camera frame and spoken target."""
from io import BytesIO
from threading import Thread
import unittest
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

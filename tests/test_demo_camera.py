"""Website webcam selection and capture lifecycle."""
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from tinysegment.demo.camera import Camera


class DemoCameraTests(unittest.TestCase):
    def test_each_viewer_skips_to_latest_frame(self):
        camera = Camera()
        slow_viewer = camera.jpeg_frames()
        fast_viewer = camera.jpeg_frames()
        for value in (10, 30, 50):
            camera._publish(np.full((8, 8, 3), value, dtype=np.uint8))
            self.assertEqual(next(fast_viewer), camera.jpeg)
            if value == 10:
                self.assertEqual(next(slow_viewer), camera.jpeg)
        self.assertEqual(next(slow_viewer), camera.jpeg)
        camera.stop()
        self.assertIsNone(next(fast_viewer, None))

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

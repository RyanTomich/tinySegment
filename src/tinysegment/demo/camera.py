"""Laptop camera frames for the demo page."""
import sys
import threading
import time
from collections import deque


class Camera:
    def __init__(self, index=0):
        self.index = index
        self.jpeg = b''
        self.frame = None
        self.status = 'connecting'
        self.error = ''
        self.fps = 0.0
        self._times = deque()
        self._reader = None
        self._stop = threading.Event()
        self._thread = None
        self._frame_ready = threading.Condition()
        self._sequence = 0

    def start(self, reader=None):
        self._reader = reader
        self._thread = threading.Thread(target=self._run, name='demo-camera', daemon=True)
        self._thread.start()

    def stop(self):
        with self._frame_ready:
            self._stop.set()
            self._frame_ready.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def latest(self):
        with self._frame_ready:
            return None if self.frame is None else self.frame.copy()

    def jpeg_frames(self):
        """Yield the newest JPEG per viewer, or None on idle to check the connection."""
        seen = 0
        while True:
            with self._frame_ready:
                ready = self._frame_ready.wait_for(
                    lambda: self._stop.is_set() or self._sequence != seen, timeout=5)
                if self._stop.is_set():
                    return
                seen = self._sequence
                jpeg = self.jpeg if ready else None
            yield jpeg

    def _run(self):
        if self._reader is not None:
            while not self._stop.is_set():
                frame = self._reader()
                if frame is None or getattr(frame, 'size', 0) == 0:
                    time.sleep(0.02)
                    continue
                self._publish(frame)
            return
        import cv2
        preferred = {'darwin': ('AVFOUNDATION',), 'win32': ('DSHOW', 'MSMF')}
        backends = (*preferred.get(sys.platform, ()), 'ANY')
        for name in backends:
            if self._stop.is_set():
                return
            backend = getattr(cv2, f'CAP_{name}', None)
            if backend is None:
                continue
            camera = None
            try:
                camera = cv2.VideoCapture(self.index, backend)
                if not camera.isOpened():
                    continue
                ok, frame = camera.read()
                if not ok or frame is None or frame.size == 0:
                    continue
                self._publish(frame)
                while not self._stop.is_set():
                    ok, frame = camera.read()
                    if ok and frame is not None and frame.size:
                        self._publish(frame)
                    else:
                        self._stop.wait(0.05)
                return
            except cv2.error:
                continue
            finally:
                if camera is not None:
                    camera.release()
        self.error = f"Cannot read camera {self.index} using {', '.join(backends)}. Check camera access or select another --camera index."
        self.status = 'error'

    def _publish(self, frame):
        import cv2
        ok, encoded = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return
        with self._frame_ready:
            now = time.perf_counter()
            self._times.append(now)
            while self._times and now - self._times[0] > 1.0:
                self._times.popleft()
            self.fps = float(len(self._times))
            self.frame = frame
            self.jpeg = encoded.tobytes()
            self.status = 'live'
            self.error = ''
            self._sequence += 1
            self._frame_ready.notify_all()

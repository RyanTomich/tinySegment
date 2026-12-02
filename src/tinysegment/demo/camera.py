"""Laptop camera frames for the demo page."""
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
        self._lock = threading.Lock()

    def start(self, reader=None):
        self._reader = reader
        self._thread = threading.Thread(target=self._run, name='demo-camera', daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def latest(self):
        with self._lock:
            return None if self.frame is None else self.frame.copy()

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
        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if hasattr(cv2, 'CAP_DSHOW') else (None,)
        camera = None
        for backend in backends:
            candidate = cv2.VideoCapture(self.index) if backend is None else cv2.VideoCapture(self.index, backend)
            if not candidate.isOpened():
                candidate.release()
                continue
            ok, frame = candidate.read()
            if ok and frame is not None and frame.size:
                camera = candidate
                self._publish(frame)
                break
            candidate.release()
        if camera is None:
            self.status = 'error'
            self.error = f'Cannot open camera {self.index}'
            return
        try:
            while not self._stop.is_set():
                ok, frame = camera.read()
                if not ok or frame is None or frame.size == 0:
                    time.sleep(0.05)
                    continue
                self._publish(frame)
        finally:
            camera.release()

    def _publish(self, frame):
        import cv2
        ok, encoded = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return
        with self._lock:
            now = time.perf_counter()
            self._times.append(now)
            while self._times and now - self._times[0] > 1.0:
                self._times.popleft()
            self.fps = float(len(self._times))
            self.frame = frame
            self.jpeg = encoded.tobytes()
            self.status = 'live'
            self.error = ''

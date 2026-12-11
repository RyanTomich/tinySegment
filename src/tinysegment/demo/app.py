"""Camera, speech, segmentation, and an optional Reachy head."""
import io
import threading
import time
from datetime import datetime
from queue import SimpleQueue
from uuid import uuid4

import numpy as np
from PIL import Image

from tinysegment.demo.camera import Camera
from tinysegment.demo.focus import Focus
from tinysegment.demo.speech import Speech
from tinysegment.pipeline import cached_text_encoder, load_models, render_overlay, segment_image

_NO_ROBOT_STATUS = 'No robot detected. Using local camera.'


class Demo:
    def __init__(self, *, camera=0, weights_dir=None, **model_options):
        self.focus = Focus()
        self.camera = Camera(camera)
        self.speech = Speech(self.focus, self.request_segment, weights_dir, self.log)
        self.model_options = dict(weights_dir=weights_dir, **model_options)
        # The compiled YOLO backbone requires a fixed (height, width) after letterboxing.
        self.detector_size = (640, 480) if model_options.get('detector_variant') == 'xnnpack_int8' else 640
        self.mask_png = b''
        self.mask_version = None
        self.mask_latency_ms = None
        self.detections = 0
        self.vision_status = 'loading'
        self.head_status = ''
        self.robot = None
        self.robot_error = ''
        self.events = []
        self._requests = SimpleQueue()
        self._stop = threading.Event()
        self._models = None
        self._lock = threading.Lock()

    def start(self):
        self._connect_robot()
        if self.robot is not None and getattr(self.robot.media_manager, 'camera', None) is not None:
            self.camera.start(reader=self.robot.media.get_frame)
            self.head_status = 'Using the Reachy camera. The head will turn toward a segmented object.'
        else:
            self.camera.start()
        threading.Thread(target=self._load_vision, name='demo-vision-load', daemon=True).start()
        self.speech.start()
        self._segment_thread = threading.Thread(target=self._segment_loop, name='demo-segment', daemon=True)
        self._segment_thread.start()

    def stop(self):
        self._stop.set()
        self._requests.put(None)
        self.speech.stop()
        self.camera.stop()

    def request_segment(self, phrase):
        self._requests.put(phrase)

    def mask_snapshot(self):
        with self._lock:
            return self.mask_png, self.mask_version, self.mask_latency_ms

    def log(self, row):
        record = {'time': datetime.now().strftime('%H:%M:%S'), **row}
        parts = [record['time'], record.get('step', ''), record.get('detail', '')]
        for key in ('audio_s', 'speech_ms', 'text_ms', 'segment_ms', 'boxes', 'head_start_ms', 'head_done_ms'):
            if key in record:
                parts.append(f'{key}={record[key]}')
        print('  '.join(str(part) for part in parts if part != ''), flush=True)
        with self._lock:
            self.events.append(record)
            del self.events[:-30]

    def state(self):
        with self._lock:
            events = list(self.events)
            vision = {'status': self.vision_status, 'detections': self.detections, 'mask_version': self.mask_version}
        return {
            'focus': self.focus.snapshot(),
            'speech': {
                'status': self.speech.status,
                'error': self.speech.error,
                'source': self.speech.source,
                'level': round(self.speech.level, 4),
                'active': self.speech.speech,
                **self.speech.snapshot_settings(),
            },
            'camera': {'status': self.camera.status, 'error': self.camera.error, 'fps': round(self.camera.fps, 1)},
            'vision': vision,
            'robot': {
                'connected': self.robot is not None,
                'error': self.robot_error,
                'head': self.head_status,
            },
            'events': events,
        }

    def _load_vision(self):
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='`torch.jit.load` is deprecated')
                text, detector, segmenter = load_models(**self.model_options)
                self._models = cached_text_encoder(text), detector, segmenter
            self.vision_status = 'ready'
        except Exception as exc:
            self.vision_status = f'error: {type(exc).__name__}: {exc}'

    def _connect_robot(self):
        try:
            from reachy_mini import ReachyMini
            # Hardware daemon only. A second simulated daemon would take the USB port.
            self.robot = ReachyMini(connection_mode='localhost_only', timeout=8.0, spawn_daemon=False, use_sim=False)
            self.robot_error = ''
        except Exception as exc:
            self.robot = None
            self.robot_error = f'{type(exc).__name__}: {exc}'
            self.head_status = _NO_ROBOT_STATUS

    def _segment_loop(self):
        while not self._stop.is_set():
            phrase = self._requests.get()
            if phrase is None or self._stop.is_set():
                return
            frame = self.camera.latest()
            while self._models is None or frame is None:
                if self.vision_status.startswith('error'):
                    break
                if self._stop.wait(0.3):
                    return
                frame = self.camera.latest()
            if self._models is None or frame is None:
                continue
            try:
                self.vision_status = 'segmenting'
                image = Image.fromarray(frame[:, :, ::-1].copy())
                encode, detector, segmenter = self._models
                labels = (phrase,)
                pipeline_start = time.perf_counter()
                embedding = encode(labels)
                encoded_at = time.perf_counter()
                detections, result = segment_image(image, labels, embedding, detector, segmenter,
                                                   image_size=self.detector_size)
                mask_ready_at = time.perf_counter()
                encode_ms = (encoded_at - pipeline_start) * 1000
                segment_ms = (mask_ready_at - encoded_at) * 1000
                latency_ms = round((mask_ready_at - pipeline_start) * 1000)
                mask = result['combined_mask']
                overlay = render_overlay(image, detections['boxes'], mask)
                buffer = io.BytesIO()
                overlay.save(buffer, format='PNG')
                png = buffer.getvalue()
                with self._lock:
                    self.mask_png = png
                    self.mask_version = uuid4().hex
                    self.mask_latency_ms = latency_ms
                    self.detections = len(detections['boxes'])
                    self.vision_status = 'ready'
                self.log({
                    'step': 'Segment', 'detail': phrase,
                    'text_ms': round(encode_ms), 'segment_ms': round(segment_ms), 'boxes': self.detections,
                })
                started = time.perf_counter()
                timing = self._look(mask, frame.shape[1], frame.shape[0])
                self.log({'step': 'Head', 'detail': self.head_status, **timing})
            except Exception as exc:
                self.vision_status = f'error: {type(exc).__name__}: {exc}'

    def _look(self, mask, width, height):
        started = time.perf_counter()
        if self.robot is None:
            self.head_status = _NO_ROBOT_STATUS
            return {'head_start_ms': round((time.perf_counter() - started) * 1000)}
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            self.head_status = 'No object found, so the head stays put'
            return {'head_start_ms': round((time.perf_counter() - started) * 1000)}
        u = int(np.clip(round(float(xs.mean())), 1, width - 1))
        v = int(np.clip(round(float(ys.mean())), 1, height - 1))
        try:
            camera = getattr(self.robot.media_manager, 'camera', None)
            resolution = getattr(camera, 'resolution', None)
            if resolution:
                u = int(np.clip(round(u * resolution[0] / width), 1, resolution[0] - 1))
                v = int(np.clip(round(v * resolution[1] / height), 1, resolution[1] - 1))
            pose = self.robot.look_at_image(u, v, duration=0.8, perform_movement=False)
            before, _ = self.robot.get_current_joint_positions()
            before = np.asarray(before, dtype=np.float64)
            from reachy_mini.io.protocol import GotoTaskRequest
            from reachy_mini.utils.interpolation import InterpolationTechnique
            task = self.robot.client.send_task_request(GotoTaskRequest(
                head=np.asarray(pose, dtype=np.float64).flatten().tolist(),
                antennas=None, duration=0.8, method=InterpolationTechnique.MIN_JERK, body_yaw=0.0,
            ))
            finished = threading.Event()

            def wait():
                try:
                    self.robot.client.wait_for_task_completion(task, timeout=1.8)
                finally:
                    finished.set()

            threading.Thread(target=wait, name='demo-head-wait', daemon=True).start()
            start_ms = None
            while not finished.is_set():
                head, _ = self.robot.get_current_joint_positions()
                if start_ms is None and np.max(np.abs(np.asarray(head, dtype=np.float64) - before)) > 0.01:
                    start_ms = round((time.perf_counter() - started) * 1000)
                finished.wait(0.02)
            done_ms = round((time.perf_counter() - started) * 1000)
            self.head_status = f'Looking at pixel ({u}, {v})'
            return {'head_start_ms': done_ms if start_ms is None else start_ms, 'head_done_ms': done_ms}
        except Exception as exc:
            self.head_status = f'Look skipped: {type(exc).__name__}: {exc}'
            return {'head_start_ms': round((time.perf_counter() - started) * 1000)}

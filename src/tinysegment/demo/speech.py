"""Microphone gate and a Moonshine stream that revises one line at a time."""
import threading
import time
from queue import Empty, Queue

import numpy as np

from models.moonshine_tiny_streaming_en.baseline.loader import load_transcriber
from tinysegment.demo.focus import ROBOT_NAME, Focus


class Speech:
    def __init__(self, focus: Focus, on_object, weights_dir=None, on_log=None):
        self.focus = focus
        self._on_object = on_object
        self._on_log = on_log or (lambda _line: None)
        self.weights_dir = weights_dir
        self.level = 0.0
        self.speech = False
        self.status = 'connecting'
        self.error = ''
        self.source = 'default microphone'
        self.settings = {'rms_threshold': 0.02, 'silence_ms': 700, 'min_speech_ms': 350}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._transcriber = None

    def update(self, **changes):
        with self._lock:
            for key, value in changes.items():
                if key in self.settings and value is not None:
                    self.settings[key] = float(value)
            return dict(self.settings)

    def snapshot_settings(self):
        with self._lock:
            return dict(self.settings)

    def start(self):
        self._thread = threading.Thread(target=self._run, name='demo-speech', daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self._transcriber is not None:
            self._transcriber.close()

    def _run(self):
        try:
            import sounddevice as sd
            # The baseline loader boosts the word Reachy. This demo listens for Bob.
            self._transcriber = load_transcriber(weights_dir=self.weights_dir)
            self._transcriber.set_keyterms([ROBOT_NAME])
            device = _input_device()
            try:
                info = sd.query_devices(device, 'input') if device is not None else sd.query_devices(kind='input')
                rate = int(info['default_samplerate'])
                if device:
                    self.source = str(device)
            except Exception:
                device = None
                rate = int(sd.query_devices(kind='input')['default_samplerate'])
                self.source = 'default microphone'
            audio = Queue(maxsize=50)

            def capture(samples, frames, timing, status):
                del frames, timing
                if status.input_overflow:
                    return
                try:
                    audio.put_nowait(np.asarray(samples[:, 0], dtype=np.float32).copy())
                except Exception:
                    pass

            with sd.InputStream(device=device, samplerate=rate, channels=1, dtype='float32',
                                blocksize=max(1, rate // 10), callback=capture):
                self.status = 'live'
                self._gate(audio, rate)
        except Exception as exc:
            self.status = 'error'
            self.error = f'{type(exc).__name__}: {exc}'

    def _gate(self, audio, rate):
        stream = None
        speech_samples = 0
        silence_samples = 0
        open_utterance = False
        buffered = []
        while not self._stop.is_set():
            try:
                chunk = audio.get(timeout=0.1)
            except Empty:
                chunk = None
            settings = self.snapshot_settings()
            if chunk is None:
                continue
            rms = float(np.sqrt(np.mean(np.square(chunk)))) if chunk.size else 0.0
            self.level = rms
            loud = rms >= settings['rms_threshold']
            if loud:
                silence_samples = 0
                speech_samples += chunk.size
                if not open_utterance:
                    buffered.append(chunk)
                    if speech_samples < settings['min_speech_ms'] * rate / 1000:
                        continue
                    stream = self._open_stream()
                    open_utterance = stream is not None
                    if not open_utterance:
                        buffered.clear()
                        speech_samples = 0
                        continue
                    for earlier in buffered:
                        stream.add_audio(earlier.tolist(), rate)
                    buffered.clear()
                else:
                    stream.add_audio(chunk.tolist(), rate)
                self.speech = True
                continue
            if not open_utterance:
                speech_samples = 0
                buffered.clear()
                self.speech = False
                continue
            silence_samples += chunk.size
            stream.add_audio(chunk.tolist(), rate)
            if silence_samples >= settings['silence_ms'] * rate / 1000:
                self._close_stream(stream)
                stream = None
                open_utterance = False
                speech_samples = 0
                silence_samples = 0
                buffered.clear()
                self.speech = False

    def _open_stream(self):
        from moonshine_voice.transcriber import Error, LineCompleted, LineStarted, LineTextChanged

        stream = self._transcriber.create_stream(update_interval=0.2)
        finished = []

        def collect(event):
            if isinstance(event, Error):
                self.error = str(event.error)
                return
            if isinstance(event, (LineStarted, LineTextChanged, LineCompleted)):
                stream.live_text = event.line.text or ''
                self.focus.set_live(stream.live_text)
            if isinstance(event, LineCompleted) and event.line.text:
                finished.append(event.line.text)

        stream.add_listener(collect)
        stream.live_text = ''
        stream.finished_lines = finished
        stream.opened_at = time.perf_counter()
        stream.start()
        return stream

    def _close_stream(self, stream):
        opened = getattr(stream, 'opened_at', time.perf_counter())
        started = time.perf_counter()
        stream.stop()
        transcribe_ms = (time.perf_counter() - started) * 1000
        audio_s = max(0.0, started - opened)
        lines = getattr(stream, 'finished_lines', None) or []
        # A silent stream must never replay the previous command.
        text = (lines[-1] if lines else stream.live_text).strip()
        if not text:
            return
        self._on_log({
            'step': 'Speech', 'detail': text,
            'audio_s': round(audio_s, 1), 'speech_ms': round(transcribe_ms),
        })
        object_name = self.focus.finish(text)
        if object_name:
            self._on_object(object_name)


def _input_device():
    try:
        from reachy_mini.media.device_detection import get_audio_device
        return get_audio_device()
    except Exception:
        return None

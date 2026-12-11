"""Local page for the speech, vision, and Reachy demo."""
import json
import select
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from tinysegment.demo.app import Demo

STATIC = Path(__file__).resolve().parent / 'static'
HOST = '127.0.0.1'
PORT = 8766
_CLIENT_GONE = (ConnectionAbortedError, ConnectionResetError, BrokenPipeError, TimeoutError)


def make_server(demo, host=HOST, port=PORT):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send(self, status, body, content_type, headers=None):
            try:
                self.send_response(status)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)
            except _CLIENT_GONE:
                return

        def handle_error(self, request, client_address):
            if isinstance(sys.exception(), _CLIENT_GONE):
                return
            super().handle_error(request, client_address)

        def _json(self, status, payload):
            self._send(status, json.dumps(payload).encode(), 'application/json')

        def _stream_camera(self):
            self.connection.settimeout(10)
            try:
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                for jpeg in demo.camera.jpeg_frames():
                    if jpeg is None:
                        # A closed socket is readable even when the camera is idle.
                        if select.select([self.connection], [], [], 0)[0]:
                            return
                        continue
                    header = f'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n'
                    self.wfile.write(header.encode('ascii'))
                    self.wfile.write(jpeg)
                    self.wfile.write(b'\r\n')
                self.wfile.write(b'--frame--\r\n')
            except _CLIENT_GONE:
                return

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ('/', '/index.html'):
                self._send(200, (STATIC / 'index.html').read_bytes(), 'text/html; charset=utf-8')
                return
            if path == '/camera.jpg':
                payload = demo.camera.jpeg
                if not payload:
                    self._send(503, b'camera not ready', 'text/plain')
                    return
                self._send(200, payload, 'image/jpeg')
                return
            if path == '/camera.mjpg':
                self._stream_camera()
                return
            if path == '/mask.png':
                png, version, latency_ms = demo.mask_snapshot()
                if not png:
                    self._send(204, b'', 'image/png')
                    return
                self._send(200, png, 'image/png', {
                    'X-Mask-Version': version,
                    'X-Mask-Latency-Ms': str(latency_ms),
                })
                return
            if path == '/api/state':
                self._json(200, demo.state())
                return
            self._send(404, b'not found', 'text/plain')

        def do_POST(self):
            path = urlparse(self.path).path
            length = int(self.headers.get('Content-Length', '0'))
            try:
                body = json.loads(self.rfile.read(length).decode() or '{}')
            except json.JSONDecodeError as exc:
                self._json(400, {'error': str(exc)})
                return
            if path == '/api/settings':
                allowed = {key: body[key] for key in ('rms_threshold', 'silence_ms', 'min_speech_ms') if key in body}
                self._json(200, demo.speech.update(**allowed))
                return
            if path == '/api/transcripts/clear':
                demo.focus.clear_transcripts()
                self._json(200, {'ok': True})
                return
            self._send(404, b'not found', 'text/plain')

    return ThreadingHTTPServer((host, port), Handler)


def serve(*, host=HOST, port=PORT, camera=0, **model_options):
    demo = Demo(camera=camera, **model_options)
    with make_server(demo, host, port) as server:
        try:
            demo.start()
            print(f'TinySegment demo: http://{host}:{server.server_port}', flush=True)
            print('Say “Hey Bob”, “Hi Bob”, “Okay Bob”, or “Bob” followed by the object.', flush=True)
            server.serve_forever()
        except KeyboardInterrupt:
            print('\nstopping', flush=True)
        finally:
            demo.stop()

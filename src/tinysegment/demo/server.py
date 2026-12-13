"""Local page for the speech, vision, and Reachy demo."""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from tinysegment.demo.app import Demo
from tinysegment.pipeline import PIPELINE_VARIANTS

STATIC = Path(__file__).resolve().parent / 'static'
HOST = '127.0.0.1'
PORT = 8766
_CLIENT_GONE = (ConnectionAbortedError, ConnectionResetError, BrokenPipeError, TimeoutError)


def handler_for(demo):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send(self, status, body, content_type):
            try:
                self.send_response(status)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)
            except _CLIENT_GONE:
                # The page replaces the camera image before the previous JPEG finishes sending.
                return

        def handle_error(self, request, client_address):
            if isinstance(sys.exception(), _CLIENT_GONE):
                return
            super().handle_error(request, client_address)

        def _json(self, status, payload):
            self._send(status, json.dumps(payload).encode(), 'application/json')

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
            if path == '/mask.png':
                if not demo.mask_png:
                    self._send(204, b'', 'image/png')
                    return
                self._send(200, demo.mask_png, 'image/png')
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

    return Handler


def serve(*, host=HOST, port=PORT, camera=0, weights_dir=None, clip_variant=PIPELINE_VARIANTS['clip']):
    demo = Demo(camera=camera, weights_dir=weights_dir, clip_variant=clip_variant)
    server = ThreadingHTTPServer((host, port), handler_for(demo))
    print(f'TinySegment demo: http://{host}:{port}', flush=True)
    print('The page title is TinySegment. Say “hey Bob” to set the object.', flush=True)
    try:
        demo.start()
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nstopping', flush=True)
    finally:
        demo.stop()
        server.server_close()

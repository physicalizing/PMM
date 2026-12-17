#!/usr/bin/env python3
"""Serves demo/ with the cross-origin isolation headers onnxruntime-web needs for its threads (python -m http.server
sends none, and every network then runs on one thread):

    python demo/serve.py [port, default 8000]      ->  http://127.0.0.1:8000/

The CDN modules (three, mujoco, onnxruntime) come with CORS + CORP headers, which require-corp accepts."""

import functools
import http.server
import os
import sys


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.mjs': 'text/javascript', '.js': 'text/javascript',
                      '.wasm': 'application/wasm', '.onnx': 'application/octet-stream', '.gz': 'application/octet-stream'}  # fmt: skip

    def end_headers(self):
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        self.send_header('Cross-Origin-Resource-Policy', 'cross-origin')
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def log_message(self, fmt, *args):
        if self.command != 'GET' or not any(s in self.path for s in ('/data/', '/assets/')):
            super().log_message(fmt, *args)


class Server(http.server.ThreadingHTTPServer):
    # the default listen backlog (5) makes macOS reset connections when a page requests ~10 modules at once
    request_queue_size = 64
    daemon_threads = True


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    here = os.path.dirname(os.path.abspath(__file__))
    with Server(('127.0.0.1', port), functools.partial(Handler, directory=here)) as srv:
        print(f'serving {here} at http://127.0.0.1:{port}/ (COOP/COEP on)', flush=True)
        srv.serve_forever()

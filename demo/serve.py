#!/usr/bin/env python3
"""Serves demo/ with the cross-origin isolation headers onnxruntime-web needs for its threads (python -m http.server
sends none, and every network then runs on one thread):

    python demo/serve.py                                  ->  http://127.0.0.1:8000/
    python demo/serve.py --host 0.0.0.0 --port 8080       ->  every address of this machine

Browsers grant threads, WebGPU and the download cache to https and localhost only: from another machine, forward the
port (ssh -L 8000:127.0.0.1:8000 <server>) or put https in front; plain http works, slower.
The CDN modules (three, mujoco, onnxruntime) come with CORS + CORP headers, which require-corp accepts."""

import argparse
import functools
import http.server
import os


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.mjs': 'text/javascript', '.js': 'text/javascript',
                      '.wasm': 'application/wasm', '.onnx': 'application/octet-stream', '.gz': 'application/octet-stream'}  # fmt: skip

    def do_GET(self):
        if self.path.split('?')[0] == '/shared/local.json' and not os.path.exists(self.translate_path(self.path)):
            self.send_response(200)  # nothing downloaded (download.py writes this file)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', '2')
            self.end_headers()
            self.wfile.write(b'[]')
        else:
            super().do_GET()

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
    ap = argparse.ArgumentParser(description='Serve the web demo.')
    ap.add_argument('port_', nargs='?', type=int, metavar='port', help='same as --port')
    ap.add_argument('--host', default='127.0.0.1', help='address to listen on (0.0.0.0: every address of this machine)')
    ap.add_argument('--port', type=int, default=8000)
    a = ap.parse_args()
    port = a.port_ or a.port
    here = os.path.dirname(os.path.abspath(__file__))
    with Server((a.host, port), functools.partial(Handler, directory=here)) as srv:
        print(f'serving {here} at http://{a.host}:{port}/ (COOP/COEP on)', flush=True)
        srv.serve_forever()

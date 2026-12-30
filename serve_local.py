'''Serve the static converter on this computer only. No file upload endpoint.'''
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import argparse
from functools import partial

class StaticHandler(SimpleHTTPRequestHandler):
    extensions_map = dict(SimpleHTTPRequestHandler.extensions_map,
                          **{'.wasm': 'application/wasm', '.js': 'application/javascript',
                             '.mjs': 'application/javascript', '.whl': 'application/zip'})
    def list_directory(self, path):
        self.send_error(404)
        return None
    def end_headers(self):
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        self.send_header('X-Content-Type-Options', 'nosniff')
        super().end_headers()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SteelSpring localhost static converter')
    parser.add_argument('--port', type=int, default=8765)
    opts = parser.parse_args()
    root = Path(__file__).resolve().parent
    if not (root/'worker.js').is_file():
        raise SystemExit('Converter worker.js is missing. Build the runtime first.')
    h = partial(StaticHandler, directory=str(root))
    with ThreadingHTTPServer(('127.0.0.1', opts.port), h) as server:
        print(f'http://127.0.0.1:{server.server_port}/')
        try: server.serve_forever()
        except KeyboardInterrupt: pass

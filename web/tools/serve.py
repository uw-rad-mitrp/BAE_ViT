"""Local static server for the site.  Usage: python tools/serve.py [--port 8000] [--isolate]
--isolate adds COOP/COEP headers, which lets the WebAssembly backend use multiple threads."""
import argparse, functools, http.server, os

p = argparse.ArgumentParser(); p.add_argument('--port', type=int, default=8000); p.add_argument('--isolate', action='store_true')
p.add_argument('--dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'site'))
a = p.parse_args()

class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.mjs': 'text/javascript', '.wasm': 'application/wasm'}
    def end_headers(self):
        if a.isolate:
            self.send_header('Cross-Origin-Opener-Policy', 'same-origin'); self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        self.send_header('X-Content-Type-Options', 'nosniff'); super().end_headers()
    def log_message(self, *args): pass

print(f'http://127.0.0.1:{a.port}/  (cross-origin isolated: {a.isolate})', flush=True)
http.server.ThreadingHTTPServer(('127.0.0.1', a.port), functools.partial(Handler, directory=a.dir)).serve_forever()

"""Logging proxy: listens on :11435, forwards to Ollama :11434, saves each request body."""
import http.server, json, sys, time, urllib.request
from pathlib import Path
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
class H(http.server.BaseHTTPRequestHandler):
    def _fwd(self, method):
        n = int(self.headers.get("Content-Length", 0)); body = self.rfile.read(n) if n else None
        if body:
            (OUT / f"{time.time():.3f}{self.path.replace('/', '_')}.json").write_bytes(body)
        req = urllib.request.Request("http://localhost:11434" + self.path, data=body, method=method,
              headers={k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length")})
        with urllib.request.urlopen(req, timeout=1800) as r:
            self.send_response(r.status)
            for k, v in r.headers.items():
                if k.lower() not in ("transfer-encoding", "content-length", "connection"): self.send_header(k, v)
            self.send_header("Connection", "close"); self.end_headers()
            while chunk := r.read(1024):
                self.wfile.write(chunk); self.wfile.flush()
    def do_POST(self): self._fwd("POST")
    def do_GET(self): self._fwd("GET")
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer(("127.0.0.1", 11435), H).serve_forever()

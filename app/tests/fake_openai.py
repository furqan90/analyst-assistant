"""Stands in for OpenAI's embeddings endpoint, so OpenSearch can embed without an API key. Words shared between texts
make their vectors close, which is enough to test the plumbing. Not for real retrieval."""
import hashlib
import json
import math
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def embed(text: str, dims: int) -> list[float]:
    v = [0.0] * dims
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        v[int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "big") % dims] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def start(port: int = 0) -> ThreadingHTTPServer:
    """Listens on every interface, because the caller is the OpenSearch container. `server.texts` lists what it embedded."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
            server.texts.extend(texts)
            server.keys.add(self.headers["Authorization"])
            data = [{"object": "embedding", "index": i, "embedding": embed(t, body["dimensions"])} for i, t in enumerate(texts)]
            reply = json.dumps({"object": "list", "data": data}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    server.texts, server.keys = [], set()
    return server

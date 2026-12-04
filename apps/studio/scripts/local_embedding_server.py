#!/usr/bin/env python3
"""Minimal OpenAI-compatible /v1/embeddings server for RD-Agent when chat is DeepSeek.

Uses a deterministic hashing embedding so no external embedding API is required.
Not for production retrieval quality — only to unblock fin_factor loops.
"""

from __future__ import annotations

import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


DIM = 256
HOST = "127.0.0.1"
PORT = 8765


def embed_text(text: str, dim: int = DIM) -> list[float]:
    vec = [0.0] * dim
    tokens = text.lower().split()
    if not tokens:
        tokens = [text or " "]
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        for i in range(0, len(digest), 4):
            idx = int.from_bytes(digest[i : i + 4], "little") % dim
            sign = 1.0 if digest[i] % 2 == 0 else -1.0
            vec[idx] += sign
    # L2 normalize
    norm = sum(v * v for v in vec) ** 0.5 or 1.0
    return [v / norm for v in vec]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:  # quieter
        return

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in {"/", "/health"}:
            self._json(200, {"ok": True, "service": "local-embedding", "dim": DIM})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path not in {"/v1/embeddings", "/embeddings"}:
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            self._json(400, {"error": "invalid json"})
            return
        inp = data.get("input", "")
        if isinstance(inp, str):
            texts = [inp]
        elif isinstance(inp, list):
            texts = [str(x) for x in inp]
        else:
            texts = [str(inp)]
        model = data.get("model") or "local-hash-embedding"
        items = []
        for i, text in enumerate(texts):
            items.append({"object": "embedding", "index": i, "embedding": embed_text(text)})
        self._json(
            200,
            {
                "object": "list",
                "data": items,
                "model": model,
                "usage": {"prompt_tokens": sum(len(t.split()) for t in texts), "total_tokens": sum(len(t.split()) for t in texts)},
            },
        )


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"local embedding server on http://{HOST}:{PORT}/v1/embeddings dim={DIM}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

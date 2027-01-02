"""Standalone Wan video-generation worker (own container, GPU-sized limits).

The gateway container is deliberately tiny (0.4 CPU / 1 GB); a Diffusers
pipeline cannot run there. This worker reuses LocalVideoBackend behind a
minimal stdlib HTTP API and is called by the gateway's HTTP-mode backend:

  GET  /health    -> {"status": "ok", "model": ..., "deps": bool}
  POST /generate  -> {"video_base64": ..., "mime_type": "video/mp4", ...}
                     body: {"kind": "text_to_video"|"image_to_video",
                            "payload": {...}, "timeout_seconds": N}

Generate is synchronous and single-flight (backend lock); run one replica.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Allow `python3 scripts/wan_server.py` from the image workdir (/app):
# sys.path[0] is the script dir, not /app.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference.backends.local_video import LocalVideoBackend
from inference.errors import InferenceError

MODEL_ID = os.getenv("WAN_MODEL_ID", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
API_KEY = os.getenv("WAN_SERVER_API_KEY", "").strip()
MAX_REQUEST_BYTES = max(1, int(os.getenv("WAN_MAX_REQUEST_MIB", "64"))) * 1024 * 1024
WORKER_HOST = os.getenv("WAN_HOST", "0.0.0.0")
BACKEND = LocalVideoBackend(MODEL_ID)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:  # quiet; docker logs via stdout in main loop
        pass

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        if self.path != "/health":
            self._send(404, {"error": "not found"})
            return
        healthy = asyncio.run(BACKEND.health())
        self._send(
            200 if healthy else 503,
            {"status": "ok" if healthy else "unavailable", "model": MODEL_ID},
        )

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/generate":
            self._send(404, {"error": "not found"})
            return
        if API_KEY:
            supplied = (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
            if not hmac.compare_digest(supplied, API_KEY):
                self._send(401, {"error": "UNAUTHORIZED", "message": "invalid API key"})
                return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length < 0 or length > MAX_REQUEST_BYTES:
                self._send(413, {"error": "REQUEST_TOO_LARGE", "message": "request too large"})
                return
            req = json.loads(self.rfile.read(length) or b"{}")
            result = asyncio.run(
                BACKEND.generate(
                    kind=str(req.get("kind") or "text_to_video"),
                    model=str(req.get("model") or MODEL_ID),
                    payload=req.get("payload") or {},
                    timeout_seconds=float(req.get("timeout_seconds") or 1800),
                )
            )
            self._send(200, result)
        except InferenceError as exc:
            self._send(
                getattr(exc, "status_code", 502) or 502, {"error": exc.code, "message": str(exc)}
            )
        except Exception as exc:  # noqa: BLE001 - worker boundary
            self._send(502, {"error": "PROVIDER_ERROR", "message": str(exc)[:300]})


def main() -> None:
    port = int(os.getenv("WAN_PORT", "8080"))
    server = ThreadingHTTPServer((WORKER_HOST, port), Handler)
    print(f"wan-server listening on :{port} model={MODEL_ID}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

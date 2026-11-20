#!/usr/bin/env python3
"""Local demo server (standard library only; numpy/opencv/torch come from the project venv).

    python demo/server.py [--port 8790] [--mode live|cache]

DEMO ONLY - numbers shown here are not report results.
"""
import argparse
import json
import mimetypes
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import core

HERE = Path(__file__).resolve().parent
STATE = {"default_mode": "live"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/config":
            return self.send(200, {"images": core.list_images(), "directions": list(core.DIRECTIONS),
                                   "models": [{k: m[k] for k in ("id", "label", "available")} for m in core.MODELS.config],
                                   "cache_magnitudes": list(core.CACHE_MAGNITUDES), "cache_mb": round(core.cache_size_mb(), 1),
                                   "default_mode": STATE["default_mode"], "disclaimer": core.DISCLAIMER})
        if self.path.startswith("/api/source/"):
            _, _, _, which, name = self.path.split("/", 4)
            if which in ("A", "B"):
                import cv2
                image = core.load_rgb(name, which)
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                return self.send(200, buf.tobytes(), "image/jpeg")
        self.send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/predict":
            return self.send(404, {"error": "not found"})
        try:
            params = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            started = time.perf_counter()
            result = core.respond(params)
            result["request_seconds"] = round(time.perf_counter() - started, 3)
            self.send(200, result)
        except Exception as exc:  # shown in the page instead of a stack trace
            self.send(400, {"error": f"{type(exc).__name__}: {exc}"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--mode", choices=("live", "cache"), default="live", help="initial mode of the page")
    args = parser.parse_args()
    STATE["default_mode"] = args.mode
    print(f"Demo at http://127.0.0.1:{args.port}  (initial mode: {args.mode})  - {core.DISCLAIMER}")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

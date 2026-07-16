from __future__ import annotations

import argparse
import json
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .desktop import DesktopController


def json_bytes(payload: dict[str, Any], status: int = 200) -> tuple[int, bytes]:
    return status, json.dumps(payload, ensure_ascii=False).encode("utf-8")


class RuntimeHandler(BaseHTTPRequestHandler):
    controller: DesktopController

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send(200, {"status": "ok"})

    def do_GET(self) -> None:  # noqa: N802
        try:
            if self.path == "/health":
                size = self.controller.size()
                self._send(
                    200,
                    {
                        "status": "ok",
                        "runtime": "auraid2_gui_runtime",
                        "dry_run": self.controller.dry_run,
                        "screen": {"width": size.width, "height": size.height},
                    },
                )
                return
            self._send(404, {"status": "error", "error": f"Unknown endpoint: {self.path}"})
        except Exception as exc:
            self._send(500, {"status": "error", "error": str(exc), "traceback": traceback.format_exc()})

    def do_POST(self) -> None:  # noqa: N802
        try:
            data = self._read_json()
            if self.path == "/screenshot":
                self._send(200, self.controller.screenshot_payload(crops=data.get("crops")))
                return
            if self.path == "/action":
                self._send(200, self.controller.execute_action(data))
                return
            if self.path == "/actions":
                results = [self.controller.execute_action(action) for action in data.get("actions", [])]
                self._send(200, {"status": "ok", "results": results})
                return
            if self.path == "/window":
                size = self.controller.size()
                self._send(200, {"status": "ok", "screen": {"width": size.width, "height": size.height}})
                return
            self._send(404, {"status": "error", "error": f"Unknown endpoint: {self.path}"})
        except Exception as exc:
            self._send(500, {"status": "error", "error": str(exc), "traceback": traceback.format_exc()})

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[auraid2-gui-runtime] {self.address_string()} - {fmt % args}")


def make_server(host: str, port: int, dry_run: bool | None = None) -> ThreadingHTTPServer:
    handler = RuntimeHandler
    handler.controller = DesktopController(dry_run=dry_run)
    return ThreadingHTTPServer((host, port), handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="AuraID2 deterministic GUI runtime")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--dry-run", action="store_true", help="Do not touch the real desktop")
    args = parser.parse_args()

    server = make_server(args.host, args.port, dry_run=args.dry_run)
    print(f"AuraID2 GUI Runtime listening on http://{args.host}:{args.port} dry_run={args.dry_run}")
    server.serve_forever()


if __name__ == "__main__":
    main()

"""HTTP server & router for Project Hula Mission Control, Queue, and Model X-Ray."""

from __future__ import annotations

import argparse
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from shared.dashboard.queue_api import PueueRunner, get_queue_log, get_queue_status, perform_queue_action
from shared.dashboard.runs_api import (
    list_inspections,
    list_runs,
    load_inspection_report,
    load_run_payload,
)
from shared.dashboard.system_api import get_system_status

STATIC_DIR = Path(__file__).resolve().parent / "static"


def make_handler(
    runs_dir: Path,
    *,
    pueue_runner: PueueRunner | None = None,
):
    from shared.dashboard.research_api import ResearchAPI

    research = ResearchAPI(runs_dir)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self._send_bytes(body, "application/json; charset=utf-8", status=status)

        def _serve_static(self, rel_path: str) -> None:
            root = STATIC_DIR.resolve()
            target = (root / rel_path).resolve()
            if root not in target.parents or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            mime, _ = mimetypes.guess_type(str(target))
            ctype = f"{mime or 'application/octet-stream'}; charset=utf-8" if (mime or "").startswith("text/") or mime in ("application/javascript", "application/json") else (mime or "application/octet-stream")
            self._send_bytes(target.read_bytes(), ctype)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/research", "/research/"):
                self._serve_static("research.html")
                return
            if path.startswith("/api/research"):
                try:
                    params = parse_qs(parsed.query, max_num_fields=24)
                    if any(len(v) != 1 or len(v[0]) > 256 for v in params.values()):
                        raise ValueError("Invalid query")
                    self._send_json(research.get(path, {k: v[0] for k, v in params.items()}))
                except (ValueError, IndexError, TypeError, KeyError, OSError):
                    self._send_json({"error": "Invalid selection or damaged capture. Reset filters or regenerate the capture."}, 400)
                return

            if path in ("/", "/index.html", "/queue", "/queue/"):
                self._serve_static("index.html")
                return
            if path in ("/xray", "/xray/"):
                self._serve_static("xray.html")
                return
            if path.startswith("/static/"):
                self._serve_static(unquote(path[len("/static/") :]))
                return

            if path == "/api/system":
                self._send_json(get_system_status(runs_dir))
                return

            if path == "/api/queue":
                self._send_json(get_queue_status(runs_dir, pueue_runner=pueue_runner))
                return

            if path.startswith("/api/queue/") and path.endswith("/log"):
                mid = path[len("/api/queue/") : -len("/log")]
                if not mid.isdigit():
                    self._send_json({"ok": False, "error": "Invalid task id"}, status=400)
                    return
                qs = parse_qs(parsed.query)
                try:
                    tail = max(1, min(5000, int(qs.get("tail", ["250"])[0])))
                except ValueError:
                    tail = 250
                res = get_queue_log(int(mid), tail=tail, pueue_runner=pueue_runner)
                self._send_json(res, status=200 if res.get("ok") else 404)
                return

            if path == "/api/runs":
                self._send_json(list_runs(runs_dir))
                return

            if path.startswith("/api/run/"):
                run_name = unquote(path[len("/api/run/") :])
                payload = load_run_payload(runs_dir, run_name)
                if payload is None:
                    self._send_json({"error": "not found"}, status=404)
                else:
                    self._send_json(payload)
                return

            if path == "/api/inspections":
                self._send_json(list_inspections(runs_dir))
                return

            if path.startswith("/api/inspection/"):
                rep_id = unquote(path[len("/api/inspection/") :])
                rep = load_inspection_report(runs_dir, rep_id)
                if rep is None:
                    self._send_json({"error": "not found"}, status=404)
                else:
                    self._send_json(rep)
                return

            if path.startswith("/xray/view/"):
                from shared.inspection.html_export import XRAY_HTML_TEMPLATE

                rep_id = unquote(path[len("/xray/view/") :])
                rep = load_inspection_report(runs_dir, rep_id)
                if rep is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                payload = json.dumps(rep, allow_nan=False).replace("</", "<\\/")
                body = XRAY_HTML_TEMPLATE.replace("__REPORT_JSON__", payload).encode("utf-8")
                self._send_bytes(body, "text/html; charset=utf-8")
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if not path.startswith("/api/queue/"):
                self._send_json({"ok": False, "error": "Not found"}, status=404)
                return

            # CSRF protection: require explicit custom header (blocks cross-site form submits)
            if self.headers.get("X-Hula-Action") != "1":
                self._send_json({"ok": False, "error": "Missing X-Hula-Action: 1 header"}, status=403)
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            raw_body = self.rfile.read(min(length, 65536)) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8")) if raw_body.strip() else {}
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
            except Exception as exc:
                self._send_json({"ok": False, "error": f"Invalid JSON body: {exc}"}, status=400)
                return

            action = path[len("/api/queue/") :].strip("/")
            status_code, resp = perform_queue_action(action, body, pueue_runner=pueue_runner)
            self._send_json(resp, status=status_code)

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Project Hula Mission Control & Queue Dashboard")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args(argv)

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runs_dir))
    print(f"Project Hula Dashboard listening on http://{args.host}:{args.port} (watching {runs_dir.resolve()})")
    print(f"SSH tunnel from Mac: ssh -N -L {args.port}:{args.host}:{args.port} popos")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

"""Zero-dependency HTTP + MCP-compatible observability sidecar for GymTS-Interact RCA tasks.

Serves read-only topology, metrics slices, and logs while writing an immutable
query audit log to /var/log/rca/queries.jsonl for verifier inspection.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pandas as pd


class RCAStore:
    def __init__(self, data_dir: Path, audit_log: Path) -> None:
        self.metrics_df = pd.read_parquet(data_dir / "metrics.parquet")
        self.topology = json.loads((data_dir / "topology.json").read_text(encoding="utf-8"))
        logs_path = data_dir / "logs.json"
        self.logs = json.loads(logs_path.read_text(encoding="utf-8")) if logs_path.is_file() else []
        self.audit_log = audit_log
        self.audit_log.parent.mkdir(parents=True, exist_ok=True)

    def _log(self, tool: str, params: dict[str, Any]) -> None:
        with self.audit_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"tool": tool, "params": params}, ensure_ascii=False) + "\n")

    def get_topology(self) -> dict[str, Any]:
        self._log("get_topology", {})
        return self.topology

    def query_metrics(self, service: str, start: int = 0, end: int = 100000) -> list[dict[str, Any]]:
        self._log("query_metrics", {"service": service, "start": start, "end": end})
        sub = self.metrics_df[
            (self.metrics_df["series_id"] == service)
            & (self.metrics_df["step_idx"] >= start)
            & (self.metrics_df["step_idx"] < end)
        ]
        out = sub.copy()
        if "timestamp" in out.columns:
            out["timestamp"] = out["timestamp"].astype(str)
        return out.to_dict(orient="records")

    def query_logs(self, service: str | None = None, start: int = 0, end: int = 100000) -> list[dict[str, Any]]:
        self._log("query_logs", {"service": service, "start": start, "end": end})
        return [
            row
            for row in self.logs
            if (service is None or row.get("service") == service)
            and start <= int(row.get("step_idx", 0)) < end
        ]


def make_handler(store: RCAStore):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path == "/health":
                self._send_json(200, {"status": "ok"})
            elif parsed.path == "/topology":
                self._send_json(200, store.get_topology())
            elif parsed.path == "/metrics":
                svc = qs.get("service", [""])[0]
                start = int(qs.get("start", [0])[0])
                end = int(qs.get("end", [100000])[0])
                self._send_json(200, {"rows": store.query_metrics(svc, start, end)})
            elif parsed.path == "/logs":
                svc = qs.get("service", [None])[0]
                start = int(qs.get("start", [0])[0])
                end = int(qs.get("end", [100000])[0])
                self._send_json(200, {"logs": store.query_logs(svc, start, end)})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/mcp":
                self._send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            req_id = req.get("id")
            method = req.get("method")
            params = req.get("params") or {}
            if method == "tools/list":
                result = {
                    "tools": [
                        {"name": "get_topology", "description": "Get service dependency graph."},
                        {"name": "query_metrics", "description": "Query time-series metrics for a service."},
                        {"name": "query_logs", "description": "Query incident logs for a service and step range."},
                    ]
                }
            elif method == "tools/call":
                name = params.get("name")
                args = params.get("arguments") or {}
                if name == "get_topology":
                    data = store.get_topology()
                elif name == "query_metrics":
                    data = store.query_metrics(args["service"], int(args.get("start", 0)), int(args.get("end", 100000)))
                elif name == "query_logs":
                    data = store.query_logs(args.get("service"), int(args.get("start", 0)), int(args.get("end", 100000)))
                else:
                    self._send_json(400, {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "unknown tool"}})
                    return
                result = {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}]}
            else:
                result = {"protocolVersion": "2025-03-26", "serverInfo": {"name": "gymts-rca", "version": "0.1.0"}}
            self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "result": result})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--audit-log", type=Path, default=Path("/var/log/rca/queries.jsonl"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    store = RCAStore(args.data_dir, args.audit_log)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    server.serve_forever()


if __name__ == "__main__":
    main()

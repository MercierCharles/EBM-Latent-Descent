"""Live auto-rebuilding HTTP server for `docs/dashboard.html` (port 8765).

Checks mtimes of `runs/*/metrics.json`, `.memory/EXPERIMENTS.md`, and `.git/logs/HEAD`
on every request (takes <2 ms). Whenever a new run finishes or a commit lands, rebuilds
`docs/dashboard.html` on the fly before serving with `Cache-Control: no-store` so a
simple browser F5 always shows the exact latest scores, latencies, and commits!
"""

from __future__ import annotations

import argparse
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_dashboard  # noqa: E402

_BUILD_LOCK = threading.Lock()
_LAST_SIG: tuple[int, float] = (-1, -1.0)


def _workspace_signature() -> tuple[int, float]:
    """Return `(file_count, max_mtime)` across runs, lab notebook, and git HEAD."""
    paths: list[Path] = [
        ROOT / ".memory" / "EXPERIMENTS.md",
        ROOT / ".git" / "logs" / "HEAD",
        ROOT / "scripts" / "dashboard_template.html",
    ]
    runs_dir = ROOT / "runs"
    if runs_dir.exists():
        paths.extend(runs_dir.glob("*/metrics.json"))
    mtimes = [p.stat().st_mtime for p in paths if p.exists()]
    return (len(mtimes), max(mtimes) if mtimes else 0.0)


def ensure_fresh_dashboard() -> None:
    global _LAST_SIG
    sig = _workspace_signature()
    if sig == _LAST_SIG and build_dashboard.OUT_HTML.exists():
        return
    with _BUILD_LOCK:
        sig = _workspace_signature()
        if sig != _LAST_SIG or not build_dashboard.OUT_HTML.exists():
            build_dashboard.main()
            _LAST_SIG = sig


class LiveDashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, directory=str(ROOT / "docs"), **kwargs)  # type: ignore[arg-type]

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        super().end_headers()

    def do_GET(self) -> None:
        if self.path in ("/", "/dashboard.html") or self.path.startswith("/dashboard.html?"):
            ensure_fresh_dashboard()
            if self.path == "/":
                self.path = "/dashboard.html"
        super().do_GET()

    def log_message(self, format: str, *args: object) -> None:
        return  # keep daemon logs quiet


def main() -> None:
    parser = argparse.ArgumentParser(description="Live auto-rebuilding Research Dashboard Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    ensure_fresh_dashboard()
    srv = ThreadingHTTPServer((args.host, args.port), LiveDashboardHandler)
    print(f"Live dashboard serving on http://{args.host}:{args.port}/dashboard.html", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

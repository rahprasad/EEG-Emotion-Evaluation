#!/usr/bin/env python
"""Serve the report UI on localhost.

  python scripts/serve_ui.py            # http://127.0.0.1:4173
  python scripts/serve_ui.py --port 8000

A plain static server with two additions: responses are never cached, so a
re-export shows up on reload, and the security headers a static host should
send are set here too. The page also carries its CSP in a meta tag, so it
keeps that policy on hosts where headers cannot be configured.
"""
from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UI_DIR = Path(__file__).resolve().parents[1] / "ui"

HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


class ReportHandler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        for name, value in HEADERS.items():
            self.send_header(name, value)
        super().end_headers()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=4173)
    args = ap.parse_args()
    if not (UI_DIR / "data" / "report.json").exists():
        print("ui/data/report.json is missing. Run: python scripts/export_ui.py")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(ReportHandler, directory=str(UI_DIR)))
    print(f"Report UI at http://127.0.0.1:{args.port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

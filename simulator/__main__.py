"""python -m simulator [--host 127.0.0.1] [--port 8765] [--results results] [--no-browser]"""
from __future__ import annotations

import argparse
import threading
import webbrowser
from pathlib import Path

import uvicorn

from .server import create_app


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator", description="Maintenance Twin: interactive simulator")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--results", default="results", help="folder with the saved runs (default: results)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    a = ap.parse_args(argv)
    url = f"http://{a.host}:{a.port}/"
    print(f"Maintenance Twin: {url}  (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(create_app(Path(a.results)), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()

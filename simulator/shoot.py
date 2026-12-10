"""Screenshots of the simulator in headless Edge (or Chrome), for checking the layout without a person at the screen.

python -m simulator.shoot --out <dir> [--url-set smoke|full] [--url name=query ...] [--size 1920,1080] [--wait-batch]

--wait-batch: shots in batch mode start a 100-episode batch at load (run=1&n=100); the browser is then driven over
the DevTools protocol and the screenshot waits, in real time, until the batch reports done (--batch-timeout, default 60 s).

Starts the server on a spare port (no browser), opens each URL in a fresh headless browser profile with
software WebGL (SwiftShader), and writes <dir>/<name>.png.
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

BROWSERS = [
    Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
    Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe"),
    Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
    Path("C:/Program Files (x86)/Google/Chrome/Application/chrome.exe"),
]

SMOKE = {
    "scene1_dark_en": "preset=scene1&theme=dark&lang=en&t=37.6&autoplay=0",
    "scene1_light_ko": "preset=scene1&theme=light&lang=ko&t=37.6&autoplay=0",
    "e9_dark_en": "preset=e9&theme=dark&lang=en&t=50&autoplay=0",
}


def full_set(results: Path) -> dict[str, str]:
    from .presets import PRESETS
    shots = {f"{p['id']}_dark_en": f"preset={p['id']}&theme=dark&lang=en&t=37.6&autoplay=0" for p in PRESETS}
    shots.update({f"{p}_light_ko": f"preset={p}&theme=light&lang=ko&t=37.6&autoplay=0" for p in ("scene1", "scene2", "scene3")})
    return shots


def browser() -> Path:
    for p in BROWSERS:
        if p.exists():
            return p
    for name in ("msedge", "chrome", "chromium"):
        if found := shutil.which(name):
            return Path(found)
    raise SystemExit("No Edge or Chrome found for headless screenshots.")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(url: str, timeout: float = 90.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url + "api/presets", timeout=5) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise SystemExit(f"The simulator server did not come up at {url}")


def shoot(exe: Path, url: str, png: Path, size: str, budget_ms: int, log: bool = False) -> list[str]:
    """Screenshot url into png. With log, returns the page's console lines (errors and messages)."""
    with tempfile.TemporaryDirectory(prefix="drl4im-shot-") as profile:
        cmd = [str(exe), "--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
               "--hide-scrollbars", "--no-first-run", "--disable-extensions", "--mute-audio",
               f"--user-data-dir={profile}", f"--window-size={size}", f"--virtual-time-budget={budget_ms}",
               f"--screenshot={png}", url]
        if log:
            cmd[1:1] = ["--enable-logging=stderr", "--log-level=0"]
        r = subprocess.run(cmd, check=False, timeout=max(120, budget_ms // 1000 + 90), stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE if log else subprocess.DEVNULL, text=True, errors="replace")
    if not log:
        return []
    return [ln for ln in (r.stderr or "").splitlines() if "CONSOLE" in ln or "Uncaught" in ln]


def shoot_when(exe: Path, url: str, png: Path, size: str, ready_js: str, timeout: float = 60.0) -> bool:
    """Open url in headless Edge over the DevTools protocol, wait until ready_js is true (real time), screenshot.
    Returns whether the condition was met (the screenshot is taken either way)."""
    from websockets.sync.client import connect
    w, h = (int(x) for x in size.split(","))
    port = free_port()
    with tempfile.TemporaryDirectory(prefix="drl4im-shot-") as profile:
        proc = subprocess.Popen([str(exe), "--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                 "--hide-scrollbars", "--no-first-run", "--disable-extensions", "--mute-audio",
                                 f"--user-data-dir={profile}", f"--window-size={w},{h}", f"--remote-debugging-port={port}",
                                 "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            pages = None
            for _ in range(100):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                        pages = [p for p in json.load(r) if p.get("type") == "page"]
                    if pages:
                        break
                except OSError:
                    pass
                time.sleep(0.2)
            if not pages:
                raise SystemExit("The headless browser did not open a page for the DevTools protocol.")
            with connect(pages[0]["webSocketDebuggerUrl"], max_size=None, open_timeout=20) as ws:
                seq = iter(range(1, 1_000_000))

                def call(method, **params):
                    i = next(seq)
                    ws.send(json.dumps({"id": i, "method": method, "params": params}))
                    while True:
                        m = json.loads(ws.recv(timeout=30))
                        if m.get("id") == i:
                            return m.get("result", {})

                call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
                call("Page.navigate", url=url)
                t0, ok = time.time(), False
                while time.time() - t0 < timeout:
                    r = call("Runtime.evaluate", expression=ready_js, returnByValue=True)
                    if r.get("result", {}).get("value") is True:
                        ok = True
                        break
                    time.sleep(0.5)
                time.sleep(1.5)                      # let the charts draw the last update
                shot = call("Page.captureScreenshot", format="png")
                png.write_bytes(base64.b64decode(shot["data"]))
                return ok
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


BATCH_DONE_JS = "!!document.querySelector('[data-batch=\"done\"], [data-batch=\"error\"]')"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.shoot")
    ap.add_argument("--out", required=True, help="folder for the PNG files")
    ap.add_argument("--url-set", choices=("smoke", "full", "none"), default="smoke")
    ap.add_argument("--url", action="append", default=[], metavar="NAME=QUERY", help="an extra shot, e.g. e13=preset=e13")
    ap.add_argument("--size", default="1920,1080")
    ap.add_argument("--budget", type=int, default=15000, help="virtual time budget per page in ms")
    ap.add_argument("--results", default="results")
    ap.add_argument("--log", action="store_true", help="print the page's console messages")
    ap.add_argument("--wait-batch", action="store_true", help="run a 100-episode batch in batch-mode shots before the screenshot")
    ap.add_argument("--batch-timeout", type=float, default=60.0, help="seconds to wait for a batch (n=1000 needs about 120)")
    a = ap.parse_args(argv)

    shots = {"smoke": SMOKE, "full": full_set(Path(a.results)), "none": {}}[a.url_set].copy()
    for item in a.url:
        name, _, query = item.partition("=")
        shots[name] = query
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    exe = browser()
    port = free_port()
    base = f"http://127.0.0.1:{port}/"
    server = subprocess.Popen([sys.executable, "-m", "simulator", "--no-browser", "--port", str(port), "--results", a.results],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_ready(base)
        for name, query in shots.items():
            png = (out / f"{name}.png").resolve()
            png.unlink(missing_ok=True)
            t0 = time.time()
            if a.wait_batch and "mode=batch" in query:
                query += "".join(x for x in ("&run=1", "&n=100") if x[1:].split("=")[0] + "=" not in query)
                done = shoot_when(exe, f"{base}?{query}", png, a.size, BATCH_DONE_JS, timeout=a.batch_timeout)
                lines = [] if done else ["(the batch did not finish within 60 s)"]
            else:
                lines = shoot(exe, f"{base}?{query}", png, a.size, a.budget, a.log)
            status = "ok " if png.exists() else "MISSING"
            print(f"{status} {png}  ({time.time() - t0:.0f} s)", flush=True)
            for ln in lines:
                print(f"    console: {ln[-400:]}", flush=True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()

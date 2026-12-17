"""Capture the three presentation screenshots from the running app over Chrome DevTools.

Usage: python scripts/capture_screenshots.py            (starts Streamlit on port 8517 itself)
       python scripts/capture_screenshots.py --url http://localhost:8501
Requires Google Chrome. 1280 CSS pixels wide at device scale 1.25 -> 1600 px wide PNG, as tall as the page.
--slides keeps a fixed 16:9 frame (1600x900) for half-slide images.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websocket

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "screenshots"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PORT_DEVTOOLS = 9341
W, H, SCALE = 1280, 720, 1.25
# --slides: a smaller viewport at a higher scale, so text is ~1.33x larger in the same 1600x900 image
SLIDE_W, SLIDE_H, SLIDE_SCALE = 960, 540, 1600 / 960


class Page:
    def __init__(self, ws):
        self.ws, self.n = ws, 0

    def call(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.n:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def js(self, expr):
        r = self.call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(f"JS error: {r['exceptionDetails']}")
        return r.get("result", {}).get("value")

    def wait_for(self, expr, timeout=30):
        end = time.time() + timeout
        while time.time() < end:
            if self.js(expr):
                return
            time.sleep(0.25)
        raise TimeoutError(expr)

    def settle(self):
        # Streamlit shows a running indicator in the app's root while a script run is in progress.
        self.wait_for("!document.querySelector('[data-testid=\"stStatusWidget\"] button, .stSpinner')", 30)
        time.sleep(1.5)

    def click_button(self, text):
        ok = self.js(
            f"(() => {{ const b = [...document.querySelectorAll('button')].find(b => b.innerText.trim() === {json.dumps(text)});"
            " if (!b) return false; b.click(); return true; })()"
        )
        if not ok:
            raise RuntimeError(f"button not found: {text}")

    def shot(self, path: Path, full_page: bool = False):
        if full_page:
            h = self.js("Math.ceil(document.querySelector('.stMainBlockContainer').getBoundingClientRect().bottom) + 8")
            self.call("Emulation.setDeviceMetricsOverride", width=W, height=max(H, int(h)), deviceScaleFactor=SCALE,
                      mobile=False)
            time.sleep(1.0)
        overflow = self.js(
            "(() => { const m = document.querySelector('section.stMain, [data-testid=\"stMain\"]');"
            " return m ? m.scrollHeight - m.clientHeight : 0; })()"
        )
        data = self.call("Page.captureScreenshot", format="png")["data"]
        path.write_bytes(base64.b64decode(data))
        if full_page:
            self.call("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=SCALE, mobile=False)
        print(f"saved {path.relative_to(ROOT)} (main overflow {overflow}px)")
        return overflow


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="")
    ap.add_argument("--slides", action="store_true", help="half-slide versions in screenshots/slides/")
    args = ap.parse_args()
    out = OUT / "slides" if args.slides else OUT
    out.mkdir(parents=True, exist_ok=True)

    app = None
    url = args.url
    if not url:
        url = "http://localhost:8517"
        app = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", "8517", "--server.headless", "true"],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for _ in range(120):
            try:
                urllib.request.urlopen(url + "/_stcore/health", timeout=1)
                break
            except Exception:
                time.sleep(0.5)

    profile = tempfile.mkdtemp(prefix="bts-chrome-")
    chrome = subprocess.Popen(
        [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--remote-debugging-port={PORT_DEVTOOLS}",
         f"--remote-allow-origins=http://127.0.0.1:{PORT_DEVTOOLS}", f"--user-data-dir={profile}",
         "--force-color-profile=srgb", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    overflow = {}
    try:
        for _ in range(100):
            try:
                targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT_DEVTOOLS}/json"))
                target = next(t for t in targets if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.2)
        page = Page(websocket.create_connection(target["webSocketDebuggerUrl"], timeout=60))
        page.call("Page.enable")
        if args.slides:
            page.call("Emulation.setDeviceMetricsOverride", width=SLIDE_W, height=SLIDE_H, deviceScaleFactor=SLIDE_SCALE,
                      mobile=False)
            q = "slide=1&capture=1"
        else:
            page.call("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=SCALE, mobile=False)
            q = "capture=1"

        page.call("Page.navigate", url=f"{url}/?view=evaluation&{q}")
        page.wait_for("document.querySelector('table.bts') !== null")
        page.settle()
        overflow["05"] = page.shot(out / "05_model_evaluation.png", full_page=not args.slides)

        page.call("Page.navigate", url=f"{url}/?view=simulator&{q}")
        page.wait_for("document.querySelector('.bts-tiles') !== null")
        page.settle()
        if not args.slides:
            page.click_button("Reset")
            page.settle()
        overflow["06"] = page.shot(out / "06_simulator_default.png", full_page=not args.slides)

        if args.slides:
            page.call("Page.navigate", url=f"{url}/?view=results&{q}")
            page.wait_for("[...document.querySelectorAll('button')].some(b => b.innerText.trim() === 'Compare plans')")
            page.settle()
        page.click_button("Compare plans")
        page.wait_for("document.querySelector('.bts-svg') !== null && document.querySelector('table.bts') !== null")
        page.settle()
        overflow["07"] = page.shot(out / "07_scenario_results.png", full_page=not args.slides)
    finally:
        chrome.terminate()
        if app:
            app.terminate()
        shutil.rmtree(profile, ignore_errors=True)
    bad = {k: v for k, v in overflow.items() if v > 2}
    if bad:
        print(f"WARNING: content overflows the viewport in {bad}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

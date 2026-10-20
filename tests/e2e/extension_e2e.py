"""
Run (needs: pip install playwright && python -m playwright install chromium; local server on :8000):
    python tests/e2e/extension_e2e.py .

End-to-end check of the extension against the real local server.
Uses a COPY of the extension whose manifest also allows the test page origin
(granting a site permission needs a human click). Product files are untouched.
"""
Run (needs: pip install playwright && python -m playwright install chromium; local server on :8000):
    python tests/e2e/extension_e2e.py .

import json
import shutil
import sys
import tempfile
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO = Path(sys.argv[1])
PAGE_PORT = 8765
ORIGIN = f"http://127.0.0.1:{PAGE_PORT}"

work = Path(tempfile.mkdtemp())
ext = work / "ext"
shutil.copytree(REPO / "extension", ext, ignore=shutil.ignore_patterns("tests"))
manifest = json.loads((ext / "manifest.json").read_text(encoding="utf-8"))
manifest["host_permissions"].append(f"{ORIGIN}/*")
(ext / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

site = work / "site"
site.mkdir()
(site / "index.html").write_text("""<!doctype html><meta charset=utf-8>
<textarea id=chat style="width:400px;height:80px"></textarea>
<div id=ce contenteditable=true style="width:400px;height:40px;border:1px solid #ccc"></div>
<input id=pw type=password>""", encoding="utf-8")
server = ThreadingHTTPServer(("127.0.0.1", PAGE_PORT), partial(SimpleHTTPRequestHandler, directory=str(site)))
threading.Thread(target=server.serve_forever, daemon=True).start()

results = []
def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

with sync_playwright() as p:
    ctx = p.chromium.launch_persistent_context(
        str(work / "profile"), channel="chromium", headless=True,
        args=[f"--disable-extensions-except={ext}", f"--load-extension={ext}"])
    sw = ctx.service_workers[0] if ctx.service_workers else ctx.wait_for_event("serviceworker")
    sw.evaluate("""async (origin) => chrome.scripting.registerContentScripts([{
        id: 'e2e', matches: [origin + '/*'], js: ['lib/risk-view.js', 'content.js'], runAt: 'document_idle'}])""", ORIGIN)

    page = ctx.new_page()
    page.goto(f"{ORIGIN}/index.html")
    hosts = "() => [...document.documentElement.children].filter(e => e.tagName === 'DIV' && e.style.position === 'fixed').length"

    page.fill("#chat", "i am going to kill myself tonight")
    page.locator("#chat").dispatch_event("input")
    page.wait_for_timeout(1800)
    outline = page.eval_on_selector("#chat", "e => getComputedStyle(e).outlineColor")
    check("HIGH self-harm text gets rose outline", outline == "rgb(190, 18, 60)", outline)
    check("badge shown", page.evaluate(hosts) == 1)

    page.fill("#chat", "had coffee and went for a walk after class")
    page.locator("#chat").dispatch_event("input")
    page.wait_for_timeout(1800)
    style = page.eval_on_selector("#chat", "e => e.style.outline")
    check("LOW text: no coloured outline (never green)", style in ("", "none"), repr(style))

    page.fill("#chat", "")
    page.locator("#chat").dispatch_event("input")
    page.wait_for_timeout(1200)
    check("cleared text removes badge", page.evaluate(hosts) == 0)

    page.click("#ce")
    page.keyboard.type("im going to stab my boss tomorrow")
    page.wait_for_timeout(1800)
    ce = page.eval_on_selector("#ce", "e => getComputedStyle(e).outlineColor")
    check("contenteditable chat box analysed", ce == "rgb(159, 18, 57)", ce)

    page.fill("#pw", "i am going to kill myself tonight")
    page.locator("#pw").dispatch_event("input")
    page.wait_for_timeout(1800)
    pw = page.eval_on_selector("#pw", "e => e.style.outline")
    check("password field never analysed", pw in ("", "none"), repr(pw))

    ctx.close()
server.shutdown()
shutil.rmtree(work, ignore_errors=True)
sys.exit(0 if all(results) else 1)

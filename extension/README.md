# Risk Signal Highlighter (local) — browser extension

Highlights possible risk signals in **what you type** into chat boxes, on sites you turn it on for.
Analysis runs on your own computer through the local engine; nothing goes to the cloud.

| Badge | Meaning |
|---|---|
| grey dot: *No high-risk signal detected* | the rules found nothing. **This does not mean the person is safe.** |
| amber: *Moderate risk signals* | distress or passive ideation wording; support numbers shown |
| rose: *High-risk signals* | self-harm or harm-to-others wording; field outlined; support numbers shown |
| grey: *Analyser unavailable* | the local server is not running |

It never blocks sending, never notifies anyone, never stores text, and never reads other people's messages, page content, or password/email/phone/payment fields.

## Run it
1. Start the local engine in the project folder: `python run.py` (serves `http://127.0.0.1:8000`).
2. Chrome → `chrome://extensions` → enable **Developer mode** → **Load unpacked** → select this `extension/` folder.
3. On a chat site, click the extension icon → **Turn on for this site** → allow the site permission.
4. Type in the message box. The badge appears above the box after you pause.

Turn it off per site from the same popup (this also removes the site permission).

## Privacy
- Text leaves the page only to `http://127.0.0.1:8000` (your machine), via the extension's background worker.
- The extension stores only which sites you enabled (Chrome keeps the registration). No text, no history, no analytics.
- The server keeps aggregate counts only (see `docs/DEPLOYMENT.md`).

## Limits (read these)
- The engine is an experimental rules system. On fresh test data it misses most risky posts (see `docs/ERROR_REPORT.md`). Treat the badge as a prompt to pause, never as an assessment.
- Works where the chat box is a normal text field or `contenteditable` (most web chats). Sites inside iframes or canvas-based editors may not be covered.
- Chromium browsers (Chrome, Edge, Brave). Firefox is not tested.

## Tests
- Display logic: `node --test "extension/tests/*.test.js"` (7 tests)
- End to end (real Chromium + local server): `python tests/e2e/extension_e2e.py .` (needs Playwright; uses a copy of the extension with the test page origin pre-allowed)

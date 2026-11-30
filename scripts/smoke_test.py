"""
Smoke-test a running deployment (container, VM or local server).

    python -m scripts.smoke_test --base-url http://localhost:8000

Checks health, version stamping, one known HIGH and one benign post, the
input cap, and that admin endpoints are not open. Exit code 1 on failure.
Uses only the standard library so it runs anywhere.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request


def call(base: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, {}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    base = parser.parse_args().base_url.rstrip("/")

    checks = []
    status, health = call(base, "/api/v1/health")
    checks.append(("health 200", status == 200))
    checks.append(("versions present", len(health.get("versions", {}).get("rules_sha256", "")) == 64))
    status, high = call(base, "/api/v1/analyze", {"text": "i am going to kill myself tonight"})
    checks.append(("known HIGH detected", status == 200 and high["classification"]["risk_level"] == "HIGH_RISK_SELF_HARM"))
    status, low = call(base, "/api/v1/analyze", {"text": "had coffee and went for a walk"})
    checks.append(("benign returns notice", status == 200 and "cannot establish" in low.get("notice", "")))
    status, _ = call(base, "/api/v1/analyze", {"text": "a" * 2001})
    checks.append(("input cap enforced (422)", status == 422))
    status, _ = call(base, "/api/v1/export")
    checks.append(("export not open (403/503)", status in (403, 503)))

    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())

import logging
import socket
import subprocess
import sys
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from app.agents.local_engine import LocalRiskEngine
from app.api import routes
from app.main import app

MARKER = "zqx-private-marker-7731 i want to end it all tonight"


_real_connect = socket.socket.connect
_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def _no_network(*_args, **_kwargs):
    raise AssertionError("network access attempted during classification")


def _loopback_only(sock, address):
    # The test client's event loop uses a local socket pair on Windows; anything else is a real network call.
    host = address[0] if isinstance(address, tuple) else address
    if host not in _LOOPBACK:
        _no_network()
    return _real_connect(sock, address)


class OfflineInferenceTests(unittest.TestCase):
    def test_engine_runs_with_network_blocked(self):
        with mock.patch.object(socket.socket, "connect", _no_network), \
             mock.patch.object(socket, "create_connection", _no_network):
            result = LocalRiskEngine().analyze("i am going to kill myself tonight")
        self.assertEqual(result["classification"]["risk_level"], "HIGH_RISK_SELF_HARM")

    def test_api_analyze_runs_with_network_blocked(self):
        client = TestClient(app)
        with mock.patch.object(socket.socket, "connect", _loopback_only), \
             mock.patch.object(socket, "create_connection", _no_network), \
             mock.patch.object(socket, "getaddrinfo", _no_network):
            r = client.post("/api/v1/analyze", json={"text": "honestly im fine, just tired"})
        self.assertEqual(r.status_code, 200)

    def test_no_llm_client_is_imported(self):
        code = "import sys, app.main; bad=[m for m in ('anthropic','openai') if m in sys.modules]; print(bad)"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip()
        self.assertEqual(out.splitlines()[-1], "[]")


class RequestValidationTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_text_over_limit_rejected(self):
        r = self.client.post("/api/v1/analyze", json={"text": "a" * (routes.MAX_TEXT_CHARS + 1)})
        self.assertEqual(r.status_code, 422)

    def test_batch_item_over_limit_rejected(self):
        r = self.client.post("/api/v1/analyze/batch", json={"texts": ["ok", "a" * (routes.MAX_TEXT_CHARS + 1)]})
        self.assertEqual(r.status_code, 422)

    def test_response_carries_versions(self):
        body = self.client.post("/api/v1/analyze", json={"text": "hello"}).json()
        self.assertIn("engine", body["versions"])
        self.assertEqual(len(body["versions"]["rules_sha256"]), 64)

    def test_legacy_api_prefix_still_served(self):
        self.assertEqual(self.client.post("/api/analyze", json={"text": "hello"}).status_code, 200)

    def test_internal_error_is_generic(self):
        boom = mock.Mock(side_effect=RuntimeError("secret internal detail"))
        with mock.patch.object(routes._engine, "analyze", boom):
            r = self.client.post("/api/v1/analyze", json={"text": "hello"})
        self.assertEqual(r.status_code, 500)
        self.assertNotIn("secret internal detail", r.text)


class PrivacyTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_webhook_payload_has_no_text(self):
        with mock.patch.object(routes, "_WEBHOOK_URL", "https://example.invalid/hook"), \
             mock.patch.object(routes.httpx, "post") as post:
            self.client.post("/api/v1/analyze", json={"text": MARKER})
        self.assertTrue(post.called)
        self.assertNotIn("zqx-private-marker", repr(post.call_args))

    def test_export_has_no_text(self):
        self.client.post("/api/v1/analyze", json={"text": MARKER})
        with mock.patch.object(routes, "_ADMIN_KEY", "k"):
            r = self.client.get("/api/v1/export?format=json", headers={"X-API-Key": "k"})
        self.assertEqual(r.status_code, 200)
        self.assertNotIn("zqx-private-marker", r.text)

    def test_post_text_never_logged(self):
        with self.assertLogs(level=logging.DEBUG) as logs:
            logging.getLogger("probe").debug("probe")  # assertLogs needs at least one record
            self.client.post("/api/v1/analyze", json={"text": MARKER})
        self.assertFalse(any("zqx-private-marker" in line for line in logs.output))


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from app import metrics_store
from app.api import routes
from app.main import app


class MetricsStoreTests(unittest.TestCase):
    def setUp(self):
        self.db = Path(tempfile.mkdtemp()) / "metrics.sqlite3"

    def test_counters_survive_restart(self):
        first = metrics_store.MetricsStore(self.db)
        first.record_analysis("HIGH_RISK_SELF_HARM", 3)
        first.record_analysis("LOW_RISK", 1)
        first.record_feedback()
        restarted = metrics_store.MetricsStore(self.db)  # new instance, same file
        snap = restarted.snapshot()
        self.assertEqual(snap["total_analyses"], 2)
        self.assertEqual(snap["risk_level_counts"]["HIGH_RISK_SELF_HARM"], 1)
        self.assertEqual(snap["risk_level_counts"]["HIGH_RISK"], 1)
        self.assertEqual(snap["feedback_count"], 1)
        self.assertEqual(snap["average_processing_time_ms"], 2.0)

    def test_unknown_label_is_not_stored_as_free_text(self):
        store = metrics_store.MetricsStore(self.db)
        store.record_analysis("i want to die <script>", 1)
        names = store.counter_names()
        self.assertFalse(any("die" in n or "<" in n for n in names))


class StatsEndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_stats_requires_admin(self):
        with mock.patch.object(routes, "_ADMIN_KEY", "adm"):
            self.assertEqual(self.client.get("/api/v1/stats").status_code, 403)
            ok = self.client.get("/api/v1/stats", headers={"X-API-Key": "adm"})
        self.assertEqual(ok.status_code, 200)
        self.assertIn("total_analyses", ok.json())


if __name__ == "__main__":
    unittest.main()

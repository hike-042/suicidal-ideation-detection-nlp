import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app.api import routes
from app.metrics_store import MetricsStore


class ApiStatsTests(unittest.TestCase):
    def test_record_analysis_counts_high_risk_variants(self):
        store = MetricsStore(Path(tempfile.mkdtemp()) / "m.sqlite3")
        with mock.patch.object(routes, "_metrics", store):
            routes._record_analysis({"classification": {"risk_level": "HIGH_RISK_SELF_HARM"}, "processing_time_ms": 12})
            routes._record_analysis({"classification": {"risk_level": "HIGH_RISK_HARM_TO_OTHERS"}, "processing_time_ms": 12})
        counts = store.snapshot()["risk_level_counts"]
        self.assertEqual(counts["HIGH_RISK"], 2)
        self.assertEqual(counts["HIGH_RISK_SELF_HARM"], 1)
        self.assertEqual(counts["HIGH_RISK_HARM_TO_OTHERS"], 1)


if __name__ == "__main__":
    unittest.main()

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from app.agents import feedback_store as fs
from app.api import routes
from app.main import app

TEXT = "zqx-feedback-marker i keep thinking about ending it"


class FeedbackStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()) / "corrections.jsonl"
        self.patch = mock.patch.object(fs, "_FEEDBACK_FILE", self.tmp)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()

    def _lines(self) -> list[dict]:
        return [json.loads(x) for x in self.tmp.read_text(encoding="utf-8").splitlines() if x.strip()]

    def test_text_not_stored_by_default(self):
        fs.save_correction("a1", TEXT, "LOW_RISK", "HIGH_RISK_SELF_HARM", user_comment="free text", reviewer="r1")
        raw = self.tmp.read_text(encoding="utf-8")
        self.assertNotIn("zqx-feedback-marker", raw)
        self.assertNotIn("free text", raw)
        self.assertEqual(self._lines()[0]["text_stored"], False)

    def test_text_stored_only_when_enabled(self):
        with mock.patch.dict(os.environ, {"FEEDBACK_STORE_TEXT": "true"}):
            fs.save_correction("a1", TEXT, "LOW_RISK", "HIGH_RISK_SELF_HARM", reviewer="r1")
        self.assertIn("zqx-feedback-marker", self.tmp.read_text(encoding="utf-8"))

    def test_reviewer_is_pseudonymous(self):
        fs.save_correction("a1", TEXT, "LOW_RISK", "MODERATE_RISK", reviewer="reviewer-key-secret")
        rec = self._lines()[0]
        self.assertNotIn("reviewer-key-secret", json.dumps(rec))
        self.assertEqual(len(rec["reviewer"]), 12)

    def test_expired_records_purged_from_disk(self):
        fs.save_correction("old", TEXT, "LOW_RISK", "MODERATE_RISK", reviewer="r")
        fs.save_correction("new", TEXT, "LOW_RISK", "MODERATE_RISK", reviewer="r")
        recs = self._lines()
        recs[0]["created_at_epoch"] -= 400 * 86400
        self.tmp.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        with mock.patch.dict(os.environ, {"FEEDBACK_RETENTION_DAYS": "90"}):
            fs.purge_expired()
        self.assertEqual([r["analysis_id"] for r in self._lines()], ["new"])

    def test_delete_removes_from_disk(self):
        fs.save_correction("keep", TEXT, "LOW_RISK", "MODERATE_RISK", reviewer="r")
        fs.save_correction("gone", TEXT, "LOW_RISK", "MODERATE_RISK", reviewer="r")
        self.assertEqual(fs.delete_records("gone"), 1)
        self.assertEqual([r["analysis_id"] for r in self._lines()], ["keep"])

    def test_stats_exposes_no_file_path(self):
        fs.save_correction("a1", TEXT, "LOW_RISK", "MODERATE_RISK", reviewer="r")
        self.assertNotIn("file", fs.stats())


class DeleteEndpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()) / "corrections.jsonl"
        self.patches = [mock.patch.object(fs, "_FEEDBACK_FILE", self.tmp),
                        mock.patch.object(routes, "_ADMIN_KEY", "adm"),
                        mock.patch.object(routes, "_REVIEWER_KEY", "rev")]
        for p in self.patches:
            p.start()
        self.client = TestClient(app)

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_delete_endpoint_removes_feedback_and_memory_records(self):
        aid = self.client.post("/api/v1/analyze", json={"text": "i feel hollow lately"}).json()["analysis_id"]
        self.client.post("/api/v1/feedback", headers={"X-API-Key": "rev"},
                         json={"analysis_id": aid, "correct_label": "MODERATE_RISK", "text": TEXT})
        self.assertIn(aid, self.tmp.read_text(encoding="utf-8"))

        r = self.client.delete(f"/api/v1/records/{aid}", headers={"X-API-Key": "adm"})
        self.assertEqual(r.status_code, 200)
        self.assertNotIn(aid, self.tmp.read_text(encoding="utf-8"))          # persisted layer
        self.assertFalse(any(x["analysis_id"] == aid for x in routes._recent_analyses))
        self.assertNotIn(aid, routes._feedback_store)

    def test_delete_requires_admin(self):
        self.assertEqual(self.client.delete("/api/v1/records/x", headers={"X-API-Key": "rev"}).status_code, 403)


if __name__ == "__main__":
    unittest.main()

import unittest
from unittest import mock

from fastapi.testclient import TestClient

from app.api import routes
from app.main import app


class AdminAuthTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_fails_closed_when_admin_key_unset(self):
        with mock.patch.object(routes, "_ADMIN_KEY", ""):
            self.assertEqual(self.client.get("/api/feedback/stats").status_code, 503)

    def test_rejects_wrong_key(self):
        with mock.patch.object(routes, "_ADMIN_KEY", "secret"):
            r = self.client.get("/api/feedback/patterns", headers={"X-API-Key": "nope"})
            self.assertEqual(r.status_code, 403)

    def test_accepts_right_key(self):
        with mock.patch.object(routes, "_ADMIN_KEY", "secret"):
            r = self.client.get("/api/feedback/stats", headers={"X-API-Key": "secret"})
            self.assertEqual(r.status_code, 200)


class FeedbackPoisoningTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.body = {"analysis_id": "a1", "correct_label": "LOW_RISK", "text": "hello"}

    def test_rejects_unknown_predicted_label(self):
        r = self.client.post("/api/feedback", json={**self.body, "predicted_label": "<img src=x>"})
        self.assertEqual(r.status_code, 422)

    def test_anonymous_feedback_not_persisted(self):
        with mock.patch.object(routes, "save_correction") as save:
            r = self.client.post("/api/feedback", json=self.body)
        self.assertFalse(r.json()["learning_enabled"])
        save.assert_not_called()

    def test_reviewer_feedback_persisted(self):
        with mock.patch.object(routes, "_REVIEWER_KEY", "rk"), \
             mock.patch.object(routes, "save_correction") as save:
            r = self.client.post("/api/feedback", json=self.body, headers={"X-API-Key": "rk"})
        self.assertTrue(r.json()["learning_enabled"])
        save.assert_called_once()


if __name__ == "__main__":
    unittest.main()

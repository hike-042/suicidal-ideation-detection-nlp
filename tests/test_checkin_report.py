import unittest

from fastapi.testclient import TestClient

from app.main import app
from tests.test_checkin import run_to_end


def low_mood(step):
    if step["kind"] == "text":
        return "everything feels heavy"
    if step["id"] == "areas":
        return ["Sleep", "Loneliness"]
    if step["kind"] == "scale":
        return 2
    if step["kind"] == "yesno":
        return 0
    return step["options"][0] if step["kind"] == "single" else []


class CheckinReportTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.result = run_to_end(low_mood)
        self.answers = self.result["_answers"]

    def test_insights_are_chart_ready(self):
        ins = self.result["insights"]
        self.assertEqual(len(ins["mood"]), 9)
        self.assertEqual(len(ins["worry"]), 7)
        self.assertEqual([g["key"] for g in ins["gauges"]], ["phq9", "gad7"])
        self.assertEqual(ins["connections"]["pressures"], ["Sleep", "Loneliness"])
        self.assertTrue(any("more than half the days" in h for h in ins["highlights"]))

    def test_pdf_for_finished_checkin(self):
        r = self.client.post("/api/v1/checkin/report", json={"answers": self.answers})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["content-type"], "application/pdf")
        self.assertTrue(r.content.startswith(b"%PDF"))
        self.assertIn("no-store", r.headers["cache-control"])

    def test_unfinished_checkin_gets_no_report(self):
        partial = {k: self.answers[k] for k in list(self.answers)[:4]}
        self.assertEqual(self.client.post("/api/v1/checkin/report", json={"answers": partial}).status_code, 409)
        self.assertEqual(self.client.post("/api/v1/checkin/report", json={"answers": {"phq1": 9}}).status_code, 422)


if __name__ == "__main__":
    unittest.main()

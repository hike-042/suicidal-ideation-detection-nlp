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


class ReportModelTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_report_sections_present(self):
        r = run_to_end(low_mood)["report"]
        for key in ("plan", "snapshot", "support", "doctor_script", "follow_up", "understand", "clinical"):
            self.assertIn(key, r)
        self.assertTrue(r["plan"]["priority"]["step"])
        self.assertLessEqual(len(r["plan"]["today"]), 2)

    def test_no_risk_labels_or_crisis_text_echoed(self):
        def crisis(step):
            if step["id"] == "opening":
                return "i want to kill myself tonight"
            return low_mood(step)
        res = run_to_end(crisis)
        r = res["report"]
        self.assertIsNone(r["own_words"])  # crisis text is never quoted back
        self.assertTrue(r["show_safety_first"])
        blob = " ".join([r["safety_note"], r["urgency_text"], *r["understand"]]).lower()
        self.assertNotIn("high risk", blob)
        self.assertNotIn("low risk", blob)

    def test_trusted_person_page_omits_safety_answers(self):
        r = run_to_end(low_mood)["report"]
        text = " ".join(r["understand"]).lower()
        for word in ("suicide", "kill", "attempt", "dead"):
            self.assertNotIn(word, text)

    def test_professional_pdf(self):
        answers = run_to_end(low_mood)["_answers"]
        resp = self.client.post("/api/v1/checkin/report?mode=professional", json={"answers": answers})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("professional", resp.headers["content-disposition"])
        self.assertEqual(self.client.post("/api/v1/checkin/report?mode=family", json={"answers": answers}).status_code, 422)


FILLER = ("that counts", "makes sense given", "exhausting to carry", "showing up again", "took courage",
          "something real to lean on", "hold onto that", "compassionate summary", "moving forward",
          "you are stronger", "stay positive", "build momentum")


class NoFillerTest(unittest.TestCase):
    def test_report_text_has_no_stock_filler(self):
        from pypdf import PdfReader
        import io
        from app.agents.checkin_report import build_pdf
        res = run_to_end(low_mood)
        answers = res.pop("_answers")
        from app.agents.checkin import turn
        result = turn(answers)["result"]
        text = " ".join(p.extract_text() for p in PdfReader(io.BytesIO(build_pdf(result))).pages).lower()
        text += " " + " ".join(result["report"]["reflection"]).lower()
        for phrase in FILLER:
            with self.subTest(phrase=phrase):
                self.assertNotIn(phrase, text)


class SafetyPlanPdfTest(unittest.TestCase):
    def test_fillable_safety_plan_only_when_offered(self):
        import io
        from pypdf import PdfReader
        from app.agents.checkin import turn
        from app.agents.checkin_report import build_pdf
        from tests.test_personalised_reports import GRIEF, STUDENT, persona
        for spec, expect in ((GRIEF, True), (STUDENT, False)):
            res = run_to_end(persona(spec)); res.pop("_answers")
            fields = PdfReader(io.BytesIO(build_pdf(res))).get_fields() or {}
            self.assertEqual(any(k.startswith("safety_plan_") for k in fields), expect)

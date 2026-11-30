import unittest

from fastapi.testclient import TestClient

from app.agents.checkin import STEPS, next_step, turn, validate
from app.main import app

CALM = {"opening": "work has been busy but i am okay", "areas": [], "support": "Yes, a few people",
        "phq1": 0, "phq2": 0, "phq9": 0, "gad1": 0, "gad2": 0, "asq1": 0, "asq2": 0, "asq3": 0, "asq4": 0,
        "strengths": ["Music, art or writing"], "forward": "a trip with friends", "wants": [], "anything_else": ""}


def run_to_end(answer_for) -> dict:
    """Drive the agent like the client does, answering each step with answer_for(step)."""
    answers: dict = {}
    for _ in range(len(STEPS) + 1):
        out = turn(answers)
        if out["done"]:
            return out["result"] | {"_answers": answers}
        step = out["step"]
        answers[step["id"]] = answer_for(step)
    raise AssertionError("agent did not terminate")


class CheckinAgentTest(unittest.TestCase):
    def test_calm_path_is_low_and_short(self):
        result = run_to_end(lambda s: CALM.get(s["id"], 0 if s["kind"] in ("scale", "yesno") else ""))
        self.assertEqual(result["safety"]["level"], "LOW_RISK")
        self.assertNotIn("ssrs1", result["_answers"])
        self.assertNotIn("phq5", result["_answers"])  # PHQ-2 negative skips the rest

    def test_phq9_item_is_never_skipped(self):
        answers = dict(CALM)
        del answers["phq9"]
        self.assertEqual(next_step(answers).id, "phq9")

    def test_any_item9_endorsement_opens_screener(self):
        answers = {**CALM, "phq9": 1}
        self.assertEqual(next_step(answers).section, "Your safety")

    def test_intent_stops_questions_and_is_high(self):
        def ans(s):
            if s["id"] in ("ssrs1", "ssrs2", "ssrs4"):
                return 1
            if s["id"] == "phq9":
                return 3
            return CALM.get(s["id"], 0 if s["kind"] in ("scale", "yesno") else (s["options"][0] if s["kind"] == "single" else ""))
        result = run_to_end(ans)
        self.assertEqual(result["safety"]["level"], "HIGH_RISK_SELF_HARM")
        self.assertEqual(result["safety"]["urgency"], "now")
        self.assertEqual(result["plan"][0]["id"], "crisis_now")
        self.assertNotIn("strengths", result["_answers"])  # crisis ends the interview early

    def test_not_safe_now_is_urgent(self):
        result = turn({**CALM, "phq9": 2, "ssrs1": 1, "ssrs2": 0, "ssrs6": 0, "safe_now": "I'm not sure"})
        self.assertTrue(result["done"])
        self.assertEqual(result["result"]["safety"]["urgency"], "now")

    def test_strong_text_moves_safety_questions_first(self):
        step = next_step({"opening": "i am going to kill myself tonight, i have it all planned"})
        self.assertEqual(step.section, "Your safety")

    def test_denials_cannot_lower_text_risk(self):
        a = {**CALM, "opening": "i am going to kill myself tonight, i have it all planned",
             "ssrs1": 0, "ssrs2": 0, "ssrs6": 0}
        result = run_to_end(lambda s: a.get(s["id"], 0 if s["kind"] in ("scale", "yesno") else
                                            (s["options"][0] if s["kind"] == "single" else "")))
        self.assertEqual(result["safety"]["level"], "HIGH_RISK_SELF_HARM")

    def test_harm_to_others_pathway(self):
        result = turn({**CALM, "areas": ["Anger"], "harm1": 1, "harm2": 1})
        self.assertTrue(result["done"])
        self.assertEqual(result["result"]["safety"]["level"], "HIGH_RISK_HARM_TO_OTHERS")

    def test_reflection_uses_answers(self):
        a = {**CALM, "areas": ["Loneliness", "Sleep"], "sleep": "Barely sleeping", "support": "No one", "phq1": 2, "phq2": 2,
             **{f"phq{i}": 1 for i in range(3, 9)}, "gad3": 0}
        r = run_to_end(lambda s: a.get(s["id"], 0 if s["kind"] in ("scale", "yesno") else ""))
        text = " ".join(r["reflection"])
        self.assertIn("loneliness and sleep", text)
        self.assertIn("anyone you can talk to", text)
        self.assertIn("reach_out", [c["id"] for c in r["plan"]])

    def test_validation_rejects_bad_input(self):
        for bad in ({"nope": 1}, {"phq1": 7}, {"phq1": "2"}, {"support": "maybe"},
                    {"areas": ["Space travel"]}, {"opening": "x" * 2001}, {"phq1": True}):
            with self.assertRaises(ValueError, msg=bad):
                validate(bad)


class CheckinApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_first_turn_and_page(self):
        r = self.client.post("/api/v1/checkin/next", json={"answers": {}})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["step"]["id"], "opening")
        self.assertEqual(self.client.get("/checkin").status_code, 200)

    def test_bad_answer_is_422(self):
        r = self.client.post("/api/v1/checkin/next", json={"answers": {"phq1": 9}})
        self.assertEqual(r.status_code, 422)


if __name__ == "__main__":
    unittest.main()

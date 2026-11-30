"""Each person gets their own report: different answers must change the next step, plan, text and clinical summary."""

import unittest

from tests.test_checkin import run_to_end


def persona(spec: dict):
    def answer(step):
        if step["id"] in spec:
            return spec[step["id"]]
        k = step["kind"]
        if k == "text":
            return ""
        if k in ("scale", "yesno"):
            return 0
        if k == "single":
            return step["options"][0]
        return []
    return answer


STUDENT = {"opening": "exams next week and i cannot focus", "areas": ["Work or study", "Sleep"],
           "pressure": "Exams or results", "sleep": "Hard to fall asleep", "support": "Yes, a few people",
           "phq1": 1, "phq2": 1, "gad1": 2, "gad2": 2, "gad3": 2, "gad4": 2, "gad5": 1, "gad6": 1, "gad7": 1,
           "strengths": ["Music, art or writing"], "wants": ["Things I can do on my own"]}
GRIEF = {"opening": "my father died two months ago and the house feels empty", "areas": ["Loss or grief", "Loneliness"],
         "loss_when": "One to six months ago", "support": "Not really", "phq1": 2, "phq2": 3, "phq3": 2, "phq4": 2,
         "phq6": 2, "phq9": 1, "asq1": 1, "asq5": 0, "ssrs2": 0, "ssrs6": 0, "safe_now": "Yes",
         "strengths": ["Faith or spirituality"], "wants": ["Find a therapist or counsellor"]}
CRISIS = {"opening": "i can't do this anymore", "areas": ["Relationships"], "asq1": 1, "asq2": 1, "asq3": 1, "asq5": 1}


class PersonalisedReportTest(unittest.TestCase):
    def setUp(self):
        self.reports = {n: run_to_end(persona(s)) for n, s in
                        (("student", STUDENT), ("grief", GRIEF), ("crisis", CRISIS))}

    def test_next_steps_differ(self):
        firsts = {n: r["report"]["plan"]["priority"]["title"] for n, r in self.reports.items()}
        self.assertEqual(len(set(firsts.values())), 3, firsts)
        self.assertEqual(firsts["crisis"], "Reach a real person right now")

    def test_urgency_and_layout_differ(self):
        rep = {n: r["report"] for n, r in self.reports.items()}
        self.assertTrue(rep["crisis"]["show_safety_first"])
        self.assertFalse(rep["student"]["show_safety_first"])
        self.assertNotEqual(rep["student"]["urgency"], rep["grief"]["urgency"])

    def test_text_comes_from_their_answers(self):
        self.assertIn("work or study and sleep", " ".join(self.reports["student"]["reflection"]))
        self.assertIn("loss or grief", " ".join(self.reports["grief"]["reflection"]))
        self.assertIn("faith", self.reports["grief"]["report"]["support"]["remember"])

    def test_clinical_summary_reflects_screening(self):
        g = self.reports["grief"]["report"]["clinical"]
        risk = dict(g["risk"])
        self.assertTrue(risk["ASQ (NIMH)"].startswith("Non-acute positive"))
        self.assertTrue(risk["C-SSRS screener: ideation"].startswith("Level 1"))
        self.assertTrue(any("NIMH BSSA" in x for x in g["actions"]))
        self.assertIn("Bereavement (loss: one to six months ago)", g["presenting"])
        c = self.reports["crisis"]["report"]["clinical"]
        self.assertTrue(dict(c["risk"])["ASQ (NIMH)"].startswith("Acute positive"))
        self.assertTrue(c["disposition"].startswith("Emergency"))



class ClinicalConsistencyTest(unittest.TestCase):
    def test_level_one_ideation_has_low_triage(self):
        g = dict(run_to_end(persona(GRIEF))["report"]["clinical"]["risk"])
        self.assertTrue(g["C-SSRS screener: triage"].startswith("Low"))


if __name__ == "__main__":
    unittest.main()

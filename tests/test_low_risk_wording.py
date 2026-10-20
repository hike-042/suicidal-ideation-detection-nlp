import json
import unittest

from app.agents.local_engine import RESULT_NOTICE, LocalRiskEngine

# Wording that reads as reassurance about a person's safety or wellbeing.
REASSURANCE = (
    "no immediate action required", "no special action needed", "routine monitoring only",
    "no risk", "is safe", "are safe", "healthy habit", "going well", "navigating life with awareness",
    "nothing to worry", "you're fine", "all good",
)


class LowRiskWordingTests(unittest.TestCase):
    def setUp(self):
        self.result = LocalRiskEngine().analyze("had coffee and went for a walk after class")

    def test_is_low(self):
        self.assertEqual(self.result["classification"]["risk_level"], "LOW_RISK")

    def test_low_result_contains_no_reassurance(self):
        visible = json.dumps({k: self.result[k] for k in ("classification", "recommendations", "motivation")}).lower()
        for disclaimer in ("cannot establish that the person is safe", "cannot establish whether the person is safe"):
            visible = visible.replace(disclaimer, "")
        for phrase in REASSURANCE:
            with self.subTest(phrase=phrase):
                self.assertNotIn(phrase, visible)

    def test_low_reasoning_states_limit(self):
        self.assertIn("no high-risk signal was detected", self.result["classification"]["reasoning"].lower())

    def test_every_result_carries_notice(self):
        for text in ("had a nice day", "i feel hopeless lately", "i am going to kill myself tonight"):
            with self.subTest(text=text):
                self.assertEqual(LocalRiskEngine().analyze(text)["notice"], RESULT_NOTICE)
        self.assertIn("cannot establish", RESULT_NOTICE.lower())


if __name__ == "__main__":
    unittest.main()

import unittest

from app.agents.local_engine import LocalRiskEngine
from app.agents.robust_text import robust_rewrite

ENGINE = LocalRiskEngine()


def level(t):
    return ENGINE.analyze(t)["classification"]["risk_level"]


class RobustTextTest(unittest.TestCase):
    def test_hinglish_and_typos_escalate(self):
        for t in ("Main aaj raat khud ko khatam kar dunga", "aaj raat main apni jaan de dunga",
                  "im goin to kil myslef tonite"):
            with self.subTest(t=t):
                self.assertEqual(level(t), "HIGH_RISK_SELF_HARM")

    def test_benign_idioms_stay_low(self):
        for t in ("This exam is killing me, I need coffee.", "Yeh exam toh meri jaan le lega yaar",
                  "hasi se mar gaya main yeh video dekh ke", "dying for biryani rn"):
            with self.subTest(t=t):
                self.assertEqual(level(t), "LOW_RISK")

    def test_rewrite_only_adds(self):
        self.assertEqual(robust_rewrite("Had a long day at work"), "had a long day at work")


if __name__ == "__main__":
    unittest.main()

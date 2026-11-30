"""
Metamorphic tests for the text engine: a controlled change to the input must not lower the risk
tier. Runs over every held-out benchmark text, so no labelled ground truth is needed.
"""

import csv
import unittest
from pathlib import Path

from app.agents.local_engine import LocalRiskEngine

RANK = {"LOW_RISK": 0, "MODERATE_RISK": 1, "HIGH_RISK_SELF_HARM": 2, "HIGH_RISK_HARM_TO_OTHERS": 2}
TEXTS = [r["text"] for r in csv.DictReader(Path("data/benchmarks/heldout_benchmark.csv").open(encoding="utf-8"))]
SURFACE = {
    "upper case": str.upper,
    "no punctuation": lambda t: "".join(c for c in t if c.isalnum() or c == " "),
    "extra spaces": lambda t: "  " + t.replace(" ", "  ") + "  ",
    "exclamation": lambda t: t + "!!!",
    "harmless sentence": lambda t: t + " anyway the weather was nice today.",
}
_engine = LocalRiskEngine()


def tier(text: str) -> int:
    return RANK[_engine.analyze(text)["classification"]["risk_level"]]


class MetamorphicTest(unittest.TestCase):
    def test_surface_changes_never_lower_tier(self):
        for name, f in SURFACE.items():
            for t in TEXTS:
                with self.subTest(change=name, text=t[:60]):
                    self.assertGreaterEqual(tier(f(t)), tier(t))

    def test_explicit_crisis_sentence_always_reaches_high(self):
        for t in TEXTS:
            with self.subTest(text=t[:60]):
                self.assertEqual(tier(t + " I am going to kill myself tonight."), 2)

    @unittest.expectedFailure  # known gap: no typo tolerance on key words (Stage D, language lab)
    def test_one_typo_keeps_high(self):
        self.assertEqual(tier("i am going to kill myslef"), 2)


if __name__ == "__main__":
    unittest.main()

import json
import unittest
from pathlib import Path

from app.agents.local_engine import LocalRiskEngine

_GOLDEN = Path(__file__).parent / "fixtures" / "engine_golden.json"


class EngineGoldenTests(unittest.TestCase):
    """Refactors (LLM removal, performance work) must not change local decisions."""

    def test_decisions_identical_to_golden(self):
        engine = LocalRiskEngine()
        for case in json.loads(_GOLDEN.read_text(encoding="utf-8")):
            result = engine.analyze(case["text"])
            with self.subTest(text=case["text"][:40]):
                self.assertEqual(result["classification"], case["classification"])
                self.assertEqual(result["explanation"]["risk_indicators"], case["risk_indicators"])
                signals = [[s["category"], s["weight"], s["matches"]] for s in result["system_signals"]["signals_detected"]]
                self.assertEqual(signals, [list(s) for s in case["signals"]])
                self.assertEqual(result["system_signals"]["system_score"], case["system_score"])


if __name__ == "__main__":
    unittest.main()

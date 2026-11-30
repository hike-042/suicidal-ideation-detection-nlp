import json
import unittest
from pathlib import Path

from app.agents.normalizer_agent import NormalizationAgent

_GOLDEN = Path(__file__).parent / "fixtures" / "normalize_golden.json"


class NormalizeGoldenTests(unittest.TestCase):
    """Performance refactors of the normalizer must not change its output."""

    def test_output_identical_to_golden(self):
        agent = NormalizationAgent()
        for case in json.loads(_GOLDEN.read_text(encoding="utf-8")):
            with self.subTest(text=case["text"][:40]):
                self.assertEqual(agent.normalize(case["text"]), case["result"])


if __name__ == "__main__":
    unittest.main()

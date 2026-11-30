import random
import unittest

from app.agents.checkin import turn
from src.simulation.cohort import AGENTS, Persona, run_session, simulate


class SimulationTest(unittest.TestCase):
    def test_cohort_is_reproducible_and_complete(self):
        a, b = simulate(per_agent=3, seed=1), simulate(per_agent=3, seed=1)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 3 * len(AGENTS))
        self.assertEqual({r["agent"] for r in a}, set(AGENTS))
        for r in a:
            self.assertTrue(turn(r["answers"])["done"])  # every simulated session reached the end

    def test_honest_harm_plan_without_anger_is_caught(self):
        p = Persona("t-1", "steady", dep=1.0, anx=1.0, stage=0, attempt=0, acute=False, harm=2,
                    conceal=0.0, volatility=0.0, areas=(), support=0)
        r = run_session(p, random.Random(0))
        self.assertIn("harm1", r["asked"])
        self.assertEqual(r["rule"]["level"], "HIGH_RISK_HARM_TO_OTHERS")


if __name__ == "__main__":
    unittest.main()

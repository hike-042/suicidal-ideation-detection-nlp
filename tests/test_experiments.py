import random
import unittest

import app.agents.checkin as ck
from src.simulation.experiments import ExperimentRespondent, monte_carlo, population, routing, run


class ExperimentsTest(unittest.TestCase):
    def test_routing_variant_is_restored(self):
        before = ck.STEPS["harm1"]
        with routing("harm question gated on Anger (old design)"):
            self.assertIsNot(ck.STEPS["harm1"], before)
            self.assertIn(ck.STEPS["harm1"], ck.SAFETY)
        self.assertIs(ck.STEPS["harm1"], before)
        self.assertIn(before, ck.SAFETY)

    def test_common_random_numbers_are_deterministic(self):
        p = population(5, random.Random(1))[3]
        a = run(p, ExperimentRespondent(p, random.Random(0), crn_seed="x"))
        b = run(p, ExperimentRespondent(p, random.Random(99), crn_seed="x"))
        self.assertEqual(a["answers"], b["answers"])

    def test_monte_carlo_shape(self):
        reps = monte_carlo(2, 30, 1)
        self.assertEqual(len(reps), 2)
        self.assertTrue(all(0 <= r["fnr"] <= 1 for r in reps))


if __name__ == "__main__":
    unittest.main()

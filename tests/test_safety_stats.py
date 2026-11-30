import random
import unittest

from src.evaluation.safety_stats import (
    bernoulli_cusum, certify_by_group, certify_threshold, decision_threshold, fnr_upper_bound,
    min_positives_to_certify, net_benefit, psi,
)


class SafetyStatsTest(unittest.TestCase):
    def test_upper_bound_known_values(self):
        # zero misses in 149 positives: bound just under 2% at 95% (rule of three ~ 3/149 = 0.0201)
        self.assertLess(fnr_upper_bound(0, 149), 0.02)
        self.assertGreater(fnr_upper_bound(0, 100), 0.02)
        self.assertEqual(fnr_upper_bound(5, 5), 1.0)
        self.assertGreater(fnr_upper_bound(1, 50), 1 / 50)

    def test_min_positives(self):
        self.assertEqual(min_positives_to_certify(0.02, 0.05), 149)
        self.assertEqual(min_positives_to_certify(0.05, 0.05), 59)

    def test_certify_threshold_respects_alpha(self):
        rng = random.Random(1)
        pos = [rng.uniform(0.3, 1.0) for _ in range(400)]
        out = certify_threshold(pos, [i / 100 for i in range(101)], alpha=0.05, delta=0.05)
        c = out["certified"]
        self.assertIsNotNone(c)
        self.assertLessEqual(c["fnr_upper"], 0.05 + 1e-9)
        self.assertGreater(c["threshold"], 0.3)  # can move above the minimum score
        self.assertIsNone(certify_threshold(pos[:20], [0.5], alpha=0.02)["certified"])  # too few positives

    def test_group_certification_is_separate(self):
        pos = [0.9] * 200 + [0.2] * 10 + [0.9] * 190
        groups = ["a"] * 200 + ["b"] * 200
        out = certify_by_group(pos, groups, [0.1, 0.5], alpha=0.05)
        self.assertEqual(out["a"]["certified"]["threshold"], 0.5)
        self.assertEqual(out["b"]["certified"]["threshold"], 0.1)  # group b's low scores force a lower threshold

    def test_decision_and_net_benefit(self):
        self.assertAlmostEqual(decision_threshold(1, 99), 0.01)
        self.assertAlmostEqual(net_benefit([1, 0, 0, 1], [1, 1, 0, 1], 0.5), 2 / 4 - 1 / 4)

    def test_psi_and_cusum(self):
        rng = random.Random(2)
        base = [rng.gauss(0, 1) for _ in range(2000)]
        self.assertLess(psi(base, [rng.gauss(0, 1) for _ in range(2000)]), 0.05)
        self.assertGreater(psi(base, [rng.gauss(1, 1) for _ in range(2000)]), 0.2)
        self.assertIsNone(bernoulli_cusum([0] * 500, 0.02, 0.10, 4.0))
        alarm = bernoulli_cusum([0] * 100 + [1, 0, 0, 1, 1, 0, 1, 1], 0.02, 0.10, 4.0)
        self.assertIsNotNone(alarm)
        self.assertGreaterEqual(alarm, 100)


if __name__ == "__main__":
    unittest.main()

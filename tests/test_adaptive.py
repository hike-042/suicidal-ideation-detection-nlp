import unittest

import numpy as np

from src.simulation.adaptive import category_probs, evaluate, information


class AdaptiveTest(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        p = category_probs(0, np.linspace(-3, 3, 7))
        self.assertTrue(np.allclose(p.sum(1), 1.0))

    def test_information_positive_and_peaks_near_thresholds(self):
        self.assertGreater(information(1, 0.5), information(1, -3.5))

    def test_lower_gate_is_more_sensitive(self):
        r = evaluate(n=600, seed=1)
        self.assertGreaterEqual(r["gate2"]["sens"], r["current"]["sens"])


if __name__ == "__main__":
    unittest.main()

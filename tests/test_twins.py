import unittest

from src.simulation.twins import DAYS, simulate, summarise


class TwinsTest(unittest.TestCase):
    def test_reproducible_and_incomplete_never_negative(self):
        a, b = simulate(20, 3), simulate(20, 3)
        self.assertEqual([[s["completed"] for s in t["sessions"]] for t in a],
                         [[s["completed"] for s in t["sessions"]] for t in b])
        for t in a:
            self.assertEqual([s["day"] for s in t["sessions"]], list(DAYS))
            for s in t["sessions"]:
                if not s["completed"]:
                    self.assertIsNone(s["result"])  # abandoned is never a completed (negative) screen
        self.assertEqual(summarise(a)["abandoned_reported_negative"], 0)


if __name__ == "__main__":
    unittest.main()

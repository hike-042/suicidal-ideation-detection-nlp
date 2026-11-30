import unittest

from app.agents.insights_engine import coverage, drivers, links, score_range

FULL = {f"phq{i}": v for i, v in zip(range(1, 10), (2, 3, 2, 2, 0, 2, 0, 0, 1))}


class InsightsEngineTest(unittest.TestCase):
    def test_range_is_clipped_and_only_for_complete_scale(self):
        self.assertEqual(score_range(2, True), {"low": 0, "high": 6, "plus_minus": 4})
        self.assertEqual(score_range(26, True)["high"], 27)
        self.assertIsNone(score_range(5, False))

    def test_driver_shares_sum_to_about_100(self):
        d = drivers(FULL)
        self.assertAlmostEqual(sum(x["share"] for x in d), 100, delta=2)
        self.assertEqual(d[0]["group"], "Mood and self-view")
        self.assertEqual(drivers({"phq1": 1}), [])  # incomplete PHQ-9: no driver breakdown

    def test_links_find_matches_and_hidden_symptoms(self):
        out = links({**FULL, "areas": ["Sleep", "Loneliness"], "support": "No one"})
        kinds = [x["kind"] for x in out]
        self.assertIn("match", kinds)  # picked sleep, sleep trouble frequent
        self.assertTrue(any("didn't pick energy" in x["text"] for x in out))  # tiredness frequent, energy not picked
        self.assertEqual(links({}), [])

    def test_coverage(self):
        c = coverage(FULL)
        self.assertTrue(c["phq9"])
        self.assertFalse(c["gad7"])


if __name__ == "__main__":
    unittest.main()

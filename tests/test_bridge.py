import json
import tempfile
import unittest
from pathlib import Path

from src.simulation.bridge import assert_promotable, compare, load_real
from src.simulation.cohort import simulate


class BridgeTest(unittest.TestCase):
    def test_synthetic_model_cannot_be_promoted(self):
        with self.assertRaises(PermissionError):
            assert_promotable({"trained_on": "synthetic"})
        with self.assertRaises(PermissionError):
            assert_promotable({})
        assert_promotable({"trained_on": "real_reference_standard"})

    def test_real_file_is_validated_and_compared(self):
        sim = simulate(3, seed=1)
        with tempfile.TemporaryDirectory(dir=".") as d:
            f = Path(d) / "real.jsonl"
            f.write_text("\n".join(json.dumps({"answers": r["answers"], "reference_urgent": r["label"]["urgent"]})
                                   for r in sim), encoding="utf-8")
            real = load_real(f)
            bad = Path(d) / "bad.jsonl"
            bad.write_text(json.dumps({"answers": {"phq1": 9}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_real(bad)
        c = compare(sim, real)
        self.assertEqual(c["n_real"], len(sim))
        self.assertTrue(all(i["asked_sim"] == i["asked_real"] for i in c["items"]))


if __name__ == "__main__":
    unittest.main()

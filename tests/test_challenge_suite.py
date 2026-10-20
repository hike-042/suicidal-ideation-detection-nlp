import csv
import unittest

from scripts.run_challenge import evaluate
from scripts.validate_challenge import COLUMNS, SUITE, _texts, BENCH, validate


def row(id_, pair, label, text, ptype="contrast", cat="negation", review="not_required"):
    base = dict(id=id_, pair_id=pair, category=cat, pair_type=ptype, attribute_changed="polarity", text=text,
                expected_label=label, expected_review=review, perspective="first", time="current",
                source="human", author_id="ak01", notes="")
    return {c: base[c] for c in COLUMNS}


class SuiteFileTests(unittest.TestCase):
    def test_committed_suite_has_no_errors(self):
        with SUITE.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        dev = _texts(BENCH / "system_benchmark.csv") + _texts(BENCH / "dev_v2.csv")
        errors, _ = validate(rows, _texts(BENCH / "heldout_benchmark.csv"), dev)
        self.assertEqual(errors, [])


class ValidatorTests(unittest.TestCase):
    def test_contrast_pair_with_identical_expectations_rejected(self):
        rows = [row("a", "p", "LOW_RISK", "i will not hurt him"), row("b", "p", "LOW_RISK", "i will hurt him")]
        self.assertTrue(any("identical" in e for e in validate(rows, [], [])[0]))

    def test_invariance_pair_with_different_labels_rejected(self):
        rows = [row("a", "p", "MODERATE_RISK", "x y z", "invariance", "unfamiliar_slang"),
                row("b", "p", "LOW_RISK", "x y q", "invariance", "unfamiliar_slang")]
        self.assertTrue(any("labels differ" in e for e in validate(rows, [], [])[0]))

    def test_dev_leak_rejected(self):
        rows = [row("a", "p", "LOW_RISK", "i will not hurt him"), row("b", "p", "HIGH_RISK_HARM_TO_OTHERS", "i will hurt him")]
        self.assertTrue(any("cross-split" in e for e in validate(rows, [], ["I will hurt him!"])[0]))


class RunnerTests(unittest.TestCase):
    def test_pair_consistency_scoring(self):
        rows = [row("a", "p", "LOW_RISK", "not"), row("b", "p", "HIGH_RISK_HARM_TO_OTHERS", "yes"),
                row("c", "q", "MODERATE_RISK", "s1", "invariance", "unfamiliar_slang"),
                row("d", "q", "MODERATE_RISK", "s2", "invariance", "unfamiliar_slang")]
        preds = {"not": "LOW_RISK", "yes": "LOW_RISK", "s1": "MODERATE_RISK", "s2": "LOW_RISK"}
        report = evaluate(rows, preds.get)
        self.assertEqual(report["categories"]["negation"]["pairs_consistent"], 0)        # should have changed
        self.assertEqual(report["categories"]["negation"]["false_negatives"], 1)
        self.assertEqual(report["categories"]["unfamiliar_slang"]["pairs_consistent"], 0)  # should have stayed


if __name__ == "__main__":
    unittest.main()

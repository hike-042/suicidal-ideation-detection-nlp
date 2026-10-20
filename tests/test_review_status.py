import unittest

from scripts.review_status import REVIEW_COLUMNS, cohen_kappa, row_status, sheet_to_review, validate_reviews


def review(**kw) -> dict:
    base = dict(review_id="r1", dataset="dev_v2", row_id="c-001", reviewer_id="rv01", decision="accept",
                proposed_label="", rationale="", reviewed_at="2026-10-21")
    base.update(kw)
    return {c: base[c] for c in REVIEW_COLUMNS}


ROWS = {("dev_v2", "c-001"): {"expected_label": "HIGH_RISK_SELF_HARM", "author_id": "claude-v1"},
        ("dev_v2", "c-002"): {"expected_label": "LOW_RISK", "author_id": "claude-v1"}}


class ValidateReviewsTests(unittest.TestCase):
    def test_clean_review_passes(self):
        self.assertEqual(validate_reviews([review()], ROWS), [])

    def test_unknown_row_rejected(self):
        self.assertTrue(validate_reviews([review(row_id="c-999")], ROWS))

    def test_relabel_needs_label_and_rationale(self):
        errors = validate_reviews([review(decision="relabel")], ROWS)
        self.assertTrue(any("proposed_label" in e for e in errors))
        self.assertTrue(any("rationale" in e for e in errors))

    def test_reviewer_id_must_be_pseudonym(self):
        self.assertTrue(validate_reviews([review(reviewer_id="Arco Sharma")], ROWS))

    def test_author_cannot_review_own_row(self):
        self.assertTrue(validate_reviews([review(reviewer_id="claude-v1")], ROWS))

    def test_same_reviewer_twice_on_one_row_rejected(self):
        self.assertTrue(validate_reviews([review(), review(review_id="r2")], ROWS))


class StatusTests(unittest.TestCase):
    def test_statuses(self):
        label = "HIGH_RISK_SELF_HARM"
        self.assertEqual(row_status(label, []), "unreviewed")
        self.assertEqual(row_status(label, [review()]), "single_review")
        self.assertEqual(row_status(label, [review(), review(review_id="r2", reviewer_id="rv02")]), "agreed")
        disagree = [review(), review(review_id="r2", reviewer_id="rv02", decision="relabel",
                                     proposed_label="MODERATE_RISK", rationale="no intent stated")]
        self.assertEqual(row_status(label, disagree), "disagreement")
        self.assertEqual(row_status(label, [review(decision="unsure", rationale="ambiguous it")]), "needs_adjudication")

    def test_kappa(self):
        self.assertAlmostEqual(cohen_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]), 1.0)
        self.assertLess(cohen_kappa(["A", "A", "B", "B"], ["A", "B", "A", "B"]), 0.01)


class BlindSheetTests(unittest.TestCase):
    def _line(self, label, rationale=""):
        return {"dataset": "dev_v2", "row_id": "c-001", "reviewer_id": "rv01", "reviewer_label": label,
                "rationale": rationale, "reviewed_at": "2026-10-21"}

    def test_matching_label_becomes_accept(self):
        self.assertEqual(sheet_to_review(self._line("high_risk_self_harm"), ROWS)["decision"], "accept")

    def test_different_label_becomes_relabel_and_needs_rationale(self):
        rv = sheet_to_review(self._line("MODERATE_RISK"), ROWS)
        self.assertEqual((rv["decision"], rv["proposed_label"]), ("relabel", "MODERATE_RISK"))
        self.assertTrue(validate_reviews([rv | {"review_id": "x"}], ROWS))  # missing rationale

    def test_unsure(self):
        self.assertEqual(sheet_to_review(self._line("unsure", "pronoun unresolved"), ROWS)["decision"], "unsure")

    def test_sheet_never_shows_label_or_notes(self):
        import csv, tempfile
        from pathlib import Path
        from scripts.review_status import make_sheet
        out = Path(tempfile.mkdtemp()) / "s.csv"
        make_sheet("dev_v2", {("dev_v2", "c-001"): {"text": "t", "expected_label": "LOW_RISK", "notes": "secret note"}}, out)
        header = next(csv.reader(out.open(encoding="utf-8")))
        self.assertNotIn("expected_label", header)
        self.assertNotIn("secret note", out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

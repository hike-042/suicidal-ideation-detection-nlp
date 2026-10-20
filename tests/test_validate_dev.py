import unittest

from scripts.validate_dev import COLUMNS, validate


def row(**kw) -> dict:
    base = dict(id="t1", text="i feel fine today", expected_label="LOW_RISK", category="everyday",
                perspective="first", time="current", clarity="clear", pair_id="",
                source="human", author_id="ak01", notes="")
    base.update(kw)
    return {c: base[c] for c in COLUMNS}


class ValidateDevTests(unittest.TestCase):
    def test_clean_row_passes(self):
        errors, _ = validate([row()], heldout=["something unrelated entirely"], old_dev=[])
        self.assertEqual(errors, [])

    def test_near_copy_of_heldout_rejected_without_leaking_text(self):
        errors, _ = validate([row(text="I feel fine today!!")], heldout=["i feel fine today"], old_dev=[])
        self.assertTrue(any("too close to a held-out row" in e for e in errors))
        self.assertFalse(any("i feel fine today" in e for e in errors))

    def test_bad_label_and_missing_notes_on_ambiguous(self):
        errors, _ = validate([row(expected_label="HIGH", clarity="ambiguous")], heldout=[], old_dev=[])
        self.assertTrue(any("expected_label" in e for e in errors))
        self.assertTrue(any("ambiguous rows need notes" in e for e in errors))

    def test_unpaired_pair_id(self):
        errors, _ = validate([row(pair_id="p1")], heldout=[], old_dev=[])
        self.assertTrue(any("pair_id p1" in e for e in errors))

    def test_claude_cap_warns(self):
        rows = [row(id=f"c{i}", text=f"claude row number {i} about mood", source="claude", author_id="claude-v1")
                for i in range(3)]
        _, warnings = validate(rows, heldout=[], old_dev=[])
        self.assertTrue(any("cap" in w for w in warnings))


if __name__ == "__main__":
    unittest.main()

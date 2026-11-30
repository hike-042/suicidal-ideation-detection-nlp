import hashlib
import unittest
from pathlib import Path

_DIR = Path(__file__).resolve().parent.parent / "data" / "benchmarks"


class HeldoutFrozenTests(unittest.TestCase):
    """The held-out set is the only honest score. Editing it silently invalidates every past result."""

    def test_heldout_matches_recorded_checksum(self):
        expected = (_DIR / "heldout_benchmark.sha256").read_text(encoding="utf-8").split()[0]
        actual = hashlib.sha256((_DIR / "heldout_benchmark.csv").read_bytes()).hexdigest()
        self.assertEqual(actual, expected, "heldout_benchmark.csv changed. Never tune or edit it; add rows to system_benchmark.csv instead.")


if __name__ == "__main__":
    unittest.main()

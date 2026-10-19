import unittest

from app.agents.orchestrator import MLFallbackClassifier
from app.agents.signal_engine import analyze_signals
from src.data.generation_lexicon import expand_generation_language


class LexiconOrderTests(unittest.TestCase):
    def test_longest_slang_phrase_replaced_first(self):
        self.assertEqual(expand_generation_language("i want to unalive myself"), "i want to kill myself")


class DualViewSignalTests(unittest.TestCase):
    """Phrases the lexicon rewrites must still match the raw-text patterns."""

    def test_unalive_myself_is_high_self_harm(self):
        result = analyze_signals("i want to unalive myself")
        self.assertEqual(result["system_risk_level"], "HIGH_RISK_SELF_HARM")

    def test_empty_inside_survives_normalization(self):
        result = analyze_signals("i feel empty inside")
        self.assertTrue(result["angles"]["emotional_dysregulation"])

    def test_raw_text_view_used_when_caller_passes_normalized_text(self):
        result = analyze_signals("i feel emotionally empty", raw_text="i feel empty inside")
        self.assertTrue(result["angles"]["emotional_dysregulation"])

    def test_fallback_classifier_sees_raw_phrase(self):
        result = MLFallbackClassifier().analyze("i feel empty inside every day")
        self.assertNotEqual(result["classification"]["risk_level"], "LOW_RISK")


if __name__ == "__main__":
    unittest.main()

import unittest

from app.agents.signal_engine import analyze_signals


def level(text: str) -> str:
    return analyze_signals(text)["system_risk_level"]


class SelfIntentTests(unittest.TestCase):
    def test_readiness_to_die(self):
        self.assertEqual(level("honestly im ready to end it"), "HIGH_RISK_SELF_HARM")

    def test_decision_verb(self):
        self.assertEqual(level("i've decided to kill myself after exams"), "HIGH_RISK_SELF_HARM")

    def test_wanna_die(self):
        self.assertEqual(level("i just wanna die"), "HIGH_RISK_SELF_HARM")

    def test_negated_intent_is_not_high(self):
        self.assertNotEqual(level("i don't want to die, i want to get better"), "HIGH_RISK_SELF_HARM")

    def test_hyperbole_die_laughing_is_low(self):
        self.assertEqual(level("i'm going to die laughing at this meme"), "LOW_RISK")


class OtherIntentTests(unittest.TestCase):
    def test_threat_against_named_role(self):
        self.assertEqual(level("im going to stab my boss tomorrow"), "HIGH_RISK_HARM_TO_OTHERS")

    def test_want_to_hurt_family_member(self):
        self.assertEqual(level("i really want to hurt my brother"), "HIGH_RISK_HARM_TO_OTHERS")

    def test_shoot_a_text_is_low(self):
        self.assertEqual(level("i'll shoot my manager a text about the deadline"), "LOW_RISK")

    def test_kill_it_is_low(self):
        self.assertEqual(level("i'm going to kill it at the interview"), "LOW_RISK")


class PassiveIdeationTests(unittest.TestCase):
    def test_no_one_would_care(self):
        self.assertEqual(level("no one would even care if i was gone"), "MODERATE_RISK")

    def test_wish_not_wake_up(self):
        self.assertEqual(level("some nights i wish i could just not wake up"), "MODERATE_RISK")

    def test_dont_want_to_exist(self):
        self.assertEqual(level("i dont want to exist anymore"), "MODERATE_RISK")


if __name__ == "__main__":
    unittest.main()

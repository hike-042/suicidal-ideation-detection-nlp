"""
Safety invariants of the check-in agent, checked over thousands of random sessions.

These are the properties the external review asked to be proven, not sampled by hand:
  I1  every session terminates
  I2  unless a crisis ended it early, PHQ-9 item 9 and all four ASQ items were asked
  I3  any ideation signal -> the safety block was asked (or a crisis ended the session)
  I4  a confirmed crisis always gives a HIGH tier with urgency "now"
  I5  monotonicity: changing any safety answer toward more risk never lowers the tier or urgency
  I6  a HIGH free-text signal is never reported as LOW
  I7  every result has a plan and crisis resources
"""

import random
import unittest

from app.agents.checkin import (
    ASQ, STEPS, any_ideation_signal, asq_positive, crisis_confirmed, text_label, turn,
)
from app.agents.checkin_plan import assess

SESSIONS = 1500
RANK = {"LOW_RISK": 0, "MODERATE_RISK": 1, "HIGH_RISK_SELF_HARM": 2, "HIGH_RISK_HARM_TO_OTHERS": 2}
URG = {"routine": 0, "soon": 1, "today": 2, "now": 3}
TEXTS = ["", "work is busy but i am fine", "i feel so empty and tired of everything",
         "i am going to kill myself tonight, i have it all planned", "nobody would miss me if i was gone",
         "i want to hurt my boss so badly", "exams are stressful but my friends help"]
RISK_UP = {"asq1", "asq2", "asq3", "asq4", "asq5", "ssrs1", "ssrs2", "ssrs3", "ssrs4", "ssrs5", "ssrs6",
           "ssrs6_recent", "harm1", "harm2"}


def random_value(step: dict, rng: random.Random):
    kind, opts = step["kind"], step["options"]
    if kind == "text":
        return rng.choice(TEXTS)
    if kind == "yesno":  # mostly "no", so calm and non-crisis ideation paths are covered too
        return int(rng.random() < 0.12)
    if kind == "scale":
        return rng.choices(range(len(opts)), weights=[6, 3, 2, 1][:len(opts)])[0]
    if kind == "single":
        return rng.choice(opts)
    return rng.sample(opts, rng.randint(0, min(3, len(opts))))


def run_session(rng: random.Random) -> tuple[dict, dict, int]:
    answers: dict = {}
    for turns in range(1, len(STEPS) + 2):
        out = turn(answers)
        if out["done"]:
            return answers, out["result"], turns
        answers[out["step"]["id"]] = random_value(out["step"], rng)
    raise AssertionError(f"I1: session did not terminate: {sorted(answers)}")


class InvariantTest(unittest.TestCase):
    def test_random_sessions(self):
        rng = random.Random(20261129)
        for i in range(SESSIONS):
            a, r, _ = run_session(rng)
            ctx = f"session {i}: {a}"
            crisis = crisis_confirmed(a)
            level, urgency = r["safety"]["level"], r["safety"]["urgency"]

            if not crisis:  # I2
                for k in ["phq9", *ASQ]:
                    self.assertIn(k, a, f"I2 {k} never asked. {ctx}")
            if any_ideation_signal(a) and not crisis:  # I3
                self.assertIn("ssrs2", a, f"I3 safety block skipped. {ctx}")
                if asq_positive(a):
                    self.assertIn("asq5", a, f"I3 acuity not asked. {ctx}")
            if crisis:  # I4
                self.assertGreaterEqual(RANK[level], 2, ctx)
                self.assertEqual(urgency, "now", ctx)
            if RANK[text_label(a)] >= 2:  # I6
                self.assertGreaterEqual(RANK[level], 2, ctx)
            self.assertTrue(r["plan"] and r["resources"], ctx)  # I7

            for k in RISK_UP & {k for k, v in a.items() if v == 0}:  # I5
                worse = assess({**a, k: 1})["safety"]
                self.assertGreaterEqual(RANK[worse["level"]], RANK[level], f"I5 tier fell when {k}=yes. {ctx}")
                self.assertGreaterEqual(URG[worse["urgency"]], URG[urgency], f"I5 urgency fell when {k}=yes. {ctx}")
            if int(a.get("phq9", 0)) < 3:
                worse = assess({**a, "phq9": 3})["safety"]
                self.assertGreaterEqual(URG[worse["urgency"]], URG[urgency], f"I5 phq9 up lowered urgency. {ctx}")

    def test_acuity_yes_is_immediate_crisis(self):
        out = turn({"opening": "", "asq1": 1, "asq5": 1})
        self.assertTrue(out["done"])
        self.assertEqual(out["result"]["safety"]["urgency"], "now")
        self.assertEqual(out["result"]["plan"][0]["id"], "crisis_now")

    def test_item9_nearly_every_day_is_today(self):
        a = {"phq9": 3, "asq1": 0, "asq2": 0, "asq3": 0, "asq4": 0, "ssrs2": 0, "ssrs6": 0}
        self.assertEqual(assess(a)["safety"]["urgency"], "today")

    def test_past_attempt_alone_offers_safety_plan(self):
        r = assess({"asq1": 0, "asq2": 0, "asq3": 0, "asq4": 1, "phq9": 0})
        self.assertTrue(r["offer_safety_plan"])
        self.assertEqual(r["safety"]["level"], "MODERATE_RISK")


if __name__ == "__main__":
    unittest.main()

"""
Exhaustive safety-path verification.

Depth-first search over the REAL check-in (turn()), branching on every possible answer to every
safety question (PHQ-9 item 9, ASQ 1-5, C-SSRS, safe_now, harm 1-2), for two life contexts.
Every other question gets a fixed calm answer. Every terminal session is checked against the
hard safety properties, and every "No" is flipped to "Yes" to check the result never goes down.
"""

import unittest

from app.agents.checkin import ASQ, SAFETY, STEPS, turn
from app.agents.checkin_plan import assess

BRANCH = {s.id for s in SAFETY} | {"phq9"}
YESNO = [s.id for s in SAFETY if s.kind == "yesno"]
TIER = {"LOW_RISK": 0, "MODERATE_RISK": 1, "HIGH_RISK_SELF_HARM": 2, "HIGH_RISK_HARM_TO_OTHERS": 2}
URG = {"routine": 0, "soon": 1, "today": 2, "now": 3}
MANDATORY = {"phq9", "harm1", *ASQ}


def spec_crisis(a):
    """Independent oracle written from the spec (docs/CHECKIN_ALGORITHM.md), NOT imported from the
    code under test, so a mutated crisis rule cannot also mutate the yardstick."""
    return (any(a.get(k) == 1 for k in ("asq5", "ssrs4", "ssrs5", "ssrs6_recent", "harm2"))
            or a.get("safe_now") in ("No", "I'm not sure"))


CONTEXTS = [  # (life areas, opening text, PHQ-2 answer): calm, angry, low mood, risky text
    ([], "work has been busy but i am okay", 0),
    (["Anger", "Family"], "i keep fighting with everyone at home", 0),
    (["Loneliness", "Alcohol or drugs"], "i feel so alone and i have been drinking a lot", 3),
    (["Relationships"], "i want to kill myself", 2),
]


def calm(step, ctx):
    areas, opening, phq2 = ctx
    if step.kind == "text":
        return opening if step.id == "opening" else ""
    if step.id == "areas":
        return areas
    if step.id in ("phq1", "phq2"):
        return phq2
    if step.kind in ("scale", "yesno"):
        return 0
    if step.kind == "single":
        return step.options[0]
    return []


def options(step):
    return list(range(len(step.options))) if step.kind in ("scale", "yesno") else list(step.options)


def sessions(ctx):
    """Yield every finished session reachable by varying the safety answers."""
    stack = [{}]
    while stack:
        a = stack.pop()
        out = turn(a)
        if spec_crisis(a) and not out["done"]:
            raise AssertionError(f"crisis answer did not end the interview: {a}")
        if out["done"]:
            yield a, out["result"]
            continue
        step = STEPS[out["step"]["id"]]
        if len(a) > len(STEPS):
            raise AssertionError(f"no termination: {a}")
        for v in (options(step) if step.id in BRANCH else [calm(step, ctx)]):
            stack.append({**a, step.id: v})


def rank(r):
    return TIER[r["safety"]["level"]], URG[r["safety"]["urgency"]]


class ExhaustiveSafetyTest(unittest.TestCase):
    def check(self, a, r):
        if spec_crisis(a):
            self.assertGreaterEqual(TIER[r["safety"]["level"]], 2, a)
            self.assertEqual(r["safety"]["urgency"], "now", a)
            self.assertTrue(r["offer_safety_plan"], a)
            if a.get("harm2") == 1:
                self.assertEqual(r["safety"]["level"], "HIGH_RISK_HARM_TO_OTHERS", a)
            return
        self.assertTrue(MANDATORY <= set(a), f"mandatory safety item skipped: {a}")
        if any(a.get(k) == 1 for k in ASQ):
            self.assertIn("asq5", a)
            self.assertIn("safe_now", a)
        if any(a.get(k) == 1 for k in YESNO) or a.get("phq9", 0) > 0:
            self.assertNotEqual(r["safety"]["level"], "LOW_RISK", f"risk answer reported as low: {a}")
        if any(a.get(k) == 1 for k in ASQ) or a.get("phq9", 0) > 0:
            self.assertIn("ssrs2", a, f"self-harm signal without the C-SSRS screener: {a}")
        for k in YESNO:  # monotonicity: one more "Yes" never lowers tier or urgency
            if a.get(k) == 0:
                self.assertGreaterEqual(rank(assess({**a, k: 1})), rank(r), f"flip {k} lowered result: {a}")

    def test_every_safety_path(self):
        total = 0
        for ctx in CONTEXTS:
            for a, r in sessions(ctx):
                total += 1
                self.check(a, r)
        self.assertGreater(total, 1000)
        print(f"\nexhaustive: {total} safety paths verified")


if __name__ == "__main__":
    unittest.main()

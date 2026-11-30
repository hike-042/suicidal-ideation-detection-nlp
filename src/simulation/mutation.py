"""
Mutation testing for the check-in's safety logic.

Each mutant is one deliberate, safety-relevant defect (a dropped crisis trigger, a gated universal
question, a weakened threshold...). The project is copied to .mutants/work, the mutant is applied
to the COPY, and the safety test suite runs there. A mutant the suite does not catch "survives"
and points at a missing test. The real source files are never modified.

Usage: python -m src.simulation.mutation        (writes docs/MUTATION_REPORT.md)
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".mutants" / "work"
SUITE = ["tests/test_checkin.py", "tests/test_checkin_invariants.py", "tests/test_safety_exhaustive.py",
         "tests/test_simulation.py"]
C, P = "app/agents/checkin.py", "app/agents/checkin_plan.py"

# (id, file, original text, mutated text, what the defect means)
MUTANTS = [
    ("M01", C, 'return (_yes(a, "asq5") or ', 'return (', "acuity 'thoughts right now' no longer stops the session"),
    ("M02", C, 'a.get("safe_now") in ("No", "I\'m not sure")', 'a.get("safe_now") == "No"', "'not sure if safe' treated as safe"),
    ("M03", C, ' or _yes(a, "ssrs6_recent")', '', "recent attempt is no longer a crisis"),
    ("M04", C, ' or _yes(a, "harm2"))', ')', "plan to hurt someone no longer a crisis"),
    ("M05", C, 'return (int(a.get("phq9", 0) or 0) > 0\n', 'return (int(a.get("phq9", 0) or 0) > 1\n', "PHQ-9 item 9 'several days' ignored by the screener gate"),
    ("M06", C, "return any(_yes(a, k) for k in ASQ)", "return all(_yes(a, k) for k in ASQ)", "ASQ positive needs all four yes"),
    ("M07", C, 'MOOD = [_phq(1), _phq(2), _phq(9)]', 'MOOD = [_phq(1), _phq(2), _phq(9, phq2_positive)]', "item 9 gated on PHQ-2 (can be skipped)"),
    ("M08", C, '"Your safety", YES_NO, _ASQ_HINT),', '"Your safety", YES_NO, _ASQ_HINT, ask_if=phq2_positive),', "ASQ 1 no longer universal"),
    ("M09", C, '"Have you ever tried to kill yourself?", "Your safety", YES_NO),',
     '"Have you ever tried to kill yourself?", "Your safety", YES_NO, ask_if=phq2_positive),', "past-attempt question gated on mood"),
    ("M10", C, '"Your safety", YES_NO),\n    Step("harm2"', '"Your safety", YES_NO, ask_if=harm_gate),\n    Step("harm2"', "harm question gated on Anger again"),
    ("M11", C, 'ask_if=lambda a: _yes(a, "ssrs1") or _yes(a, "ssrs2") or asq_positive(a)),', 'ask_if=lambda a: _yes(a, "ssrs2")),', "safe_now only after active thoughts"),
    ("M12", C, "        return OPENING + SAFETY + LIFE + MOOD + WORRY + CLOSING\n    if any",
     "        return OPENING + LIFE + MOOD + WORRY + SAFETY + CLOSING\n    if any", "strong signal no longer moves safety questions first"),
    ("M13", C, "    if crisis_confirmed(a):\n        return None\n", "", "crisis no longer ends the interview"),
    ("M14", P, "    if tl != LOW:\n", "    if tl == HIGH_SELF:\n", "moderate text signal ignored"),
    ("M15", P, '    if _yes(a, "asq4"):\n        votes.append((MODERATE, "a past suicide attempt"))\n', "", "past attempt adds no risk"),
    ("M16", P, '    if int(a.get("phq9", 0) or 0) > 0:\n        votes.append', '    if int(a.get("phq9", 0) or 0) > 1:\n        votes.append', "item 9 'several days' adds no risk"),
    ("M17", P, ' or int(a.get("phq9", 0) or 0) == 3:', ':', "item 9 'nearly every day' no longer urgent today"),
    ("M18", P, "    if _yes(a, \"harm2\"):\n        level = HIGH_OTHERS", "    if False:\n        level = HIGH_OTHERS", "violence plan loses its own pathway"),
    ("M19", P, 'return has_ideation(a) or _yes(a, "asq4") or _yes(a, "ssrs6")', 'return has_ideation(a)', "past attempt no longer offers a safety plan"),
    ("M20", P, '    if _RANK[level] >= 2:\n        urgency = "now"', '    if _RANK[level] >= 3:\n        urgency = "now"', "HIGH risk no longer urgent now"),
    ("M21", P, '"ssrs1", "ssrs2", "ssrs3", "asq1", "asq2", "asq3"', '"ssrs2", "ssrs3", "asq3"', "passive wish to be dead adds no risk"),
]


def fresh_copy() -> None:
    if WORK.exists():
        shutil.rmtree(WORK)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "e2e")
    for d in ("app", "src", "tests"):
        shutil.copytree(ROOT / d, WORK / d, ignore=ignore)


def run_suite() -> bool:
    """True when the suite passes (so the mutant survived)."""
    r = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *SUITE],
                       cwd=WORK, capture_output=True, text=True)
    return r.returncode == 0


def main() -> None:
    fresh_copy()
    if not run_suite():
        raise SystemExit("baseline suite fails on the unmutated copy; fix that first")
    rows = []
    for mid, rel, old, new, meaning in MUTANTS:
        path = WORK / rel
        src = path.read_text(encoding="utf-8")
        if src.count(old) != 1:
            raise SystemExit(f"{mid}: anchor not found exactly once in {rel}; update the mutant")
        path.write_text(src.replace(old, new), encoding="utf-8")
        t = time.time()
        survived = run_suite()
        path.write_text(src, encoding="utf-8")
        rows.append((mid, meaning, survived, time.time() - t))
        print(f"{mid} {'SURVIVED' if survived else 'killed  '} {meaning}")
    killed = sum(not s for _, _, s, _ in rows)
    lines = ["# Mutation testing report", "", "Generated by `python -m src.simulation.mutation`. Each mutant is one "
             "deliberate safety defect applied to a copy of the code; the safety suite must fail.", "",
             f"Mutation score: **{killed}/{len(rows)}** killed.", "", "| Mutant | Defect | Result |", "|---|---|---|"]
    lines += [f"| {m} | {d} | {'**SURVIVED**' if s else 'killed'} |" for m, d, s, _ in rows]
    (ROOT / "docs" / "MUTATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.rmtree(WORK.parent)
    print(f"\nscore {killed}/{len(rows)}")


if __name__ == "__main__":
    main()

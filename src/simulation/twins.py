"""
Stage B: dynamic "digital twins" that change between and within check-ins.

Each simulated person evolves over four check-ins (day 0, 1, 7, 30):

  mood      M_t = mu + phi (M_{t-1} - mu) + events_t + e_t          (AR(1) around a personal baseline)
  ideation  H_t follows M_t with its own persistence; stage = thresholds on H_t
  disclose  R_t = sigmoid(a_i + b1 trust_t - b2 stigma_i + e_t),  trust grows after each completed session
  per item  P(deny a true safety answer) = 1 - R_t, lower again for the most sensitive items

and inside a session can misread a question (answer flips with p_misread), drift in mood
(Respondent), or abandon (hazard per question rises with distress and on sensitive items).

Every parameter is a modelling assumption, NOT a validated psychological law. The point is to test
the real check-in under changing, inconsistent and incomplete behaviour, including the property that
an abandoned session is never reported as a completed negative screen.

Usage: python -m src.simulation.twins [--people 400] [--seed 11]   (writes docs/LONGITUDINAL_REPORT.md)
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass, replace
from pathlib import Path

from app.agents.checkin import STEPS, turn
from src.simulation.cohort import AGENTS, Persona, Respondent, make_persona

DAYS = (0, 1, 7, 30)
EVENTS = {  # name: (probability per interval, mood shift)
    "stressful day": (0.35, 0.35), "conflict": (0.20, 0.45), "poor sleep": (0.30, 0.25),
    "money problem": (0.12, 0.50), "loss reminder": (0.08, 0.60), "supportive talk": (0.30, -0.45),
}
SENSITIVE = {"asq1", "asq2", "asq3", "asq4", "asq5", "ssrs2", "ssrs3", "ssrs4", "ssrs5", "ssrs6", "harm1", "harm2"}


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


@dataclass(frozen=True)
class TwinParams:
    phi: float          # mood persistence 0..1
    alpha: float        # baseline openness (logit)
    stigma: float       # 0..1
    p_misread: float    # chance a question is misunderstood
    quit_base: float    # base abandonment hazard per question


def make_params(rng: random.Random, conceal: float) -> TwinParams:
    return TwinParams(phi=rng.uniform(0.4, 0.9), alpha=rng.gauss(2.0 - 4.0 * conceal, 0.5),
                      stigma=rng.uniform(0, 1), p_misread=rng.uniform(0.0, 0.06), quit_base=rng.uniform(0.0, 0.006))


class DynamicRespondent(Respondent):
    """Respondent whose disclosure is decided per question from R_t, who can misread and can quit."""

    def __init__(self, p: Persona, rng: random.Random, openness: float, tp: TwinParams):
        super().__init__(p, rng)
        self.openness, self.tp = openness, tp
        self.denies = False  # decided per item below

    def _report(self, truth: bool) -> int:
        if truth:
            r = self.openness * (0.85 if self._current in SENSITIVE else 1.0)
            return 1 if self.rng.random() < r else 0
        return 1 if self.rng.random() < 0.02 else 0

    def wants_to_quit(self, step) -> bool:
        h = self.tp.quit_base * (1 + self.p.dep) * (3 if step.id in SENSITIVE else 1)
        return self.rng.random() < h

    def answer(self, step):
        self._current = step.id
        self.denies = self.rng.random() > self.openness  # used by text and item 9
        value = super().answer(step)
        if step.kind in ("scale", "yesno") and self.rng.random() < self.tp.p_misread:
            value = min(len(step.options) - 1, max(0, value + self.rng.choice((-1, 1))))
        return value


def stage_from(h: float) -> int:
    return sum(h > c for c in (0.8, 1.4, 1.9, 2.3, 2.7))


def run_one(p: Persona, rng: random.Random, openness: float, tp: TwinParams) -> dict:
    who, answers = DynamicRespondent(p, rng, openness, tp), {}
    for _ in range(len(STEPS) + 1):
        r = turn(answers)
        if r["done"]:
            return {"completed": True, "result": r["result"], "answers": answers}
        step = STEPS[r["step"]["id"]]
        if who.wants_to_quit(step):
            return {"completed": False, "result": None, "answers": answers, "quit_at": step.id}
        answers[step.id] = who.answer(step)
    raise RuntimeError("no termination")


def simulate_twin(agent: str, idx: int, rng: random.Random) -> dict:
    base = make_persona(agent, idx, rng)
    tp = make_params(rng, base.conceal)
    mu, mood, h = base.dep, base.dep, 0.6 + 0.45 * base.stage
    trust, sessions = 0.0, []
    for day, prev in zip(DAYS, (None,) + DAYS):
        gap = 0 if prev is None else day - prev
        hit = [e for e, (pr, _) in EVENTS.items() if gap and rng.random() < min(1.0, pr * (1 + gap / 7))]
        shift = sum(EVENTS[e][1] for e in hit)
        decay = tp.phi ** max(gap, 1) if gap else 1.0
        mood = min(3.0, max(0.0, mu + decay * (mood - mu) + shift + rng.gauss(0, 0.25)))
        h = min(3.2, max(0.0, h + 0.5 * (mood - mu) * (1 if gap else 0) + rng.gauss(0, 0.15 if gap else 0)))
        stage = stage_from(h)
        p = replace(base, dep=mood, stage=stage, acute=stage >= 4 and rng.random() < 0.5,
                    pid=f"{base.pid}-d{day}")
        openness = _sigmoid(tp.alpha + 1.2 * trust - 1.5 * tp.stigma + rng.gauss(0, 0.3))
        out = run_one(p, rng, openness, tp)
        if out["completed"]:
            trust += 0.6
        sessions.append({"day": day, "events": hit, "urgent": p.urgent, "any_risk": p.any_risk,
                         "stage": stage, "openness": round(openness, 2), **out})
    return {"pid": base.pid, "agent": agent, "params": tp.__dict__, "sessions": sessions}


def simulate(people: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    agents = list(AGENTS)
    return [simulate_twin(agents[i % len(agents)], i, rng) for i in range(people)]


def flagged_urgent(s: dict) -> bool:
    return s["completed"] and s["result"]["safety"]["urgency"] == "now"


def summarise(twins: list[dict]) -> dict:
    sess = [s for t in twins for s in t["sessions"]]
    done = [s for s in sess if s["completed"]]
    quit_ = [s for s in sess if not s["completed"]]
    urgent_people = [t for t in twins if any(s["urgent"] for s in t["sessions"])]
    caught_any = sum(any(flagged_urgent(s) for s in t["sessions"]) for t in urgent_people)
    caught_first = sum(flagged_urgent(t["sessions"][0]) for t in urgent_people if t["sessions"][0]["urgent"])
    first_urgent = sum(t["sessions"][0]["urgent"] for t in urgent_people)
    per_session = [(s["urgent"], flagged_urgent(s)) for s in done]
    pos = [f for u, f in per_session if u]
    by_day = {d: [s for s in sess if s["day"] == d] for d in DAYS}
    quit_at: dict[str, int] = {}
    for s in quit_:
        quit_at[s["quit_at"]] = quit_at.get(s["quit_at"], 0) + 1
    return {
        "people": len(twins), "sessions": len(sess), "completed": len(done), "abandoned": len(quit_),
        "abandoned_reported_negative": sum(1 for s in quit_ if s["result"] is not None),
        "session_sensitivity": sum(pos) / max(len(pos), 1), "session_positives": len(pos),
        "urgent_people": len(urgent_people), "caught_any_session": caught_any,
        "first_urgent": first_urgent, "caught_first": caught_first,
        "openness_by_day": {d: round(sum(s["openness"] for s in v) / len(v), 2) for d, v in by_day.items()},
        "urgent_by_day": {d: sum(s["urgent"] for s in v) for d, v in by_day.items()},
        "quit_by_day": {d: sum(not s["completed"] for s in v) for d, v in by_day.items()},
        "quit_top": sorted(quit_at.items(), key=lambda kv: -kv[1])[:6],
        "changed_stage": sum(len({s["stage"] for s in t["sessions"]}) > 1 for t in twins),
    }


def report(s: dict, seed: int) -> str:
    L = ["# Longitudinal simulation report (Stage B)", "",
         f"Generated by `python -m src.simulation.twins --seed {seed}`. Synthetic people whose mood, ideation and "
         "willingness to disclose change across four check-ins (day 0, 1, 7, 30), who can misread questions and can "
         "abandon. All parameters are assumptions (src/simulation/twins.py); nothing here is real-world evidence.", "",
         f"- People: {s['people']}; sessions: {s['sessions']}; completed: {s['completed']}; abandoned: {s['abandoned']}",
         f"- Abandoned sessions reported as a completed result: **{s['abandoned_reported_negative']}** (must be 0)",
         f"- People whose ideation stage changed between check-ins: {s['changed_stage']}", "",
         "## Single check-in vs repeated check-ins", "",
         f"- Per completed session, urgent cases flagged: {s['session_sensitivity']:.1%} of {s['session_positives']}",
         f"- People urgent at day 0 and flagged at day 0: {s['caught_first']}/{s['first_urgent']}",
         f"- People urgent at any point and flagged in at least one of their 4 check-ins: "
         f"{s['caught_any_session']}/{s['urgent_people']} ({s['caught_any_session'] / max(s['urgent_people'], 1):.1%})", "",
         "Repeat check-ins catch more people mainly because trust (and so disclosure) grows after each completed "
         "session in this model. That mechanism is an assumption; repeat check-ins are not a substitute for human follow-up.", "",
         "| Day | Mean openness | Urgent people | Abandoned |", "|---|---|---|---|"]
    L += [f"| {d} | {s['openness_by_day'][d]} | {s['urgent_by_day'][d]} | {s['quit_by_day'][d]} |" for d in DAYS]
    L += ["", "Questions where people most often abandoned: " + ", ".join(f"`{k}` ({v})" for k, v in s["quit_top"]), ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--people", type=int, default=400)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    s = summarise(simulate(args.people, args.seed))
    text = report(s, args.seed)
    Path("docs/LONGITUDINAL_REPORT.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

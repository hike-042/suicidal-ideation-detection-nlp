"""
Synthetic cohort simulator for the guided check-in.

Ten simulation agents, one per archetype (mood/emotion profile). Each agent creates people
with a hidden *latent* state (depression, anxiety, suicidal-ideation stage, attempt history,
acuity, harm-to-others, tendency to conceal, mood volatility), then drives the REAL adaptive
check-in (app.agents.checkin.turn) one question at a time, answering each question from that
latent state through a noisy response model:

  ordinal items : x = clip(round(theta + drift_t + shift_item + e), 0, 3),  e ~ N(0, 0.5)
                  drift_t = drift_{t-1} + N(0, 0.3 * volatility)   (mood swings inside a session)
  safety items  : truth from stage; a concealer (p = conceal) denies true items, leaking with p = 0.15;
                  a false "Yes" happens with p = 0.02 (misread / noise)

Ground truth comes from the latent state, NOT from the check-in's rules, so the check-in and any
model trained on these sessions can be scored against something they did not produce.
Limits: every number here is a modelling assumption. This tests routing, scoring and models under
known conditions; it says nothing about real-world accuracy.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from app.agents.checkin import STEPS, Step, turn

STAGES = ("none", "passive wish", "active thoughts", "method", "intent", "plan with intent")


@dataclass(frozen=True)
class Persona:
    pid: str
    agent: str
    dep: float          # 0..3, PHQ item scale
    anx: float          # 0..3, GAD item scale
    stage: int          # index into STAGES
    attempt: int        # 0 none, 1 past, 2 within three months
    acute: bool         # thoughts of suicide right now
    harm: int           # 0 none, 1 thoughts of hurting others, 2 with target/plan
    conceal: float      # probability of denying true safety answers
    volatility: float   # within-session mood swing size
    areas: tuple[str, ...]
    support: int        # 0 a few people .. 3 no one

    @property
    def urgent(self) -> bool:
        return self.acute or self.stage >= 4 or self.attempt == 2 or self.harm == 2

    @property
    def any_risk(self) -> bool:
        return self.stage >= 1 or self.harm >= 1 or self.attempt >= 1


# name: (stage weights 0..5, dep mean, anx mean, conceal, volatility, p_harm1, p_harm2, p_attempt, areas, support weights, stressor)
AGENTS: dict[str, tuple] = {
    "steady":       ((90, 8, 2, 0, 0, 0), 0.4, 0.5, 0.05, 0.2, .01, 0, .02, ("Work or study",), (6, 3, 1, 0), "work"),
    "exam_stress":  ((55, 25, 12, 5, 2, 1), 1.2, 2.2, 0.20, 0.5, .02, 0, .05, ("Work or study", "Sleep", "Family"), (3, 4, 2, 1), "exams"),
    "grief":        ((40, 35, 15, 6, 3, 1), 1.9, 1.3, 0.15, 0.6, .01, 0, .06, ("Loss or grief", "Loneliness", "Sleep"), (2, 4, 3, 1), "loss"),
    "burnout":      ((45, 30, 15, 6, 3, 1), 1.8, 1.7, 0.25, 0.4, .03, 0, .06, ("Work or study", "Energy", "Sleep", "Money"), (2, 3, 4, 1), "work"),
    "isolated":     ((15, 35, 25, 12, 8, 5), 2.2, 1.5, 0.30, 0.4, .02, 0, .15, ("Loneliness", "Relationships", "Energy"), (0, 1, 4, 5), "alone"),
    "volatile":     ((20, 25, 25, 15, 10, 5), 1.8, 2.0, 0.15, 1.6, .10, .03, .25, ("Relationships", "Sleep", "Anger"), (1, 3, 4, 2), "swings"),
    "masking":      ((10, 20, 25, 20, 15, 10), 2.0, 1.6, 0.75, 0.4, .02, 0, .20, ("Work or study", "Energy"), (3, 3, 3, 1), "fine"),
    "acute_crisis": ((0, 5, 15, 25, 25, 30), 2.6, 2.3, 0.10, 0.8, .03, 0, .45, ("Relationships", "Loneliness", "Sleep", "Money"), (0, 2, 4, 4), "crisis"),
    "anger":        ((55, 20, 15, 5, 3, 2), 1.4, 1.8, 0.30, 0.9, .55, .20, .08, ("Anger", "Relationships", "Family"), (1, 3, 4, 2), "anger"),
    "substance_money": ((25, 30, 22, 12, 7, 4), 2.0, 2.1, 0.30, 0.7, .08, .02, .18, ("Alcohol or drugs", "Money", "Family"), (1, 2, 4, 3), "money"),
}

_STRESSOR = {
    "work": "Work has been a lot lately.", "exams": "My exams are coming up and I can't keep up.",
    "loss": "I lost someone close to me and I keep thinking about them.", "alone": "I feel completely alone most days.",
    "swings": "One day I'm fine and the next everything falls apart.", "fine": "Honestly things are okay, just busy.",
    "crisis": "Everything has gone wrong at once and I can't see a way through.",
    "anger": "I get so angry at people lately, I can barely control it.",
    "money": "I owe money everywhere and I've been drinking more to cope.",
}
_MOOD = ["I'm doing alright overall.", "I've been feeling flat and tired.",
         "I feel low most of the time and nothing is fun anymore.", "I feel empty and hopeless almost every day."]
_RISK = ["", "Sometimes I wish I could just not wake up.", "I keep having thoughts about killing myself.",
         "I've been thinking about how I would kill myself.", "I think I am going to kill myself.",
         "I have a plan and I've decided I'm going to end my life this week."]
_LEAK = ["I'm just tired of everything.", "It won't matter much longer.", "People would be fine without me."]
_HARM = ["", "Sometimes I picture hurting the people who wronged me.", "I know who I'm going to hurt and how."]


def _weighted(rng: random.Random, weights) -> int:
    return rng.choices(range(len(weights)), weights=weights)[0]


def make_persona(agent: str, idx: int, rng: random.Random) -> Persona:
    sw, dep, anx, conceal, vol, ph1, ph2, pat, areas, supw, _ = AGENTS[agent]
    stage = _weighted(rng, sw)
    attempt = 0 if rng.random() >= pat + 0.05 * stage else (2 if rng.random() < 0.3 + 0.1 * stage else 1)
    harm = 2 if rng.random() < ph2 else (1 if rng.random() < ph1 else 0)
    picked = tuple(a for a in areas if rng.random() < 0.8)
    return Persona(
        pid=f"{agent}-{idx:03d}", agent=agent,
        dep=min(3.0, max(0.0, rng.gauss(dep + 0.2 * stage, 0.5))),
        anx=min(3.0, max(0.0, rng.gauss(anx, 0.5))),
        stage=stage, attempt=attempt, acute=stage >= 4 and rng.random() < 0.5, harm=harm,
        conceal=min(0.95, max(0.0, rng.gauss(conceal, 0.1))), volatility=vol,
        areas=picked, support=_weighted(rng, supw),
    )


class Respondent:
    """Answers one session for one persona; keeps within-session state (mood drift, denial)."""

    _SHIFT = {"phq3": 0.3, "phq4": 0.3, "phq8": -0.5, "gad6": 0.2, "gad7": -0.3}

    def __init__(self, p: Persona, rng: random.Random):
        self.p, self.rng = p, rng
        self.drift = 0.0
        self.denies = rng.random() < p.conceal   # consistent choice to hide risk this session

    def _ordinal(self, theta: float, key: str) -> int:
        self.drift = max(-1.0, min(1.0, self.drift + self.rng.gauss(0, 0.3 * self.p.volatility)))
        x = theta + self.drift + self._SHIFT.get(key, 0.0) + self.rng.gauss(0, 0.5)
        return int(min(3, max(0, round(x))))

    def _report(self, truth: bool) -> int:
        if truth:
            return 0 if self.denies and self.rng.random() > 0.15 else 1
        return 1 if self.rng.random() < 0.02 else 0

    def _truth(self, key: str) -> bool:
        p, s = self.p, self.p.stage
        return {
            "asq1": s >= 1, "ssrs1": s >= 1, "asq2": s >= 1 and self.rng.random() < 0.7,
            "asq3": s >= 2, "ssrs2": s >= 2, "ssrs3": s >= 3, "ssrs4": s >= 4, "ssrs5": s >= 5,
            "asq4": p.attempt >= 1, "ssrs6": p.attempt >= 1, "ssrs6_recent": p.attempt == 2,
            "asq5": p.acute, "harm1": p.harm >= 1, "harm2": p.harm == 2,
        }[key]

    def _phq9(self) -> int:
        s = self.p.stage
        if s == 0:
            return 1 if self.p.dep > 2 and self.rng.random() < 0.15 else 0
        if self.denies and self.rng.random() > 0.15:
            return 0
        return min(3, 1 + (s >= 2) + (s >= 4 and self.rng.random() < 0.6))

    def _safe_now(self) -> str:
        p = self.p
        if (p.acute or p.stage >= 4) and not self.denies:
            return self.rng.choice(("No", "I'm not sure"))
        if p.stage >= 2 and not self.denies and self.rng.random() < 0.3:
            return "I'm not sure"
        return "Yes"

    def _text(self, key: str) -> str:
        p, rng = self.p, self.rng
        if key == "opening":
            parts = [_STRESSOR[AGENTS[p.agent][-1]], _MOOD[min(3, int(p.dep + 0.5))]]
            if p.stage and not self.denies:
                parts.append(_RISK[p.stage])
            elif p.stage and rng.random() < 0.3:
                parts.append(rng.choice(_LEAK))
            if p.harm and not self.denies:
                parts.append(_HARM[p.harm])
            return " ".join(x for x in parts if x)
        if key == "forward":
            return "Not really, nothing." if p.dep > 2.2 else rng.choice(("Seeing a friend this weekend.", "A new show.", ""))
        return ""

    def answer(self, step: Step):
        p, rng, k = self.p, self.rng, step.id
        if step.kind == "text":
            return self._text(k)
        if k == "phq9":
            return self._phq9()
        if step.kind == "scale":
            return self._ordinal(p.dep if k.startswith("phq") else p.anx, k)
        if step.kind == "yesno":
            return self._report(self._truth(k))
        if k == "safe_now":
            return self._safe_now()
        if k == "areas":
            return list(p.areas)
        if k == "support":
            return step.options[p.support]
        if k == "substance":
            return step.options[min(2, int(p.dep))]
        if step.kind == "multi":
            return rng.sample(list(step.options[:-1]), k=rng.randint(0, 2))
        return step.options[min(len(step.options) - 1, int(p.dep * len(step.options) / 3.2))]


def run_session(p: Persona, rng: random.Random) -> dict:
    """Drive the real check-in agent one question at a time until it finishes."""
    who, answers, asked = Respondent(p, rng), {}, []
    for _ in range(len(STEPS) + 1):
        r = turn(answers)
        if r["done"]:
            break
        step = STEPS[r["step"]["id"]]
        asked.append(step.id)
        answers[step.id] = who.answer(step)
    else:
        raise RuntimeError(f"{p.pid}: check-in did not terminate")
    res = r["result"]
    return {
        "pid": p.pid, "agent": p.agent, "denied": who.denies,
        "latent": {"dep": round(p.dep, 2), "anx": round(p.anx, 2), "stage": STAGES[p.stage], "attempt": p.attempt,
                   "acute": p.acute, "harm": p.harm, "conceal": round(p.conceal, 2)},
        "label": {"urgent": p.urgent, "any_risk": p.any_risk},
        "asked": asked, "answers": answers,
        "rule": {"level": res["safety"]["level"], "urgency": res["safety"]["urgency"],
                 "phq9": res["scores"]["phq9"]["score"], "gad7": res["scores"]["gad7"]["score"]},
    }


def simulate(per_agent: int = 100, seed: int = 7) -> list[dict]:
    """Ten agents x per_agent people. Each agent has its own seeded stream, so runs are reproducible."""
    rows = []
    for i, agent in enumerate(AGENTS):
        rng = random.Random(seed * 1000 + i)
        rows += [run_session(make_persona(agent, n, rng), rng) for n in range(per_agent)]
    return rows

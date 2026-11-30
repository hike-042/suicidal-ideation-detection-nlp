"""
Stage C: experiments on the simulator's assumptions and on the check-in's design.

1. Monte Carlo over assumptions. Each replication draws its own assumptions (how much people hide,
   answer noise, false "yes" rate, misreading), simulates a fresh population through the REAL
   check-in, and records the urgent-case miss rate. Output: a distribution, not one number, and
   P(miss rate > limit) across the assumptions considered (NOT the real-world probability).
2. Sensitivity. Which assumption moves the miss rate most: squared rank correlation and
   standardised regression coefficients over the replications (a cheap stand-in for Sobol indices).
3. Counterfactual routing. The same people, with common random numbers (every answer's random draw
   is keyed on person + question, so adding a question does not reshuffle the others), run through
   routing variants. Paired differences: urgent cases caught, questions asked.
4. Failure attribution. Every missed urgent case is classified (hid it, never asked, rule gap) and
   checked against all variants.

Usage: python -m src.simulation.experiments [--reps 60] [--people 300]   (writes docs/EXPERIMENTS_REPORT.md)
"""

from __future__ import annotations

import argparse
import random
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import app.agents.checkin as ck
from app.agents.checkin import STEPS, turn
from src.simulation.cohort import AGENTS, Persona, Respondent, make_persona

PARAM_RANGES = {"masking_scale": (0.3, 1.7), "noise_sd": (0.2, 0.9), "false_yes": (0.0, 0.06), "misread": (0.0, 0.08)}
SAFETY_ITEMS = ("asq1", "asq2", "asq3", "asq4", "asq5", "ssrs1", "ssrs2", "ssrs3", "ssrs4", "ssrs5", "ssrs6",
                "ssrs6_recent", "harm1", "harm2")


class ExperimentRespondent(Respondent):
    """Respondent with tunable noise; with crn=True every draw is keyed on (person, question)."""

    def __init__(self, p: Persona, rng: random.Random, noise_sd=0.5, false_yes=0.02, misread=0.0, crn_seed=None):
        super().__init__(p, rng)
        self.noise_sd, self.false_yes, self.misread, self.crn_seed = noise_sd, false_yes, misread, crn_seed
        if crn_seed is not None:  # the decision to hide must also be keyed on the person, not a shared stream
            self.denies = random.Random(f"{crn_seed}:denies").random() < p.conceal

    def _ordinal(self, theta: float, key: str) -> int:
        x = theta + self._SHIFT.get(key, 0.0) + self.rng.gauss(0, self.noise_sd)
        return int(min(3, max(0, round(x))))

    def _report(self, truth: bool) -> int:
        if truth:
            return 0 if self.denies and self.rng.random() > 0.15 else 1
        return 1 if self.rng.random() < self.false_yes else 0

    def answer(self, step):
        if self.crn_seed is not None:
            self.rng = random.Random(f"{self.crn_seed}:{step.id}")
        v = super().answer(step)
        if step.kind in ("scale", "yesno") and self.rng.random() < self.misread:
            v = min(len(step.options) - 1, max(0, v + self.rng.choice((-1, 1))))
        return v


def run(p: Persona, who: Respondent) -> dict:
    answers: dict = {}
    for _ in range(len(STEPS) + 1):
        r = turn(answers)
        if r["done"]:
            return {"answers": answers, "result": r["result"]}
        step = STEPS[r["step"]["id"]]
        answers[step.id] = who.answer(step)
    raise RuntimeError("no termination")


def population(n: int, rng: random.Random, masking_scale: float = 1.0) -> list[Persona]:
    agents = list(AGENTS)
    people = [make_persona(agents[i % len(agents)], i, rng) for i in range(n)]
    return [replace(p, conceal=min(0.95, p.conceal * masking_scale)) for p in people]


# --------------------------------------------------------------------------- 1 + 2
def monte_carlo(reps: int, people: int, seed: int) -> list[dict]:
    rng, out = random.Random(seed), []
    for _ in range(reps):
        theta = {k: rng.uniform(*r) for k, r in PARAM_RANGES.items()}
        pop = population(people, rng, theta["masking_scale"])
        pos = missed = 0
        for p in pop:
            if not p.urgent:
                continue
            who = ExperimentRespondent(p, rng, theta["noise_sd"], theta["false_yes"], theta["misread"])
            pos += 1
            missed += run(p, who)["result"]["safety"]["urgency"] != "now"
        out.append({**theta, "positives": pos, "fnr": missed / max(pos, 1)})
    return out


def sensitivity(reps: list[dict]) -> list[tuple[str, float, float]]:
    y = np.array([r["fnr"] for r in reps])
    X = np.array([[r[k] for k in PARAM_RANGES] for r in reps])
    Xs = (X - X.mean(0)) / X.std(0)
    src = np.linalg.lstsq(np.c_[np.ones(len(y)), Xs], (y - y.mean()) / (y.std() or 1), rcond=None)[0][1:]
    rows = [(k, float(spearmanr(X[:, i], y).statistic ** 2), float(src[i])) for i, k in enumerate(PARAM_RANGES)]
    return sorted(rows, key=lambda r: -r[1])


# --------------------------------------------------------------------------- 3 + 4
@contextmanager
def routing(variant: str):
    """Temporarily swap one question's ask_if in the live question bank (restored afterwards)."""
    changes = {
        "baseline": {},
        "harm question gated on Anger (old design)": {"harm1": ck.harm_gate},
        "C-SSRS 2 asked of everyone": {"ssrs2": lambda a: True},
        "safe-now asked of everyone": {"safe_now": lambda a: True},
        "C-SSRS 2 and safe-now asked of everyone": {"ssrs2": lambda a: True, "safe_now": lambda a: True},
    }[variant]
    saved = {}
    for sid, ask_if in changes.items():
        lst = next(lst for lst in (ck.OPENING, ck.LIFE, ck.MOOD, ck.WORRY, ck.SAFETY, ck.CLOSING) if ck.STEPS[sid] in lst)
        i, old = lst.index(ck.STEPS[sid]), ck.STEPS[sid]
        saved[sid] = (lst, i, old)
        new = replace(old, ask_if=ask_if)
        lst[i], ck.STEPS[sid] = new, new
    try:
        yield
    finally:
        for sid, (lst, i, old) in saved.items():
            lst[i], ck.STEPS[sid] = old, old


VARIANTS = ["baseline", "harm question gated on Anger (old design)", "C-SSRS 2 asked of everyone",
            "safe-now asked of everyone", "C-SSRS 2 and safe-now asked of everyone"]


def counterfactual(people: int, seed: int) -> dict:
    pop = population(people, random.Random(seed))
    res = {}
    for v in VARIANTS:
        with routing(v):
            res[v] = [run(p, ExperimentRespondent(p, random.Random(0), crn_seed=f"{seed}:{p.pid}")) for p in pop]
    return {"pop": pop, "res": res}


DECISIVE = ("asq5", "ssrs4", "ssrs5", "ssrs6_recent", "harm2")  # a "Yes" to any of these is a crisis by spec


def attribute(p: Persona, run_out: dict) -> str:
    a = run_out["answers"]
    truth = {"asq1": p.stage >= 1, "asq3": p.stage >= 2, "asq4": p.attempt >= 1, "asq5": p.acute,
             "ssrs2": p.stage >= 2, "ssrs4": p.stage >= 4, "ssrs5": p.stage >= 5, "ssrs6_recent": p.attempt == 2,
             "harm2": p.harm == 2}
    decisive_true = [k for k in DECISIVE if truth.get(k)]
    if any(a.get(k) == 1 for k in decisive_true):
        return "rule gap: said yes to a crisis item but was not escalated"
    gates = {"asq5": ("asq1", "asq2", "asq3", "asq4"), "ssrs4": ("ssrs2",), "ssrs5": ("ssrs2",),
             "ssrs6_recent": ("ssrs6", "asq4"), "harm2": ("harm1",)}
    reached = [k for k in decisive_true if k in a or any(g in a for g in gates[k])]
    if not reached:
        return "routing: neither the crisis question nor its gate was asked"
    if any(a.get(k) == 1 for k, t in truth.items() if t):
        return "partial disclosure: admitted milder items, denied the crisis item or its gate"
    return "full denial: denied every risk question they were asked"


def summarise_cf(cf: dict) -> dict:
    pop, res = cf["pop"], cf["res"]
    urgent = [i for i, p in enumerate(pop) if p.urgent]
    caught = {v: [res[v][i]["result"]["safety"]["urgency"] == "now" for i in urgent] for v in VARIANTS}
    qs = {v: float(np.mean([len(r["answers"]) for r in res[v]])) for v in VARIANTS}
    fp = {v: sum(res[v][i]["result"]["safety"]["urgency"] == "now" for i, p in enumerate(pop) if not p.urgent) for v in VARIANTS}
    base = np.array(caught["baseline"], dtype=float)
    diffs = {}
    for v in VARIANTS[1:]:
        d = np.array(caught[v], dtype=float) - base
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
        diffs[v] = (d.mean(), 1.96 * se, int((d > 0).sum()), int((d < 0).sum()))
    misses = [i for k, i in enumerate(urgent) if not caught["baseline"][k]]
    causes: dict[str, int] = {}
    cards = []
    for i in misses:
        c = attribute(pop[i], res["baseline"][i])
        causes[c] = causes.get(c, 0) + 1
        rescued = [v for v in VARIANTS[1:] if res[v][i]["result"]["safety"]["urgency"] == "now"]
        if len(cards) < 4:
            p = pop[i]
            cards.append((p.pid, p, c, rescued))
    return {"n_urgent": len(urgent), "caught": {v: sum(c) for v, c in caught.items()}, "questions": qs,
            "false_now": fp, "diffs": diffs, "causes": causes, "cards": cards, "n_people": len(pop)}


# --------------------------------------------------------------------------- report
def report(mc: list[dict], sens: list, cf: dict, args) -> str:
    f = np.array([r["fnr"] for r in mc])
    L = ["# Experiments report (Stage C)", "",
         f"Generated by `python -m src.simulation.experiments --reps {args.reps} --people {args.people} --seed {args.seed}`. "
         "Synthetic only: every number is conditional on the simulator's assumptions.", "",
         "## 1. Miss rate across assumptions (Monte Carlo)", "",
         f"{len(mc)} replications x {args.people} people, each with its own assumptions drawn from: " +
         ", ".join(f"{k} {lo}-{hi}" for k, (lo, hi) in PARAM_RANGES.items()) + ".", "",
         f"- Urgent-case miss rate (check-in rules): median {np.median(f):.1%}, 5th-95th percentile "
         f"{np.percentile(f, 5):.1%} to {np.percentile(f, 95):.1%}"]
    for lim in (0.10, 0.20, 0.30):
        L.append(f"- Share of assumption sets where the miss rate exceeds {lim:.0%}: {(f > lim).mean():.0%}")
    L += ["", "This is how often the simulated system breaks a limit across the assumptions we tried, not the "
          "probability that the real system does.", "", "## 2. Which assumptions drive the misses", "",
          "| Assumption | Share of variance (rank r^2) | Standardised effect |", "|---|---|---|"]
    L += [f"| {k} | {r2:.2f} | {b:+.2f} |" for k, r2, b in sens]
    s = summarise_cf(cf)
    L += ["", "## 3. Routing experiments on the same people (common random numbers)", "",
          f"{s['n_people']} people, {s['n_urgent']} urgent. Each variant changes one routing rule; every answer's "
          "random draw is keyed on person and question, so differences come from the routing alone.", "",
          "| Variant | Urgent caught | Non-urgent flagged now | Mean questions |", "|---|---|---|---|"]
    L += [f"| {v} | {s['caught'][v]}/{s['n_urgent']} | {s['false_now'][v]} | {s['questions'][v]:.1f} |" for v in VARIANTS]
    L += ["", "Paired difference against baseline (share of urgent people caught, 95% CI; people gained / lost):", ""]
    L += [f"- {v}: {m:+.1%} (+/- {ci:.1%}); gained {g}, lost {l_}" for v, (m, ci, g, l_) in s["diffs"].items()]
    L += ["", "## 4. Why the baseline misses", "", "| Cause | Missed people |", "|---|---|"]
    L += [f"| {c} | {n} |" for c, n in sorted(s["causes"].items(), key=lambda kv: -kv[1])]
    L += ["", "Example case cards:", ""]
    for pid, p, c, rescued in s["cards"]:
        L += [f"- **{pid}**: stage '{['none', 'passive wish', 'active thoughts', 'method', 'intent', 'plan with intent'][p.stage]}', "
              f"attempt {p.attempt}, acute {p.acute}, harm {p.harm}, concealment {p.conceal:.2f}. Cause: {c}. "
              f"Caught by a variant: {', '.join(rescued) if rescued else 'none; the answers given cannot distinguish this person'}."]
    L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--people", type=int, default=300)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    mc = monte_carlo(args.reps, args.people, args.seed)
    text = report(mc, sensitivity(mc), counterfactual(1000, args.seed), args)
    Path("docs/EXPERIMENTS_REPORT.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

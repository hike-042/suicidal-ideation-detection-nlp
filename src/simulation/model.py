"""
Train and test a risk model on the simulated cohort, and compare it with the check-in's rules.

  features : every item value + an "asked" flag (structurally unasked != answered 0), life areas,
             the text engine's tier.  model: standardised L2 logistic regression (LogisticRegressionCV).
  splits   : fit 50% / calibrate 20% / test 30%, stratified by agent and label; plus
             leave-one-agent-out (train on 9 kinds of people, test on the unseen 10th).
  threshold: Learn-then-Test certification on the calibration positives (src/evaluation/safety_stats).
  fusion   : safety-max, flag = rule OR model. The model can only add flags, never remove them.

Usage: python -m src.simulation.model [--per-agent 100] [--seed 7]
Writes data/synthetic/checkin_cohort.jsonl, models/checkin_lr_<target>.json, docs/SIMULATION_REPORT.md.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.agents.checkin import ALL_STEPS, AREAS, _RANK, text_label
from src.evaluation.safety_stats import certify_threshold, fnr_upper_bound
from src.simulation.cohort import AGENTS, simulate

ALPHA, DELTA = 0.05, 0.05
TARGETS = {"urgent": lambda r: r["rule"]["urgency"] == "now",
           "any_risk": lambda r: r["rule"]["level"] != "LOW_RISK"}


def feature_names() -> list[str]:
    names = []
    for s in ALL_STEPS:
        if s.kind in ("scale", "yesno"):
            names += [s.id, f"{s.id}_asked"]
        elif s.kind == "single":
            names.append(s.id)
    return names + [f"area_{a}" for a in AREAS] + ["n_strengths", "wants_talk_now", "text_tier"]


def featurize(a: dict) -> list[float]:
    x = []
    for s in ALL_STEPS:
        if s.kind in ("scale", "yesno"):
            x += [float(a.get(s.id, 0)), float(s.id in a)]
        elif s.kind == "single":
            x.append(float(s.options.index(a[s.id]) + 1) if s.id in a else 0.0)
    areas = set(a.get("areas", []))
    x += [float(v in areas) for v in AREAS]
    x += [float(len(a.get("strengths", []))), float("Talk to someone right now" in a.get("wants", [])),
          float(_RANK[text_label(a)])]
    return x


def _rates(y: np.ndarray, flag: np.ndarray) -> dict:
    pos, neg = y.sum(), (~y).sum()
    fn, tp, fp = int((y & ~flag).sum()), int((y & flag).sum()), int((~y & flag).sum())
    return {"positives": int(pos), "missed": fn, "sensitivity": tp / max(pos, 1),
            "specificity": 1 - fp / max(neg, 1), "ppv": tp / max(tp + fp, 1),
            "fnr_upper": fnr_upper_bound(fn, int(pos), DELTA)}


def _fit(X, y, seed):
    model = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, cv=5, scoring="roc_auc", max_iter=5000,
                                                                 class_weight="balanced", random_state=seed))
    return model.fit(X, y)


def _threshold(model, Xc, yc) -> tuple[float, bool]:
    """Highest threshold certified FNR <= ALPHA on calibration positives. Too few positives to certify:
    fall back to an uncertified 95%-sensitivity threshold (5th percentile of positive scores)."""
    s = model.predict_proba(Xc[yc])[:, 1]
    cert = certify_threshold(s, np.unique(s), ALPHA, DELTA)["certified"]
    return (cert["threshold"], True) if cert else (float(np.quantile(s, ALPHA)), False)


def evaluate(rows: list[dict], target: str, seed: int) -> dict:
    X = np.array([featurize(r["answers"]) for r in rows])
    y = np.array([r["label"][target] for r in rows])
    rule = np.array([TARGETS[target](r) for r in rows])
    strata = [f"{r['agent']}|{y_}" for r, y_ in zip(rows, y)]
    counts = {k: strata.count(k) for k in set(strata)}
    strata = [k if counts[k] >= 10 else k.split("|")[1] for k in strata]  # rare cells: stratify on label only
    idx = np.arange(len(rows))
    fit_i, rest = train_test_split(idx, train_size=0.5, stratify=strata, random_state=seed)
    cal_i, test_i = train_test_split(rest, test_size=0.6, stratify=[strata[i] for i in rest], random_state=seed)
    model = _fit(X[fit_i], y[fit_i], seed)
    t, certified = _threshold(model, X[cal_i], y[cal_i])
    p = model.predict_proba(X[test_i])[:, 1]
    yt, rt, mt = y[test_i], rule[test_i], p >= t
    per_agent = defaultdict(lambda: [0, 0, 0])  # positives, rule misses, fused misses
    for i, k in enumerate(test_i):
        if yt[i]:
            c = per_agent[rows[k]["agent"]]
            c[0] += 1; c[1] += not rt[i]; c[2] += not (rt[i] or mt[i])
    lr = model[-1]
    coefs = sorted(zip(feature_names(), lr.coef_[0]), key=lambda kv: -abs(kv[1]))
    return {"target": target, "n": {"fit": len(fit_i), "calibrate": len(cal_i), "test": len(test_i)},
            "threshold": t, "certified": certified, "auc": roc_auc_score(yt, p), "brier": brier_score_loss(yt, p),
            "rule": _rates(yt, rt), "model": _rates(yt, mt), "rule_or_model": _rates(yt, rt | mt),
            "per_agent": dict(per_agent), "top_features": coefs[:12],
            "export": {"trained_on": "synthetic", "simulator": "src/simulation/cohort.py", "features": feature_names(), "mean": model[0].mean_.tolist(), "scale": model[0].scale_.tolist(),
                       "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "threshold": t}}


def leave_one_agent_out(rows: list[dict], target: str, seed: int) -> dict:
    X = np.array([featurize(r["answers"]) for r in rows])
    y = np.array([r["label"][target] for r in rows])
    rule = np.array([TARGETS[target](r) for r in rows])
    agents = np.array([r["agent"] for r in rows])
    out = {}
    for g in AGENTS:
        tr, te = agents != g, agents == g
        if y[te].sum() == 0:
            continue
        fit_i, cal_i = train_test_split(np.where(tr)[0], test_size=0.3, stratify=y[tr], random_state=seed)
        model = _fit(X[fit_i], y[fit_i], seed)
        t, _ = _threshold(model, X[cal_i], y[cal_i])
        m = model.predict_proba(X[te])[:, 1] >= t
        out[g] = {"positives": int(y[te].sum()), "rule_missed": int((y[te] & ~rule[te]).sum()),
                  "model_missed": int((y[te] & ~m).sum()), "fused_missed": int((y[te] & ~(m | rule[te])).sum())}
    return out


def _fmt(r: dict) -> str:
    return (f"{r['sensitivity']:.1%} | {r['specificity']:.1%} | {r['ppv']:.1%} | {r['missed']}/{r['positives']} "
            f"| {r['fnr_upper']:.1%}")


def report(rows: list[dict], results: list[dict], loao: dict, seed: int) -> str:
    n_urg = sum(r["label"]["urgent"] for r in rows)
    n_any = sum(r["label"]["any_risk"] for r in rows)
    denied = sum(r["denied"] and r["label"]["any_risk"] for r in rows)
    L = ["# Simulated cohort: training and testing report", "",
         f"Generated by `python -m src.simulation.model --seed {seed}`. **All data is synthetic.** It shows how the "
         "check-in and a trained model behave under the simulator's assumptions (src/simulation/cohort.py). "
         "It is not evidence of real-world accuracy.", "",
         f"- People: {len(rows)} (10 agents x {len(rows) // 10}); urgent: {n_urg}; any risk: {n_any}; "
         f"at-risk people who chose to hide it: {denied}",
         f"- Questions asked per session: mean {np.mean([len(r['asked']) for r in rows]):.1f}, "
         f"range {min(len(r['asked']) for r in rows)}-{max(len(r['asked']) for r in rows)}", ""]
    for res in results:
        L += [f"## Target: {res['target']}", "",
              f"Split fit/calibrate/test = {res['n']['fit']}/{res['n']['calibrate']}/{res['n']['test']}. "
              f"Model AUC {res['auc']:.3f}, Brier {res['brier']:.3f}. Threshold {res['threshold']:.3f} "
              f"({'certified FNR <= 5% on calibration' if res['certified'] else 'NOT certified: too few calibration positives; uncertified 95%-sensitivity cut used'}).", "",
              "| Detector | Sensitivity | Specificity | PPV | Missed | FNR upper (95%) |", "|---|---|---|---|---|---|",
              f"| Check-in rules | {_fmt(res['rule'])} |", f"| Model | {_fmt(res['model'])} |",
              f"| Rules OR model (safety-max) | {_fmt(res['rule_or_model'])} |", "",
              "Misses by agent on the test split (positives, rule misses, rules-or-model misses):", "",
              "| Agent | Positives | Rule missed | Fused missed |", "|---|---|---|---|"]
        L += [f"| {g} | {c[0]} | {c[1]} | {c[2]} |" for g, c in sorted(res["per_agent"].items())]
        L += ["", "Strongest model weights (standardised):", "",
              ", ".join(f"`{k}` {v:+.2f}" for k, v in res["top_features"]), ""]
        L += ["Leave-one-agent-out (model never saw this kind of person):", "",
              "| Held-out agent | Positives | Rule missed | Model missed | Fused missed |", "|---|---|---|---|---|"]
        L += [f"| {g} | {c['positives']} | {c['rule_missed']} | {c['model_missed']} | {c['fused_missed']} |"
              for g, c in loao[res["target"]].items()]
        L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-agent", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rows = simulate(args.per_agent, args.seed)
    Path("data/synthetic").mkdir(parents=True, exist_ok=True)
    Path("data/synthetic/checkin_cohort.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    results = [evaluate(rows, t, args.seed) for t in TARGETS]
    loao = {t: leave_one_agent_out(rows, t, args.seed) for t in TARGETS}
    Path("models").mkdir(exist_ok=True)
    for res in results:
        Path(f"models/checkin_lr_{res['target']}.json").write_text(json.dumps(res["export"]), encoding="utf-8")
    Path("docs/SIMULATION_REPORT.md").write_text(report(rows, results, loao, args.seed), encoding="utf-8")
    print(report(rows, results, loao, args.seed))


if __name__ == "__main__":
    main()

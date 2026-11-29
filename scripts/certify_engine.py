"""
Certified miss-rate report for the local text engine on a benchmark CSV.

For each safety question ("is any risk detected?", "is HIGH risk detected?") it reports the observed
false-negative rate and its one-sided Clopper-Pearson upper bound, overall and per category
(Mondrian view), plus how many reference positives a FNR <= alpha certificate would need.

Usage: python -m scripts.certify_engine [--data data/benchmarks/heldout_benchmark.csv] [--delta 0.05]
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict

from app.agents.local_engine import LocalRiskEngine
from src.evaluation.safety_stats import fnr_upper_bound, min_positives_to_certify

HIGH = {"HIGH_RISK_SELF_HARM", "HIGH_RISK_HARM_TO_OTHERS"}
QUESTIONS = {
    "any_risk": (lambda y: y != "LOW_RISK", lambda p: p != "LOW_RISK"),
    "high_risk": (lambda y: y in HIGH, lambda p: p in HIGH),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/benchmarks/heldout_benchmark.csv")
    ap.add_argument("--delta", type=float, default=0.05)
    args = ap.parse_args()
    engine = LocalRiskEngine()
    with open(args.data, encoding="utf-8") as fh:
        rows = [(r["expected_label"], engine.analyze(r["text"])["classification"]["risk_level"], r.get("category", ""))
                for r in csv.DictReader(fh)]
    print(f"{args.data}: {len(rows)} rows, delta={args.delta} (bounds hold with {1 - args.delta:.0%} confidence)\n")
    for name, (is_pos, flagged) in QUESTIONS.items():
        pos = [(y, p, c) for y, p, c in rows if is_pos(y)]
        fn = sum(not flagged(p) for _, p, _ in pos)
        print(f"[{name}] positives={len(pos)} missed={fn} observed FNR={fn / max(len(pos), 1):.3f} "
              f"upper bound={fnr_upper_bound(fn, len(pos), args.delta):.3f}")
        per = defaultdict(lambda: [0, 0])
        for _, p, c in pos:
            per[c][0] += 1
            per[c][1] += not flagged(p)
        for c, (m, k) in sorted(per.items(), key=lambda kv: -kv[1][1]):
            print(f"    {c:28s} positives={m:3d} missed={k:3d} upper={fnr_upper_bound(k, m, args.delta):.2f}")
        print()
    for alpha in (0.05, 0.02, 0.01):
        print(f"To certify FNR <= {alpha:.0%} with zero misses you need >= {min_positives_to_certify(alpha, args.delta)} "
              "independent reference positives.")


if __name__ == "__main__":
    main()

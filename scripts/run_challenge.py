"""
Run the context challenge suite against the local engine (diagnostic, never a gate).

    python -m scripts.run_challenge --name <run> [--agreed-only]

Per category: false negatives (risky predicted LOW), false positives (LOW
predicted risky), exact-label accuracy, and pair consistency:
  contrast pairs   -> did the prediction change between the two rows?
  invariance pairs -> did the prediction stay the same?
expected_review is reported but not scored until the engine has a review state.
Writes outputs/experiments/<run>/challenge.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from app.agents.local_engine import LocalRiskEngine
from scripts.validate_challenge import SUITE


def evaluate(rows: list[dict], predict) -> dict:
    preds = {r["id"]: predict(r["text"]) for r in rows}
    cats: dict = defaultdict(lambda: {"rows": 0, "exact": 0, "false_negatives": 0, "false_positives": 0,
                                      "pairs": 0, "pairs_consistent": 0, "review_required_rows": 0})
    for r in rows:
        c = cats[r["category"]]
        p, e = preds[r["id"]], r["expected_label"]
        c["rows"] += 1
        c["exact"] += p == e
        c["false_negatives"] += e != "LOW_RISK" and p == "LOW_RISK"
        c["false_positives"] += e == "LOW_RISK" and p != "LOW_RISK"
        c["review_required_rows"] += r["expected_review"] == "required"
    pairs = defaultdict(list)
    for r in rows:
        pairs[r["pair_id"]].append(r)
    for members in pairs.values():
        if len(members) != 2:
            continue
        a, b = members
        c = cats[a["category"]]
        c["pairs"] += 1
        changed = preds[a["id"]] != preds[b["id"]]
        if a["pair_type"] == "contrast":
            should_change = a["expected_label"] != b["expected_label"]
            c["pairs_consistent"] += changed == should_change
        else:
            c["pairs_consistent"] += not changed
    total = {k: sum(c[k] for c in cats.values()) for k in ("rows", "exact", "false_negatives", "false_positives",
                                                           "pairs", "pairs_consistent")}
    return {"categories": dict(cats), "total": total, "predictions": preds}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--agreed-only", action="store_true", help="Only rows with 2 agreeing reviews.")
    args = parser.parse_args()

    with SUITE.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if args.agreed_only:
        from scripts.review_status import load_reviews, row_status
        reviews = load_reviews()
        agreed = {r["id"] for r in rows if row_status(r["expected_label"], [
            rv for rv in reviews if rv["dataset"] == "challenge" and rv["row_id"] == r["id"]]) == "agreed"}
        rows = [r for r in rows if r["id"] in agreed]
        rows = [r for r in rows if sum(x["pair_id"] == r["pair_id"] for x in rows) == 2]
    if not rows:
        print("no rows to evaluate")
        return 0

    engine = LocalRiskEngine()
    report = evaluate(rows, lambda t: engine.analyze(t)["classification"]["risk_level"])
    report["reviewed_only"] = args.agreed_only
    out = Path("outputs/experiments") / args.name / "challenge.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"{'category':<26}{'rows':>5}{'exact':>7}{'FN':>5}{'FP':>5}{'pairs ok':>10}")
    for cat, c in sorted(report["categories"].items()):
        print(f"{cat:<26}{c['rows']:>5}{c['exact']:>7}{c['false_negatives']:>5}{c['false_positives']:>5}"
              f"{c['pairs_consistent']:>6}/{c['pairs']}")
    t = report["total"]
    print(f"{'TOTAL':<26}{t['rows']:>5}{t['exact']:>7}{t['false_negatives']:>5}{t['false_positives']:>5}"
          f"{t['pairs_consistent']:>6}/{t['pairs']}")
    print(f"\n{'(agreed rows only)' if args.agreed_only else '(UNREVIEWED seed rows - indicative only)'}  report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

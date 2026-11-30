"""
Phase B data-readiness report: what is missing before P3 model selection.

    python -m scripts.coverage_report

Counts only rows that are 'agreed' (2+ independent reviews) as ready.
Targets come from docs/ANNOTATION_GUIDE.md and docs/CHALLENGE_SUITE.md.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

from scripts.review_status import load_reviews, row_status
from scripts.validate_challenge import CATEGORIES, MIN_PAIRS_PER_CATEGORY, SUITE

BENCH = Path(__file__).resolve().parent.parent / "data" / "benchmarks"
DEV_TARGETS = {"HIGH_RISK_SELF_HARM": 18, "HIGH_RISK_HARM_TO_OTHERS": 18, "LOW_RISK": 23, "MODERATE_RISK": 11}
DEV_SLICE_TARGETS = {("perspective", "third"): 10, ("perspective", "quoted"): 6, ("time", "past"): 8,
                     ("time", "future"): 10}
MIN_HUMAN_PAIRS_PER_CATEGORY = 2


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _status(dataset: str, rows: list[dict], reviews: list[dict]) -> dict[str, str]:
    by_row: dict = {}
    for rv in reviews:
        if rv["dataset"] == dataset:
            by_row.setdefault(rv["row_id"], []).append(rv)
    return {r["id"]: row_status(r["expected_label"], by_row.get(r["id"], [])) for r in rows}


def main() -> int:
    reviews = load_reviews()
    dev = _rows(BENCH / "dev_v2.csv")
    suite = _rows(SUITE)
    dev_status, suite_status = _status("dev_v2", dev, reviews), _status("challenge", suite, reviews)
    out = ["# Phase B readiness", ""]

    out += ["## dev_v2 (human-authored, agreed rows vs target)", "",
            "| Label | human agreed | human total | claude agreed | claude total | target (human agreed) | gap |",
            "|---|---|---|---|---|---|---|"]
    for label, target in DEV_TARGETS.items():
        sel = [r for r in dev if r["expected_label"] == label]
        h = [r for r in sel if r["source"] == "human"]
        c = [r for r in sel if r["source"] == "claude"]
        h_ok = sum(dev_status[r["id"]] == "agreed" for r in h)
        c_ok = sum(dev_status[r["id"]] == "agreed" for r in c)
        out.append(f"| {label} | {h_ok} | {len(h)} | {c_ok} | {len(c)} | {target} | {max(0, target - h_ok)} |")

    out += ["", "## dev_v2 context slices (all sources, agreed)", "", "| Slice | agreed | target | gap |", "|---|---|---|---|"]
    for (col, val), target in DEV_SLICE_TARGETS.items():
        n = sum(r[col] == val and dev_status[r["id"]] == "agreed" for r in dev)
        out.append(f"| {col}={val} | {n} | {target} | {max(0, target - n)} |")

    out += ["", "## Challenge suite (agreed pairs per category)", "",
            "| Category | agreed pairs | human pairs | draft pairs | target | gap |", "|---|---|---|---|---|---|"]
    pairs: dict = {}
    for r in suite:
        pairs.setdefault(r["pair_id"], []).append(r)
    for cat in CATEGORIES:
        members = [m for m in pairs.values() if m[0]["category"] == cat and len(m) == 2]
        agreed = sum(all(suite_status[x["id"]] == "agreed" for x in m) for m in members)
        human = sum(all(x["source"] == "human" for x in m) for m in members)
        out.append(f"| {cat} | {agreed} | {human} | {len(members)} | {MIN_PAIRS_PER_CATEGORY} "
                   f"| {max(0, MIN_PAIRS_PER_CATEGORY - agreed)} |")

    authors = Counter(r["author_id"] for r in dev + suite if r["source"] == "human")
    out += ["", f"Human contributors: {len(authors)} ({', '.join(f'{a}:{n}' for a, n in authors.most_common()) or 'none yet'})",
            f"Reviews recorded: {len(reviews)}"]
    report = "\n".join(out)
    print(report)
    path = Path("outputs/coverage/phase_b.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Review provenance for benchmark rows (dev_v2, challenge suite).

    python -m scripts.review_status                         # status + agreement report
    python -m scripts.review_status --make-sheet dev_v2     # blind sheet for reviewers
    python -m scripts.review_status --import sheet.csv      # append a filled review sheet

Sheets are BLIND: they show the text only, never the current label or the
author's notes, so reviewers are not anchored. Reviewers write their own
label (or UNSURE); import compares it with the current label: a match
becomes 'accept', a mismatch becomes 'relabel' and needs a rationale.

Reviews live in data/benchmarks/reviews.csv, separate from the data, one line
per (reviewer, row). Reviewer ids are pseudonyms (2-12 lowercase letters/digits,
optional dash), never names. Authors cannot review their own rows.

Row status:
  unreviewed          no review yet
  single_review       one reviewer, accepted or relabelled
  agreed              2+ reviewers whose effective labels all match
  disagreement        2+ reviewers with different effective labels
  needs_adjudication  any reviewer marked 'unsure' or 'reject'
A row counts toward evaluation only when 'agreed' (or adjudicated and relabelled).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent / "data" / "benchmarks"
REVIEWS = BENCH / "reviews.csv"
DATASETS = {"dev_v2": BENCH / "dev_v2.csv", "challenge": BENCH / "challenge_suite.csv"}
REVIEW_COLUMNS = ["review_id", "dataset", "row_id", "reviewer_id", "decision", "proposed_label", "rationale", "reviewed_at"]
DECISIONS = {"accept", "relabel", "reject", "unsure"}
LABELS = {"LOW_RISK", "MODERATE_RISK", "HIGH_RISK_SELF_HARM", "HIGH_RISK_HARM_TO_OTHERS"}
_PSEUDONYM = re.compile(r"^[a-z0-9]{2,12}(-[a-z0-9]{1,6})?$")


def effective_label(current: str, rv: dict) -> str | None:
    if rv["decision"] == "accept":
        return current
    if rv["decision"] == "relabel":
        return rv["proposed_label"]
    return None


def validate_reviews(reviews: list[dict], rows: dict[tuple[str, str], dict]) -> list[str]:
    errors, seen = [], set()
    for rv in reviews:
        rid = rv.get("review_id") or "<no review_id>"
        key = (rv["dataset"], rv["row_id"])
        if key not in rows:
            errors.append(f"{rid}: unknown row {key}")
            continue
        if not _PSEUDONYM.match(rv["reviewer_id"]):
            errors.append(f"{rid}: reviewer_id must be a pseudonym like 'ak01', not a name")
        if rv["reviewer_id"] == rows[key].get("author_id"):
            errors.append(f"{rid}: reviewer {rv['reviewer_id']} authored {key}; self-review not allowed")
        if rv["decision"] not in DECISIONS:
            errors.append(f"{rid}: decision must be one of {sorted(DECISIONS)}")
        if rv["decision"] == "relabel" and rv["proposed_label"] not in LABELS:
            errors.append(f"{rid}: relabel needs proposed_label in {sorted(LABELS)}")
        if rv["decision"] != "accept" and not rv["rationale"].strip():
            errors.append(f"{rid}: rationale required for {rv['decision']}")
        if (key, rv["reviewer_id"]) in seen:
            errors.append(f"{rid}: {rv['reviewer_id']} already reviewed {key}")
        seen.add((key, rv["reviewer_id"]))
    return errors


def row_status(current_label: str, reviews: list[dict]) -> str:
    if not reviews:
        return "unreviewed"
    if any(rv["decision"] in {"unsure", "reject"} for rv in reviews):
        return "needs_adjudication"
    labels = {effective_label(current_label, rv) for rv in reviews}
    if len(reviews) == 1:
        return "single_review"
    return "agreed" if len(labels) == 1 else "disagreement"


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def load_rows() -> dict[tuple[str, str], dict]:
    rows = {}
    for name, path in DATASETS.items():
        if path.exists():
            with path.open(encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    rows[(name, r["id"])] = r
    return rows


def load_reviews(path: Path = REVIEWS) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def report(rows: dict, reviews: list[dict]) -> str:
    by_row = defaultdict(list)
    for rv in reviews:
        by_row[(rv["dataset"], rv["row_id"])].append(rv)
    status = Counter()
    lines = []
    for key, row in sorted(rows.items()):
        st = row_status(row["expected_label"], by_row.get(key, []))
        status[(key[0], st)] += 1
        if st in {"disagreement", "needs_adjudication"}:
            lines.append(f"  {key[0]}/{key[1]}: {st}")
    out = ["Row status by dataset:"]
    for ds in DATASETS:
        counts = {s: status[(ds, s)] for s in ("unreviewed", "single_review", "agreed", "disagreement", "needs_adjudication")}
        if any(counts.values()):
            out.append(f"  {ds:<10} " + "  ".join(f"{k}={v}" for k, v in counts.items()))
    pairs = _reviewer_pairs(rows, by_row)
    for (r1, r2), (a, b) in pairs.items():
        out.append(f"Agreement {r1} vs {r2}: n={len(a)} kappa={cohen_kappa(a, b):.2f}")
    if lines:
        out.append("Needs attention:")
        out += lines
    return "\n".join(out)


def _reviewer_pairs(rows, by_row) -> dict:
    pairs: dict = defaultdict(lambda: ([], []))
    for key, rvs in by_row.items():
        labelled = [(rv["reviewer_id"], effective_label(rows[key]["expected_label"], rv)) for rv in rvs if key in rows]
        labelled = [(r, lab) for r, lab in labelled if lab]
        for i in range(len(labelled)):
            for j in range(i + 1, len(labelled)):
                (r1, l1), (r2, l2) = sorted([labelled[i], labelled[j]])
                pairs[(r1, r2)][0].append(l1)
                pairs[(r1, r2)][1].append(l2)
    return pairs


SHEET_COLUMNS = ["dataset", "row_id", "text", "reviewer_id", "reviewer_label", "rationale", "reviewed_at"]


def make_sheet(dataset: str, rows: dict, out: Path) -> None:
    """Blind sheet: text only. Order is shuffled deterministically so label groups are not adjacent."""
    import random
    keys = sorted(k for k in rows if k[0] == dataset)
    random.Random(20261021).shuffle(keys)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLUMNS, quoting=csv.QUOTE_ALL)
        w.writeheader()
        for ds, rid in keys:
            w.writerow({"dataset": ds, "row_id": rid, "text": rows[(ds, rid)]["text"]})


def sheet_to_review(r: dict, rows: dict) -> dict:
    """Convert one blind-sheet line into a review record."""
    current = rows.get((r["dataset"], r["row_id"]), {}).get("expected_label", "")
    given = (r.get("reviewer_label") or "").strip().upper()
    if given == "UNSURE":
        decision, proposed = "unsure", ""
    elif given == current:
        decision, proposed = "accept", ""
    else:
        decision, proposed = "relabel", given
    return {"dataset": r["dataset"], "row_id": r["row_id"], "reviewer_id": (r.get("reviewer_id") or "").strip(),
            "decision": decision, "proposed_label": proposed, "rationale": (r.get("rationale") or "").strip(),
            "reviewed_at": (r.get("reviewed_at") or "").strip()}


def import_sheet(sheet: Path, rows: dict) -> int:
    existing = load_reviews()
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        filled = [sheet_to_review(r, rows) for r in csv.DictReader(f) if (r.get("reviewer_label") or "").strip()]
    start = len(existing)
    new = [{c: r.get(c, "") for c in REVIEW_COLUMNS} | {"review_id": f"rv-{start + i + 1:05d}"}
           for i, r in enumerate(filled)]
    errors = validate_reviews(existing + new, rows)
    if errors:
        print("\n".join(f"ERROR {e}" for e in errors))
        return 1
    write_header = not REVIEWS.exists()
    with REVIEWS.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS, quoting=csv.QUOTE_ALL)
        if write_header:
            w.writeheader()
        w.writerows(new)
    print(f"imported {len(new)} reviews")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--import", dest="sheet", help="Filled review sheet CSV to append.")
    parser.add_argument("--make-sheet", choices=sorted(DATASETS), help="Write a blind review sheet.")
    args = parser.parse_args()
    rows = load_rows()
    if args.make_sheet:
        out = BENCH / "review_sheets" / f"{args.make_sheet}_blind.csv"
        make_sheet(args.make_sheet, rows, out)
        print(f"wrote {out} - copy it per reviewer, fill reviewer_id / reviewer_label / rationale / reviewed_at")
        return 0
    if args.sheet:
        return import_sheet(Path(args.sheet), rows)
    reviews = load_reviews()
    errors = validate_reviews(reviews, rows)
    print(report(rows, reviews))
    for e in errors:
        print("ERROR", e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

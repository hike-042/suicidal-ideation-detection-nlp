"""
Validate data/benchmarks/dev_v2.csv against docs/ANNOTATION_GUIDE.md.

    python -m scripts.validate_dev [--file path]

Errors (exit 1): bad columns or values, duplicate ids or texts, rows too close
to the frozen held-out set. Held-out text is never printed, only dev row ids.
Warnings: near-duplicates inside dev, Claude-share caps, unreviewed Claude rows.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent / "data" / "benchmarks"

COLUMNS = ["id", "text", "expected_label", "category", "perspective", "time",
           "clarity", "pair_id", "source", "author_id", "notes"]
ALLOWED = {
    "expected_label": {"LOW_RISK", "MODERATE_RISK", "HIGH_RISK_SELF_HARM", "HIGH_RISK_HARM_TO_OTHERS"},
    "perspective": {"first", "third", "quoted", "unclear"},
    "time": {"current", "future", "past", "hypothetical"},
    "clarity": {"clear", "ambiguous"},
    "source": {"human", "claude"},
}
CLAUDE_CAP_PER_LABEL = 0.40
CLAUDE_CAP_OVERALL = 0.30
NEAR_DUP_RATIO = 0.80      # difflib character similarity
NEAR_DUP_JACCARD = 0.70    # word-set overlap


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", text.lower())).strip()


def too_close(a: str, b: str) -> bool:
    a, b = norm(a), norm(b)
    if a == b:
        return True
    wa, wb = set(a.split()), set(b.split())
    if wa and wb and len(wa & wb) / len(wa | wb) >= NEAR_DUP_JACCARD:
        return True
    return SequenceMatcher(None, a, b).ratio() >= NEAR_DUP_RATIO


def validate(rows: list[dict], heldout: list[str], old_dev: list[str],
             statuses: dict[str, str] | None = None) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if rows and list(rows[0].keys()) != COLUMNS:
        return [f"columns must be exactly {COLUMNS}, got {list(rows[0].keys())}"], []

    ids = Counter(r["id"] for r in rows)
    errors += [f"duplicate id {i}" for i, n in ids.items() if n > 1]

    seen: dict[str, str] = {}
    old = {norm(t) for t in old_dev}
    for r in rows:
        rid = r["id"] or "<no id>"
        if not r["id"]:
            errors.append("row with empty id")
        if not r["text"].strip():
            errors.append(f"{rid}: empty text")
            continue
        for col, allowed in ALLOWED.items():
            if r[col] not in allowed:
                errors.append(f"{rid}: {col}={r[col]!r} not in {sorted(allowed)}")
        if not r["author_id"]:
            errors.append(f"{rid}: author_id required")
        if r["clarity"] == "ambiguous" and not r["notes"].strip():
            errors.append(f"{rid}: ambiguous rows need notes explaining the alternative label")
        n = norm(r["text"])
        if n in seen:
            errors.append(f"{rid}: same text as {seen[n]}")
        seen.setdefault(n, rid)
        if n in old:
            errors.append(f"{rid}: already in system_benchmark.csv")
        if any(too_close(r["text"], h) for h in heldout):
            errors.append(f"{rid}: too close to a held-out row (rewrite it; held-out text not shown)")

    pairs = Counter(r["pair_id"] for r in rows if r["pair_id"])
    errors += [f"pair_id {p} has only one row" for p, n in pairs.items() if n < 2]

    texts = [(r["id"], r["text"], r["pair_id"]) for r in rows if r["text"].strip()]
    for i, (ia, ta, pa) in enumerate(texts):
        for ib, tb, pb in texts[i + 1:]:
            if pa and pa == pb:
                continue  # contrast pairs are meant to be near-twins
            if norm(ta) != norm(tb) and too_close(ta, tb):
                warnings.append(f"{ia} ~ {ib}: near-duplicate wording")

    warnings += _claude_caps(rows)
    if statuses is not None:
        not_agreed = [r["id"] for r in rows if r["source"] == "claude" and statuses.get(r["id"]) != "agreed"]
        if not_agreed:
            warnings.append(f"{len(not_agreed)} Claude rows lack 2 agreeing independent reviews "
                            "(python -m scripts.review_status)")
    return errors, warnings


def _claude_caps(rows: list[dict]) -> list[str]:
    out = []
    if rows:
        share = sum(r["source"] == "claude" for r in rows) / len(rows)
        if share > CLAUDE_CAP_OVERALL:
            out.append(f"Claude rows are {share:.0%} of the file (cap {CLAUDE_CAP_OVERALL:.0%}); add human rows")
    for label in ALLOWED["expected_label"]:
        lab = [r for r in rows if r["expected_label"] == label]
        if lab:
            share = sum(r["source"] == "claude" for r in lab) / len(lab)
            if share > CLAUDE_CAP_PER_LABEL:
                out.append(f"{label}: Claude rows are {share:.0%} (cap {CLAUDE_CAP_PER_LABEL:.0%})")
    return out


def _texts(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [r["text"] for r in csv.DictReader(f)]


def coverage(rows: list[dict]) -> str:
    c = Counter((r["expected_label"], r["source"]) for r in rows)
    lines = [f"{'label':<26}{'human':>7}{'claude':>8}"]
    for label in sorted(ALLOWED["expected_label"]):
        lines.append(f"{label:<26}{c[(label, 'human')]:>7}{c[(label, 'claude')]:>8}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default=str(BENCH / "dev_v2.csv"))
    path = Path(parser.parse_args().file)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    from scripts.review_status import load_reviews, row_status
    reviews = load_reviews()
    statuses = {r["id"]: row_status(r["expected_label"],
                                    [rv for rv in reviews if rv["dataset"] == "dev_v2" and rv["row_id"] == r["id"]])
                for r in rows}
    errors, warnings = validate(rows, _texts(BENCH / "heldout_benchmark.csv"), _texts(BENCH / "system_benchmark.csv"),
                                statuses)
    print(f"{path.name}: {len(rows)} rows\n{coverage(rows)}\n")
    for w in warnings:
        print("WARN ", w)
    for e in errors:
        print("ERROR", e)
    print(f"\n{len(errors)} errors, {len(warnings)} warnings")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

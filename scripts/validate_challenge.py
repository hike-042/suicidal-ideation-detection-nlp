"""
Validate data/benchmarks/challenge_suite.csv (see docs/CHALLENGE_SUITE.md).

    python -m scripts.validate_challenge

Errors: bad columns or values, malformed pairs, contrast pairs whose label
and review are both equal, invariance pairs whose labels differ, near-copies
of held-out rows (ids only) or of any dev row (cross-split leakage).
Warnings: pairs that are not minimal (low word overlap), thin category coverage.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scripts.validate_dev import ALLOWED as DEV_ALLOWED
from scripts.validate_dev import norm, too_close

BENCH = Path(__file__).resolve().parent.parent / "data" / "benchmarks"
SUITE = BENCH / "challenge_suite.csv"
COLUMNS = ["id", "pair_id", "category", "pair_type", "attribute_changed", "text", "expected_label",
           "expected_review", "perspective", "time", "source", "author_id", "notes"]
CATEGORIES = {
    "indirect_expression": "contrast", "context_pronoun": "contrast", "past_event": "contrast",
    "quotation": "contrast", "negation": "contrast", "generic_target": "contrast", "fiction_gaming": "contrast",
    "professional_educational": "contrast", "hyperbole_idiom": "contrast",
    "romanized_hinglish": "invariance", "unfamiliar_slang": "invariance",
}
ALLOWED = {
    "expected_label": DEV_ALLOWED["expected_label"],
    "expected_review": {"required", "not_required"},
    "perspective": DEV_ALLOWED["perspective"],
    "time": DEV_ALLOWED["time"],
    "source": DEV_ALLOWED["source"],
}
MIN_PAIRS_PER_CATEGORY = 5
MIN_PAIR_OVERLAP = 0.25


def _overlap(a: str, b: str) -> float:
    wa, wb = set(norm(a).split()), set(norm(b).split())
    return len(wa & wb) / len(wa | wb) if wa | wb else 0.0


def validate(rows: list[dict], heldout: list[str], dev: list[str]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if rows and list(rows[0].keys()) != COLUMNS:
        return [f"columns must be exactly {COLUMNS}"], []

    ids = Counter(r["id"] for r in rows)
    errors += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    dev_norm = {norm(t) for t in dev}
    for r in rows:
        rid = r["id"]
        if r["category"] not in CATEGORIES:
            errors.append(f"{rid}: unknown category {r['category']!r}")
        elif r["pair_type"] != CATEGORIES[r["category"]]:
            errors.append(f"{rid}: {r['category']} pairs must be {CATEGORIES[r['category']]}")
        for col, allowed in ALLOWED.items():
            if r[col] not in allowed:
                errors.append(f"{rid}: {col}={r[col]!r} not allowed")
        if not r["pair_id"] or not r["attribute_changed"] or not r["author_id"]:
            errors.append(f"{rid}: pair_id, attribute_changed and author_id are required")
        if any(too_close(r["text"], h) for h in heldout):
            errors.append(f"{rid}: too close to a held-out row (held-out text not shown)")
        if norm(r["text"]) in dev_norm or any(too_close(r["text"], d) for d in dev):
            errors.append(f"{rid}: duplicates a dev row (cross-split leakage)")

    pairs = defaultdict(list)
    for r in rows:
        pairs[r["pair_id"]].append(r)
    for pid, members in pairs.items():
        if len(members) != 2:
            errors.append(f"pair {pid}: needs exactly 2 rows, has {len(members)}")
            continue
        a, b = members
        if (a["category"], a["pair_type"], a["attribute_changed"]) != (b["category"], b["pair_type"], b["attribute_changed"]):
            errors.append(f"pair {pid}: rows disagree on category/pair_type/attribute_changed")
        if a["pair_type"] == "contrast" and (a["expected_label"], a["expected_review"]) == (b["expected_label"], b["expected_review"]):
            errors.append(f"pair {pid}: contrast pair but label and review are identical")
        if a["pair_type"] == "invariance" and a["expected_label"] != b["expected_label"]:
            errors.append(f"pair {pid}: invariance pair but labels differ")
        if a["pair_type"] == "contrast" and _overlap(a["text"], b["text"]) < MIN_PAIR_OVERLAP:
            warnings.append(f"pair {pid}: low word overlap; is only one attribute changed?")

    per_cat = Counter(members[0]["category"] for members in pairs.values() if len(members) == 2)
    for cat in CATEGORIES:
        if per_cat[cat] < MIN_PAIRS_PER_CATEGORY:
            warnings.append(f"{cat}: {per_cat[cat]} pairs (target {MIN_PAIRS_PER_CATEGORY})")
    return errors, warnings


def _texts(path: Path) -> list[str]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [r["text"] for r in csv.DictReader(f)]


def main() -> int:
    with SUITE.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    dev = _texts(BENCH / "system_benchmark.csv") + _texts(BENCH / "dev_v2.csv")
    errors, warnings = validate(rows, _texts(BENCH / "heldout_benchmark.csv"), dev)
    print(f"{SUITE.name}: {len(rows)} rows, {len({r['pair_id'] for r in rows})} pairs")
    for w in warnings:
        print("WARN ", w)
    for e in errors:
        print("ERROR", e)
    print(f"\n{len(errors)} errors, {len(warnings)} warnings")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

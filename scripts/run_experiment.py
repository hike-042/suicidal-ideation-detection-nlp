"""
One reproducible experiment report per run.

    python -m scripts.run_experiment --name baseline
    python -m scripts.run_experiment --name final --final-heldout   # final evaluation only

Writes outputs/experiments/<name>/<dataset>.json with per-class P/R/F1 and
Wilson intervals, macro-F1, LOW false-positive rate, confusion matrix, and
slices by source/perspective/time/category. Held-out reports contain counts
only, never text, and require --final-heldout.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path

import pandas as pd

from scripts.benchmark_system import LABELS, load_benchmark, run_benchmark

BENCH = Path("data/benchmarks")
DEV_SETS = ["system_benchmark.csv", "dev_v2.csv"]
HELDOUT = "heldout_benchmark.csv"
SLICE_COLUMNS = ["source", "perspective", "time", "category"]


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def per_class(results: pd.DataFrame) -> dict:
    out = {}
    for label in LABELS:
        exp = results["expected_label"] == label
        pred = results["predicted_label"] == label
        tp, n_exp, n_pred = int((exp & pred).sum()), int(exp.sum()), int(pred.sum())
        out[label] = {
            "support": n_exp,
            "recall": round(tp / n_exp, 3) if n_exp else None,
            "recall_ci95": wilson(tp, n_exp),
            "precision": round(tp / n_pred, 3) if n_pred else None,
            "true_positives": tp,
            "false_negatives": n_exp - tp,
            "false_positives": n_pred - tp,
        }
    return out


def low_false_positive_rate(results: pd.DataFrame) -> dict:
    low = results[results["expected_label"] == "LOW_RISK"]
    flagged = int((low["predicted_label"] != "LOW_RISK").sum())
    return {"flagged": flagged, "of": len(low), "rate": round(flagged / len(low), 3) if len(low) else None,
            "ci95": wilson(flagged, len(low))}


def slices(source_df: pd.DataFrame, results: pd.DataFrame) -> dict:
    out = {}
    joined = results.assign(**{c: source_df[c].values for c in SLICE_COLUMNS if c in source_df.columns})
    for col in SLICE_COLUMNS:
        if col not in joined.columns:
            continue
        out[col] = {
            str(value): {"n": len(g), "accuracy": round(float(g["correct"].mean()), 3),
                         "risky_recall": _risky_recall(g)}
            for value, g in joined.groupby(col)
        }
    return out


def _risky_recall(g: pd.DataFrame) -> float | None:
    risky = g[g["expected_label"] != "LOW_RISK"]
    if risky.empty:
        return None
    return round(float((risky["predicted_label"] != "LOW_RISK").mean()), 3)


def environment() -> dict:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    except OSError:
        sha, dirty = "unknown", True
    return {"git_commit": sha, "working_tree_dirty": dirty, "python": sys.version.split()[0],
            "platform": platform.platform(), "timestamp": datetime.now(timezone.utc).isoformat()}


def evaluate(path: Path, heldout: bool) -> dict:
    df = load_benchmark(str(path)).reset_index(drop=True)
    _, results = run_benchmark(df, "fallback")
    report = {
        "dataset": path.name,
        "rows": len(df),
        "accuracy": round(float(results["correct"].mean()), 3),
        "macro_f1": round(_macro_f1(results), 3),
        "per_class": per_class(results),
        "low_false_positive_rate": low_false_positive_rate(results),
        "confusion_matrix": {"labels": LABELS, "rows_expected_cols_predicted":
                             pd.crosstab(results["expected_label"], results["predicted_label"])
                             .reindex(index=LABELS, columns=LABELS, fill_value=0).values.tolist()},
        "slices": slices(df, results),
    }
    if not heldout:
        report["false_negatives"] = results[(results["expected_label"] != "LOW_RISK") & (results["predicted_label"] == "LOW_RISK")][
            ["text", "expected_label", "category"]].to_dict(orient="records")
    return report


def _macro_f1(results: pd.DataFrame) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(results["expected_label"], results["predicted_label"], labels=LABELS,
                          average="macro", zero_division=0))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--final-heldout", action="store_true",
                        help="Also evaluate the frozen held-out set. Final evaluation only; never for tuning.")
    args = parser.parse_args()

    out_dir = Path("outputs/experiments") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [(BENCH / name, False) for name in DEV_SETS if (BENCH / name).exists()]
    if args.final_heldout:
        targets.append((BENCH / HELDOUT, True))

    env = environment()
    for path, is_heldout in targets:
        report = {"experiment": args.name, "environment": env, **evaluate(path, is_heldout)}
        (out_dir / f"{path.stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        pc = report["per_class"]
        print(f"{path.name:<24} n={report['rows']:<4} acc={report['accuracy']:.3f} macroF1={report['macro_f1']:.3f} "
              f"LOW-FPR={report['low_false_positive_rate']['rate']} "
              + " ".join(f"{k.replace('_RISK','').replace('HIGH_','H_')}={v['recall']}" for k, v in pc.items()))
    print(f"\nreports: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

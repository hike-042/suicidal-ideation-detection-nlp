"""
feedback_store.py
=================
Persistent feedback store for continuous learning.

Every human correction submitted via POST /api/feedback is appended to
data/feedback/corrections.jsonl — one JSON record per line.

This file grows over time and is consumed by:
  - pattern_learner.py  (surface new risk phrases)
  - train_ml.py --include-feedback  (retrain ML model on real corrections)

Record schema
-------------
{
  "analysis_id":     str,
  "text":            str,          # original post text
  "predicted_label": str,          # what the system said
  "correct_label":   str,          # what the human says it should be
  "user_comment":    str,
  "error_type":      str,          # under_detection | false_positive | relabel
  "timestamp":       str,          # ISO-8601 UTC
  "phrases_detected": [str, ...],  # signal matches from original analysis
}
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_FEEDBACK_FILE = _REPO_ROOT / "data" / "feedback" / "corrections.jsonl"

_RISK_ORDER = {
    "LOW_RISK": 0,
    "MODERATE_RISK": 1,
    "HIGH_RISK_SELF_HARM": 2,
    "HIGH_RISK_HARM_TO_OTHERS": 2,
    "HIGH_RISK": 2,
}


def _classify_error(predicted: str, correct: str) -> str:
    p = _RISK_ORDER.get(predicted, 0)
    c = _RISK_ORDER.get(correct, 0)
    if c > p:
        return "under_detection"    # system missed risk
    if c < p:
        return "false_positive"     # system over-flagged
    return "relabel"                # same severity, different subtype


def save_correction(
    analysis_id: str,
    text: str,
    predicted_label: str,
    correct_label: str,
    user_comment: str = "",
    signal_report: dict | None = None,
) -> dict:
    """
    Append one correction record to corrections.jsonl.

    Returns the saved record dict.
    """
    _FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)

    entry: dict = {
        "analysis_id": analysis_id,
        "text": text,
        "predicted_label": predicted_label,
        "correct_label": correct_label,
        "user_comment": user_comment,
        "error_type": _classify_error(predicted_label, correct_label),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if signal_report:
        entry["phrases_detected"] = [
            m
            for sig in signal_report.get("signals_detected", [])
            for m in sig.get("matches", [])[:3]
        ]
    else:
        entry["phrases_detected"] = []

    with open(_FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    logger.info(
        "Feedback saved: %s -> %s (%s) [%s]",
        predicted_label,
        correct_label,
        entry["error_type"],
        analysis_id,
    )
    return entry


def load_corrections() -> list[dict]:
    """Return all saved corrections as a list of dicts."""
    if not _FEEDBACK_FILE.exists():
        return []
    records = []
    with open(_FEEDBACK_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def stats() -> dict:
    """Return a summary of saved corrections."""
    corrections = load_corrections()
    if not corrections:
        return {
            "total": 0,
            "under_detections": 0,
            "false_positives": 0,
            "relabels": 0,
            "file": str(_FEEDBACK_FILE),
        }

    from collections import Counter
    error_types = Counter(c["error_type"] for c in corrections)
    label_pairs = Counter(
        f"{c['predicted_label']} -> {c['correct_label']}" for c in corrections
    )

    return {
        "total": len(corrections),
        "under_detections": error_types.get("under_detection", 0),
        "false_positives": error_types.get("false_positive", 0),
        "relabels": error_types.get("relabel", 0),
        "top_corrections": label_pairs.most_common(5),
        "file": str(_FEEDBACK_FILE),
    }

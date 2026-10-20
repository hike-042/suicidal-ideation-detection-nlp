"""
feedback_store.py
=================
Reviewer corrections, persisted to data/feedback/corrections.jsonl.

Privacy policy (see docs/DEPLOYMENT.md, "Feedback data"):
- Post text and free-text comments are NOT stored unless
  FEEDBACK_STORE_TEXT=true (e.g. while collecting retraining data).
  By default a record keeps labels, error type and the matched evidence
  phrases only.
- Reviewers are recorded as a pseudonym (first 12 hex chars of SHA-256 of
  their API key). No names; the mapping is not stored anywhere.
- Records older than FEEDBACK_RETENTION_DAYS (default 90) are purged on
  every read and write.
- delete_records(analysis_id) removes a record from disk.

Writes go through one process-wide lock and an atomic replace. The
supported deployment is a single worker process (see main.py); multiple
writer processes would need a database instead of this file.

Record schema
-------------
{
  "record_id": str, "analysis_id": str,
  "predicted_label": str, "correct_label": str,
  "error_type": "under_detection" | "false_positive" | "relabel",
  "reviewer": str,                 # pseudonym
  "phrases_detected": [str, ...],  # matched evidence spans only
  "text_stored": bool,
  "text": str, "user_comment": str,  # present only when text_stored
  "created_at": str, "created_at_epoch": float
}
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_FEEDBACK_FILE = _REPO_ROOT / "data" / "feedback" / "corrections.jsonl"
_LOCK = threading.Lock()

_RISK_ORDER = {
    "LOW_RISK": 0,
    "MODERATE_RISK": 1,
    "HIGH_RISK_SELF_HARM": 2,
    "HIGH_RISK_HARM_TO_OTHERS": 2,
    "HIGH_RISK": 2,
}


def _store_text() -> bool:
    return os.environ.get("FEEDBACK_STORE_TEXT", "false").lower() == "true"


def _retention_seconds() -> float:
    return float(os.environ.get("FEEDBACK_RETENTION_DAYS", "90")) * 86400


def reviewer_pseudonym(key: str | None) -> str:
    return hashlib.sha256((key or "anonymous").encode()).hexdigest()[:12]


def _classify_error(predicted: str, correct: str) -> str:
    p = _RISK_ORDER.get(predicted, 0)
    c = _RISK_ORDER.get(correct, 0)
    if c > p:
        return "under_detection"
    if c < p:
        return "false_positive"
    return "relabel"


def _read_all() -> list[dict]:
    if not _FEEDBACK_FILE.exists():
        return []
    records = []
    for line in _FEEDBACK_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("feedback_store: skipped a corrupt line")
    return records


def _write_all(records: list[dict]) -> None:
    _FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = _FEEDBACK_FILE.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    os.replace(tmp, _FEEDBACK_FILE)


def _is_live(record: dict, now: float) -> bool:
    return now - float(record.get("created_at_epoch", now)) <= _retention_seconds()


def purge_expired() -> int:
    """Delete records past retention from disk. Returns how many were removed."""
    with _LOCK:
        records = _read_all()
        now = time.time()
        keep = [r for r in records if _is_live(r, now)]
        if len(keep) != len(records):
            _write_all(keep)
        return len(records) - len(keep)


def delete_records(analysis_id: str) -> int:
    """Remove every record for analysis_id from disk. Returns how many were removed."""
    with _LOCK:
        records = _read_all()
        keep = [r for r in records if r.get("analysis_id") != analysis_id]
        if len(keep) != len(records):
            _write_all(keep)
        return len(records) - len(keep)


def save_correction(
    analysis_id: str,
    text: str,
    predicted_label: str,
    correct_label: str,
    user_comment: str = "",
    signal_report: dict | None = None,
    reviewer: str | None = None,
) -> dict:
    """Append one correction (text only if FEEDBACK_STORE_TEXT=true). Returns the stored record."""
    now = time.time()
    entry: dict = {
        "record_id": str(uuid.uuid4()),
        "analysis_id": analysis_id,
        "predicted_label": predicted_label,
        "correct_label": correct_label,
        "error_type": _classify_error(predicted_label, correct_label),
        "reviewer": reviewer_pseudonym(reviewer),
        "phrases_detected": [
            m for sig in (signal_report or {}).get("signals_detected", []) for m in sig.get("matches", [])[:3]
        ],
        "text_stored": _store_text(),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        "created_at_epoch": now,
    }
    if entry["text_stored"]:
        entry["text"] = text
        entry["user_comment"] = user_comment

    purge_expired()
    with _LOCK:
        _FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(_FEEDBACK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    logger.info("feedback saved: %s -> %s (%s)", predicted_label, correct_label, entry["error_type"])
    return entry


def load_corrections() -> list[dict]:
    """Return all records still within retention (purging expired ones first)."""
    purge_expired()
    with _LOCK:
        return _read_all()


def stats() -> dict:
    """Aggregate counts only: no text, no paths."""
    corrections = load_corrections()
    error_types = Counter(c.get("error_type") for c in corrections)
    pairs = Counter(f"{c.get('predicted_label')} -> {c.get('correct_label')}" for c in corrections)
    return {
        "total": len(corrections),
        "under_detections": error_types.get("under_detection", 0),
        "false_positives": error_types.get("false_positive", 0),
        "relabels": error_types.get("relabel", 0),
        "top_corrections": pairs.most_common(5),
        "text_storage_enabled": _store_text(),
        "retention_days": _retention_seconds() / 86400,
    }

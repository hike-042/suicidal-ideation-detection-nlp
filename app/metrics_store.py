"""
Persistent operational counters (aggregate numbers only).

Stored: total analyses, per-label counts, summed processing time, feedback
count. Never stored: post text, analysis ids, IPs, reviewer identity.
Because nothing personal is kept, counters have no expiry; reset by deleting
the database file.

SQLite (stdlib) with WAL and atomic UPSERT increments, so several worker
processes on one host can share the file safely.
Path: METRICS_DB (default data/state/metrics.sqlite3).
"""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DB = _REPO_ROOT / "data" / "state" / "metrics.sqlite3"

LABELS = ("LOW_RISK", "MODERATE_RISK", "HIGH_RISK_SELF_HARM", "HIGH_RISK_HARM_TO_OTHERS")
_HIGH = {"HIGH_RISK_SELF_HARM", "HIGH_RISK_HARM_TO_OTHERS"}


class MetricsStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path or os.environ.get("METRICS_DB", _DEFAULT_DB))
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value REAL NOT NULL)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path, timeout=5)

    def _add(self, items: dict[str, float]) -> None:
        with self._lock, self._connect() as db:
            db.executemany(
                "INSERT INTO counters(name, value) VALUES(?, ?) "
                "ON CONFLICT(name) DO UPDATE SET value = value + excluded.value",
                list(items.items()),
            )

    def record_analysis(self, risk_level: str, processing_ms: float) -> None:
        items = {"total_analyses": 1, "total_processing_ms": float(processing_ms or 0)}
        if risk_level in LABELS:  # only known labels become counter names; nothing user-supplied
            items[f"label:{risk_level}"] = 1
        self._add(items)

    def record_feedback(self) -> None:
        self._add({"feedback_count": 1})

    def counter_names(self) -> list[str]:
        with self._connect() as db:
            return [r[0] for r in db.execute("SELECT name FROM counters")]

    def snapshot(self) -> dict:
        with self._connect() as db:
            values = dict(db.execute("SELECT name, value FROM counters").fetchall())
        total = int(values.get("total_analyses", 0))
        counts = {label: int(values.get(f"label:{label}", 0)) for label in LABELS}
        counts["HIGH_RISK"] = sum(counts[label] for label in _HIGH)
        return {
            "total_analyses": total,
            "average_processing_time_ms": round(values.get("total_processing_ms", 0) / total, 2) if total else 0,
            "risk_level_counts": counts,
            "feedback_count": int(values.get("feedback_count", 0)),
            "scope": "all time on this host since the metrics database was created",
        }

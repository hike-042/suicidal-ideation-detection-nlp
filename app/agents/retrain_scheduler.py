"""
retrain_scheduler.py
====================
Background scheduler that watches the feedback store and triggers ML retraining
automatically when enough human corrections have accumulated.

How it works
------------
- A daemon thread wakes every ``CHECK_INTERVAL_SECONDS`` (default 3600 = 1 hour).
- It counts *new* under-detections since the last retrain.
- When the count reaches ``RETRAIN_THRESHOLD`` (default 10), it runs
  ``python -m scripts.train_ml --include-feedback --no-eval`` in a subprocess.
- The last-retrain timestamp is persisted to ``data/feedback/.last_retrain``
  so restarts don't re-trigger immediately.
- All activity is logged; retraining failures are caught and logged, never
  allowed to crash the server.

Configuration (env vars)
------------------------
  RETRAIN_THRESHOLD        — corrections needed before retraining (default 10)
  RETRAIN_CHECK_INTERVAL   — seconds between checks (default 3600)
  RETRAIN_ENABLED          — set to "false" to disable entirely (default true)

Usage
-----
Call ``start_scheduler()`` once at application startup.  It's idempotent.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_LAST_RETRAIN_FILE = _REPO_ROOT / "data" / "feedback" / ".last_retrain"
_TRAIN_SCRIPT = _REPO_ROOT / "scripts" / "train_ml.py"

_THRESHOLD = int(os.environ.get("RETRAIN_THRESHOLD", "10"))
_CHECK_INTERVAL = int(os.environ.get("RETRAIN_CHECK_INTERVAL", "3600"))
_ENABLED = os.environ.get("RETRAIN_ENABLED", "true").lower() == "true"

_scheduler_started = False
_scheduler_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

def _count_new_corrections() -> int:
    """Return the number of under-detections accumulated since the last retrain."""
    try:
        from app.agents.feedback_store import load_corrections
        corrections = load_corrections()
        under = [c for c in corrections if c.get("error_type") == "under_detection"]

        if not _LAST_RETRAIN_FILE.exists():
            return len(under)

        last_retrain_ts = _LAST_RETRAIN_FILE.read_text().strip()
        new = [c for c in under if c.get("created_at", c.get("timestamp", "")) > last_retrain_ts]
        return len(new)
    except Exception as exc:
        logger.warning("retrain_scheduler: could not count corrections: %s", exc)
        return 0


def _run_retrain() -> bool:
    """
    Execute train_ml.py --include-feedback --no-eval in a subprocess.
    Returns True on success, False on failure.
    """
    if not _TRAIN_SCRIPT.exists():
        logger.warning("retrain_scheduler: train_ml.py not found at %s", _TRAIN_SCRIPT)
        return False

    logger.info("retrain_scheduler: starting retraining (threshold=%d reached)", _THRESHOLD)
    try:
        result = subprocess.run(
            [sys.executable, "-m", "scripts.train_ml", "--include-feedback", "--no-eval"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=300,   # 5-minute timeout
        )
        if result.returncode == 0:
            logger.info("retrain_scheduler: retraining completed successfully.")
            logger.debug("train_ml stdout:\n%s", result.stdout[-2000:])
            return True
        else:
            logger.error(
                "retrain_scheduler: retraining failed (exit %d).\nstderr: %s",
                result.returncode,
                result.stderr[-1000:],
            )
            return False
    except subprocess.TimeoutExpired:
        logger.error("retrain_scheduler: retraining timed out after 300s.")
        return False
    except Exception as exc:
        logger.error("retrain_scheduler: unexpected error during retraining: %s", exc)
        return False


def _record_retrain() -> None:
    """Persist the current UTC timestamp as the last-retrain marker."""
    try:
        _LAST_RETRAIN_FILE.parent.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _LAST_RETRAIN_FILE.write_text(ts)
        logger.info("retrain_scheduler: last-retrain marker updated to %s", ts)
    except Exception as exc:
        logger.warning("retrain_scheduler: could not write last-retrain marker: %s", exc)


def _scheduler_loop() -> None:
    """Daemon thread: periodically check and retrain if threshold is met."""
    logger.info(
        "retrain_scheduler: started (threshold=%d, interval=%ds, enabled=%s)",
        _THRESHOLD, _CHECK_INTERVAL, _ENABLED,
    )
    while True:
        try:
            new_count = _count_new_corrections()
            logger.debug("retrain_scheduler: %d new under-detections (threshold=%d)", new_count, _THRESHOLD)
            if new_count >= _THRESHOLD:
                success = _run_retrain()
                if success:
                    _record_retrain()
        except Exception as exc:
            logger.error("retrain_scheduler: unhandled error in loop: %s", exc)
        time.sleep(_CHECK_INTERVAL)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def start_scheduler() -> None:
    """
    Start the background retrain scheduler (idempotent).

    Safe to call multiple times — only one thread is ever started.
    Does nothing if ``RETRAIN_ENABLED=false``.
    """
    global _scheduler_started
    if not _ENABLED:
        logger.info("retrain_scheduler: disabled via RETRAIN_ENABLED=false.")
        return

    with _scheduler_lock:
        if _scheduler_started:
            return
        thread = threading.Thread(
            target=_scheduler_loop,
            name="retrain-scheduler",
            daemon=True,   # exits when the main process exits
        )
        thread.start()
        _scheduler_started = True
        logger.info("retrain_scheduler: daemon thread started.")


def scheduler_status() -> dict:
    """Return the current scheduler status for the health/stats endpoint."""
    new_count = _count_new_corrections()
    last_retrain: str | None = None
    if _LAST_RETRAIN_FILE.exists():
        last_retrain = _LAST_RETRAIN_FILE.read_text().strip()
    return {
        "enabled": _ENABLED,
        "running": _scheduler_started,
        "threshold": _THRESHOLD,
        "check_interval_seconds": _CHECK_INTERVAL,
        "new_corrections_since_last_retrain": new_count,
        "will_retrain_at": _THRESHOLD,
        "last_retrain": last_retrain,
    }

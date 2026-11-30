import csv
import hashlib
import hmac
import io
import json
import logging
import os
import time
import uuid
from collections import deque
from pathlib import Path

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, field_validator

from app.agents.local_engine import LocalRiskEngine
from app.metrics_store import MetricsStore
from app.agents.feedback_store import delete_records as feedback_delete, save_correction, stats as feedback_stats

router = APIRouter()
logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 2000
MAX_BATCH = 10

_RULE_FILES = [
    "app/agents/local_engine.py", "app/agents/signal_engine.py", "app/agents/intent_grammar.py",
    "app/agents/multilang.py", "app/agents/normalizer_agent.py", "src/data/generation_lexicon.py",
]


def _rules_sha256() -> str:
    """Fingerprint of every file that defines the rules, so each result names its exact rule set."""
    root = Path(__file__).resolve().parent.parent.parent
    digest = hashlib.sha256()
    for rel in _RULE_FILES:
        digest.update((root / rel).read_bytes())
    return digest.hexdigest()


VERSIONS = {"engine": "local-rules-2026.10.20", "rules_sha256": _rules_sha256()}

# Loaded once per process, at import (startup), never per request.
_engine = LocalRiskEngine()

# ---------------------------------------------------------------------------
# Role-based API key auth
# ---------------------------------------------------------------------------
_ADMIN_KEY = os.environ.get("ADMIN_API_KEY", "")
_REVIEWER_KEY = os.environ.get("REVIEWER_API_KEY", "")

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _key_matches(key: str | None, *expected: str) -> bool:
    """Constant-time compare against each configured (non-empty) key."""
    return bool(key) and any(
        e and hmac.compare_digest(key.encode(), e.encode()) for e in expected
    )


def _is_reviewer(key: str | None = Depends(_api_key_header)) -> bool:
    return _key_matches(key, _ADMIN_KEY, _REVIEWER_KEY)


def _require_admin(key: str | None = Depends(_api_key_header)) -> None:
    """Fail closed: 503 when ADMIN_API_KEY is unset, 403 on wrong key."""
    if not _ADMIN_KEY:
        raise HTTPException(status_code=503, detail="Admin access not configured (set ADMIN_API_KEY).")
    if not _key_matches(key, _ADMIN_KEY):
        raise HTTPException(status_code=403, detail="Admin API key required.")


def _require_reviewer(key: str | None = Depends(_api_key_header)) -> None:
    """Fail closed: 503 when no keys are set, 403 on wrong key."""
    if not _REVIEWER_KEY and not _ADMIN_KEY:
        raise HTTPException(status_code=503, detail="Reviewer access not configured (set REVIEWER_API_KEY).")
    if not _key_matches(key, _ADMIN_KEY, _REVIEWER_KEY):
        raise HTTPException(status_code=403, detail="Reviewer or Admin API key required.")


# ---------------------------------------------------------------------------
# Webhook dispatcher
# ---------------------------------------------------------------------------
_WEBHOOK_URL = os.environ.get("WEBHOOK_URL", "")
_WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET", "")


def _fire_webhook(result: dict) -> None:
    """POST analysis result to WEBHOOK_URL when HIGH_RISK is detected (best-effort)."""
    if not _WEBHOOK_URL:
        return
    risk = result.get("classification", {}).get("risk_level", "")
    if not risk.startswith("HIGH_RISK"):
        return
    payload = {
        "event": "high_risk_detected",
        "analysis_id": result.get("analysis_id", ""),
        "risk_level": risk,
        "risk_score": result.get("classification", {}).get("risk_score", 0),
        "timestamp": result.get("analysis_timestamp", ""),
    }
    headers = {"Content-Type": "application/json"}
    if _WEBHOOK_SECRET:
        headers["X-Webhook-Secret"] = _WEBHOOK_SECRET
    try:
        httpx.post(_WEBHOOK_URL, json=payload, headers=headers, timeout=5.0)
    except Exception:
        pass   # webhook failure must never affect the response


# ---------------------------------------------------------------------------
# In-memory stats store
# ---------------------------------------------------------------------------
# Aggregate counters only, persisted in SQLite (survive restarts; no text).
_metrics = MetricsStore()

# Feedback store keyed by analysis_id
_feedback_store: dict[str, dict] = {}

# Rolling store of recent analyses (max 1 000) for export
_recent_analyses: deque[dict] = deque(maxlen=1000)

# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class AnalysisRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS, description="Post text to analyse.")


class BatchAnalysisRequest(BaseModel):
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH,
        description="Posts to analyse (max 10, each at most 2000 characters).",
    )

    @field_validator("texts")
    @classmethod
    def check_batch_size(cls, v: list[str]) -> list[str]:
        if len(v) > 10:
            raise ValueError("Batch size must not exceed 10 texts.")
        if any(len(t) > MAX_TEXT_CHARS for t in v):
            raise ValueError(f"Each text must be at most {MAX_TEXT_CHARS} characters.")
        if any(not t.strip() for t in v):
            raise ValueError("Each text in the batch must be non-empty.")
        return v


_VALID_LABELS = frozenset({
    "HIGH_RISK",
    "HIGH_RISK_SELF_HARM",
    "HIGH_RISK_HARM_TO_OTHERS",
    "MODERATE_RISK",
    "LOW_RISK",
})


class FeedbackRequest(BaseModel):
    analysis_id: str = Field(..., description="ID of the analysis result being corrected.")
    correct_label: str = Field(..., description="The correct risk label.")
    predicted_label: str = Field("", description="What the system predicted (include for learning).")
    text: str = Field("", description="Original post text (include for learning).")
    user_comment: str = Field("", description="Optional free-text comment from the reviewer.")

    @field_validator("correct_label")
    @classmethod
    def validate_label(cls, v: str) -> str:
        if v not in _VALID_LABELS:
            raise ValueError(f"correct_label must be one of {sorted(_VALID_LABELS)}")
        return v

    @field_validator("predicted_label")
    @classmethod
    def validate_predicted(cls, v: str) -> str:
        if v and v not in _VALID_LABELS:
            raise ValueError(f"predicted_label must be empty or one of {sorted(_VALID_LABELS)}")
        return v


# ---------------------------------------------------------------------------
# Background task helpers
# ---------------------------------------------------------------------------

def _record_analysis(result: dict) -> None:
    """Update persisted aggregate counters after an analysis completes."""
    risk_level = result.get("classification", {}).get("risk_level", "LOW_RISK")
    _metrics.record_analysis(risk_level, result.get("processing_time_ms", 0))

    # Store a lightweight record for export
    _recent_analyses.append({
        "analysis_id": result.get("analysis_id", ""),
        "timestamp": result.get("analysis_timestamp", ""),
        "risk_level": risk_level,
        "risk_score": result.get("classification", {}).get("risk_score", 0),
        "confidence": result.get("classification", {}).get("confidence", 0),
        "processing_time_ms": result.get("processing_time_ms", 0),
    })

    # Fire webhook for HIGH_RISK (best-effort, non-blocking)
    _fire_webhook(result)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/health", tags=["Meta"])
async def health_check() -> dict:
    """Return service health and the exact engine and rule versions in use."""
    return {"status": "ok", "inference": "local CPU only", "versions": VERSIONS}


@router.get("/stats", tags=["Meta"])
def get_stats(_: None = Depends(_require_admin)) -> dict:
    """Persisted aggregate counts (admin only). No text, ids or IPs."""
    return _metrics.snapshot()


@router.get("/feedback/stats", tags=["Feedback"])
async def get_feedback_stats(_: None = Depends(_require_admin)) -> dict:
    """Return summary statistics about saved human corrections."""
    return feedback_stats()


@router.get("/retrain/status", tags=["Learning"])
async def retrain_status() -> dict:
    """Return the current auto-retrain scheduler status."""
    try:
        from app.agents.retrain_scheduler import scheduler_status
        return scheduler_status()
    except Exception as exc:
        logger.error("retrain status failed: %s", type(exc).__name__)
        return {"error": "unavailable"}


@router.post("/retrain/trigger", tags=["Learning"])
async def trigger_retrain(
    background_tasks: BackgroundTasks,
    _: None = Depends(_require_admin),
) -> dict:
    """
    Manually trigger ML retraining with current feedback data.

    Runs in background — returns immediately. Check logs for result.
    Requires admin API key if ``ADMIN_API_KEY`` env var is set.
    """
    def _do_retrain() -> None:
        from app.agents.retrain_scheduler import _run_retrain, _record_retrain
        if _run_retrain():
            _record_retrain()

    background_tasks.add_task(_do_retrain)
    return {"status": "accepted", "message": "Retraining started in background. Check server logs for progress."}


@router.get("/feedback/patterns", tags=["Feedback"])
async def get_learned_patterns(_: None = Depends(_require_admin)) -> dict:
    """
    Analyse saved corrections to surface new expression patterns the system is missing.

    Returns a drift report with:
    - Coverage gap rate (% of corrections that were under-detections)
    - Top phrases that keep slipping through
    - New phrase candidates to add to the lexicon
    - Recommendation on when to retrain
    """
    try:
        from app.agents.pattern_learner import drift_report
        return drift_report()
    except Exception as exc:
        logger.error("drift report failed: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Pattern report failed.") from None


@router.get("/export", tags=["Export"])
async def export_analyses(
    format: str = Query("json", pattern="^(json|csv)$"),
    limit: int = Query(500, ge=1, le=1000),
    _: None = Depends(_require_admin),
) -> StreamingResponse:
    """
    Export recent analyses as JSON or CSV.

    Requires ``X-API-Key`` header matching ``ADMIN_API_KEY`` env var
    (open if ``ADMIN_API_KEY`` is not set).

    Query params:
      - ``format`` — ``json`` (default) or ``csv``
      - ``limit``  — max rows to return (1–1 000, default 500)
    """
    records = list(_recent_analyses)[-limit:]

    if format == "csv":
        output = io.StringIO()
        if records:
            writer = csv.DictWriter(output, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
        else:
            output.write("no data\n")
        output.seek(0)
        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=mindguard_export.csv"},
        )

    # JSON
    payload = json.dumps({"total": len(records), "records": records}, indent=2)
    return StreamingResponse(
        iter([payload]),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=mindguard_export.json"},
    )


def _analyze_one(text: str) -> dict:
    result = _engine.analyze(text)
    result["analysis_id"] = str(uuid.uuid4())
    result["versions"] = VERSIONS
    return result


@router.post("/analyze", tags=["Analysis"])
def analyze_text(request: AnalysisRequest, background_tasks: BackgroundTasks) -> dict:
    """
    Analyse one post with the local engine.

    Decision support only: LOW_RISK means no high-risk signal was detected,
    not that the person is safe.
    """
    try:
        result = _analyze_one(request.text)
    except Exception as exc:
        logger.error("analysis failed: %s", type(exc).__name__)  # never log the post
        raise HTTPException(status_code=500, detail="Analysis failed.") from None
    background_tasks.add_task(_record_analysis, result)
    return result


@router.post("/analyze/batch", tags=["Analysis"])
def analyze_batch(request: BatchAnalysisRequest, background_tasks: BackgroundTasks) -> dict:
    """Analyse up to 10 posts; results keep input order, each with its own analysis_id."""
    results, failed = [], []
    for idx, text in enumerate(request.texts):
        try:
            result = _analyze_one(text)
        except Exception as exc:  # noqa: BLE001
            logger.error("batch item %d failed: %s", idx, type(exc).__name__)
            failed.append(idx)
            results.append({"index": idx, "error": True})
            continue
        results.append(result)
        background_tasks.add_task(_record_analysis, result)
    return {
        "total": len(request.texts),
        "succeeded": len(request.texts) - len(failed),
        "failed": len(failed),
        "failed_indexes": failed or None,
        "results": results,
    }


@router.post("/feedback", tags=["Feedback"])
async def submit_feedback(
    request: FeedbackRequest,
    background_tasks: BackgroundTasks,
    is_reviewer: bool = Depends(_is_reviewer),
    key: str | None = Depends(_api_key_header),
) -> dict:
    """
    Submit a correction for a previous analysis result.

    Anyone may submit (counted in memory, no text kept). Only reviewer/admin
    keys persist the correction, so anonymous callers cannot poison training
    data. Post text is persisted only when FEEDBACK_STORE_TEXT=true.
    """
    can_learn = is_reviewer and bool(request.text)
    entry = {
        "analysis_id": request.analysis_id,
        "correct_label": request.correct_label,
        "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _feedback_store[request.analysis_id] = entry

    # Persist correction for continuous learning (non-blocking)
    def _persist_and_increment() -> None:
        _metrics.record_feedback()
        if can_learn:
            try:
                from app.agents.signal_engine import analyze_signals
                signal_report = analyze_signals(request.text)
                save_correction(
                    analysis_id=request.analysis_id,
                    text=request.text,
                    predicted_label=request.predicted_label or "UNKNOWN",
                    correct_label=request.correct_label,
                    user_comment=request.user_comment,
                    signal_report=signal_report,
                    reviewer=key,
                )
            except Exception as exc:  # best-effort, but never silent
                logger.error("feedback persistence failed: %s", type(exc).__name__)

    background_tasks.add_task(_persist_and_increment)

    return {
        "status": "accepted",
        "analysis_id": request.analysis_id,
        "message": "Feedback recorded." + (" Saved for continuous learning." if can_learn else ""),
        "learning_enabled": can_learn,
    }


@router.delete("/records/{analysis_id}", tags=["Privacy"])
def delete_record(analysis_id: str, _: None = Depends(_require_admin)) -> dict:
    """
    Delete everything held for one analysis: persisted feedback on disk,
    the in-memory feedback entry and the recent-analysis record.
    """
    removed_feedback = feedback_delete(analysis_id)
    removed_memory = int(_feedback_store.pop(analysis_id, None) is not None)
    before = len(_recent_analyses)
    kept = [r for r in _recent_analyses if r.get("analysis_id") != analysis_id]
    _recent_analyses.clear()
    _recent_analyses.extend(kept)
    return {
        "analysis_id": analysis_id,
        "deleted": {
            "persisted_feedback": removed_feedback,
            "feedback_in_memory": removed_memory,
            "recent_analysis_records": before - len(kept),
        },
    }


# ---------------------------------------------------------------------------
# Guided check-in (stateless: the client holds the answers, nothing is stored)
# ---------------------------------------------------------------------------

class CheckinRequest(BaseModel):
    answers: dict = Field(default_factory=dict, max_length=64, description="Answers so far, keyed by question id.")


@router.post("/checkin/next", tags=["Check-in"])
def checkin_next(request: CheckinRequest, background_tasks: BackgroundTasks) -> dict:
    """Return the next question, or the assessment once the agent has enough. Answers are never stored or logged."""
    from app.agents.checkin import turn
    start = time.time()
    try:
        out = turn(request.answers)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except Exception as exc:
        logger.error("checkin failed: %s", type(exc).__name__)  # never log answers
        raise HTTPException(status_code=500, detail="Check-in failed.") from None
    if out["done"]:
        level = out["result"]["safety"]["level"]
        background_tasks.add_task(_metrics.record_analysis, level, int((time.time() - start) * 1000))
    return out


@router.post("/checkin/report", tags=["Check-in"])
def checkin_report(request: CheckinRequest,
                   mode: str = Query("personal", pattern="^(personal|professional)$")) -> StreamingResponse:
    """PDF report of a FINISHED check-in, built in memory. An unfinished session gets 409, so a
    partial check-in can never be shown as a completed negative screen. Nothing is stored or logged."""
    from app.agents.checkin import turn
    from app.agents.checkin_report import build_pdf
    try:
        out = turn(request.answers)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    if not out["done"]:
        raise HTTPException(status_code=409, detail="The check-in is not finished yet.")
    try:
        pdf = build_pdf(out["result"], mode)
    except Exception as exc:
        logger.error("checkin report failed: %s", type(exc).__name__)  # never log answers
        raise HTTPException(status_code=500, detail="Could not build the report.") from None
    return StreamingResponse(io.BytesIO(pdf), media_type="application/pdf",
                             headers={"Content-Disposition": f'attachment; filename="{"my-checkin-report" if mode == "personal" else "checkin-summary-for-professional"}.pdf"',
                                      "Cache-Control": "no-store"})

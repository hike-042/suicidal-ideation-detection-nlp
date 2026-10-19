import csv
import hmac
import io
import json
import os
import time
import uuid
from collections import deque
from typing import Any

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, field_validator

from app.agents.orchestrator import AgentOrchestrator, MLFallbackClassifier
from app.agents.feedback_store import save_correction, stats as feedback_stats

router = APIRouter()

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
        "text_preview": (result.get("text", "") or "")[:120],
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
_stats: dict[str, Any] = {
    "total_analyses": 0,
    "total_processing_time_ms": 0,
    "risk_level_counts": {
        "HIGH_RISK": 0,
        "HIGH_RISK_SELF_HARM": 0,
        "HIGH_RISK_HARM_TO_OTHERS": 0,
        "MODERATE_RISK": 0,
        "LOW_RISK": 0,
    },
    "feedback_count": 0,
    "tier_counts": {
        "keyword_prefilter": 0,
        "haiku": 0,
        "sonnet_escalation": 0,
        "ml_fallback": 0,
        "cache_hit": 0,
    },
}

# Feedback store keyed by analysis_id
_feedback_store: dict[str, dict] = {}

# Rolling store of recent analyses (max 1 000) for export
_recent_analyses: deque[dict] = deque(maxlen=1000)

# Cached agent instances (created once per process)
_orchestrator: AgentOrchestrator | None = None
_fallback: MLFallbackClassifier | None = None


def _get_orchestrator() -> AgentOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = AgentOrchestrator()
    return _orchestrator


def _get_fallback() -> MLFallbackClassifier:
    global _fallback
    if _fallback is None:
        _fallback = MLFallbackClassifier()
    return _fallback


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class AnalysisRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Social media post text to analyse.")
    use_ml_fallback: bool = Field(
        False,
        description="Use keyword-heuristic fallback instead of the Claude API.",
    )


class BatchAnalysisRequest(BaseModel):
    texts: list[str] = Field(
        ...,
        min_length=1,
        description="List of social media posts to analyse (max 10).",
    )
    use_ml_fallback: bool = Field(False)

    @field_validator("texts")
    @classmethod
    def check_batch_size(cls, v: list[str]) -> list[str]:
        if len(v) > 10:
            raise ValueError("Batch size must not exceed 10 texts.")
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
    """Update in-memory stats after an analysis completes."""
    _stats["total_analyses"] += 1
    _stats["total_processing_time_ms"] += result.get("processing_time_ms", 0)

    risk_level = result.get("classification", {}).get("risk_level", "LOW_RISK")
    if risk_level in _stats["risk_level_counts"]:
        _stats["risk_level_counts"][risk_level] += 1
        if risk_level in {"HIGH_RISK_SELF_HARM", "HIGH_RISK_HARM_TO_OTHERS"}:
            _stats["risk_level_counts"]["HIGH_RISK"] += 1

    # Track which tier handled this request
    tier = result.get("tier_used", "")
    if result.get("cache_hit"):
        _stats["tier_counts"]["cache_hit"] += 1
    elif tier in _stats["tier_counts"]:
        _stats["tier_counts"][tier] += 1

    # Store a lightweight record for export
    _recent_analyses.append({
        "analysis_id": result.get("analysis_id", ""),
        "timestamp": result.get("analysis_timestamp", ""),
        "text_preview": (result.get("text", "") or "")[:200],
        "risk_level": risk_level,
        "risk_score": result.get("classification", {}).get("risk_score", 0),
        "confidence": result.get("classification", {}).get("confidence", 0),
        "tier_used": tier,
        "processing_time_ms": result.get("processing_time_ms", 0),
        "escalated": result.get("escalated", False),
    })

    # Fire webhook for HIGH_RISK (best-effort, non-blocking)
    _fire_webhook(result)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/health", tags=["Meta"])
async def health_check() -> dict:
    """Return service health status."""
    return {
        "status": "ok",
        "agents": [
            "normalization_agent - repairs merged words and slang before analysis",
            "keyword_prefilter (0 tokens)",
            "unified_haiku - classify + explain + recommend",
            "escalation_sonnet - edge cases and high-risk verification",
            "motivation_haiku - personalised coping and support",
        ],
        "architecture": "tiered: Tier0 keyword -> Tier1 Haiku -> Tier2 Sonnet -> Tier3 Motivation",
        "cost_model": "~90% cheaper than 3-call Opus architecture",
    }


@router.get("/stats", tags=["Meta"])
async def get_stats() -> dict:
    """Return in-memory analysis statistics including cache and tier breakdown."""
    total = _stats["total_analyses"]
    avg_ms = _stats["total_processing_time_ms"] / total if total > 0 else 0

    # Pull live cache stats from the orchestrator if available
    cache_info: dict = {}
    try:
        orch = _get_orchestrator()
        cache_info = orch.cache_stats()
    except Exception:
        pass

    return {
        "total_analyses": total,
        "average_processing_time_ms": round(avg_ms, 2),
        "risk_level_counts": _stats["risk_level_counts"],
        "feedback_count": _stats["feedback_count"],
        "tier_counts": _stats.get("tier_counts", {}),
        "cache": cache_info,
    }


@router.get("/cache/stats", tags=["Meta"])
async def get_cache_stats() -> dict:
    """Return detailed cache statistics."""
    try:
        return _get_orchestrator().cache_stats()
    except Exception as exc:
        return {"error": str(exc)}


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
        return {"error": str(exc)}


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
        raise HTTPException(status_code=500, detail=str(exc)) from exc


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


@router.post("/cache/clear", tags=["Meta"])
async def clear_cache(_: None = Depends(_require_admin)) -> dict:
    """Clear the result cache (admin endpoint)."""
    try:
        from app.agents.cache import get_cache
        get_cache().clear()
        return {"status": "cleared", "message": "Result cache cleared successfully."}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/analyze", tags=["Analysis"])
async def analyze_text(
    request: AnalysisRequest,
    background_tasks: BackgroundTasks,
) -> dict:
    """
    Analyse a single social media post for suicidal ideation risk.

    Uses all three Claude agents (classifier → explainer + recommender in
    parallel) unless ``use_ml_fallback`` is True, in which case a
    keyword-heuristic classifier is used instead.
    """
    analysis_id = str(uuid.uuid4())

    try:
        if request.use_ml_fallback:
            result = _get_fallback().analyze(request.text)
        else:
            result = _get_orchestrator().analyze(request.text)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {exc}",
        ) from exc

    result["analysis_id"] = analysis_id
    background_tasks.add_task(_record_analysis, result)
    return result


@router.post("/analyze/batch", tags=["Analysis"])
async def analyze_batch(
    request: BatchAnalysisRequest,
    background_tasks: BackgroundTasks,
) -> dict:
    """
    Analyse up to 10 social media posts in a single request.

    Results are returned in the same order as the input texts.
    Each result includes its own ``analysis_id``.
    """
    results = []
    errors = []

    agent = _get_fallback() if request.use_ml_fallback else _get_orchestrator()

    for idx, text in enumerate(request.texts):
        analysis_id = str(uuid.uuid4())
        try:
            if request.use_ml_fallback:
                result = _get_fallback().analyze(text)
            else:
                result = _get_orchestrator().analyze(text)
            result["analysis_id"] = analysis_id
            results.append(result)
            background_tasks.add_task(_record_analysis, result)
        except Exception as exc:  # noqa: BLE001
            error_entry = {
                "index": idx,
                "text": text[:100],
                "error": str(exc),
                "analysis_id": analysis_id,
            }
            errors.append(error_entry)
            results.append({
                "analysis_id": analysis_id,
                "text": text,
                "error": True,
                "error_detail": str(exc),
            })

    return {
        "total": len(request.texts),
        "succeeded": len(results) - len(errors),
        "failed": len(errors),
        "results": results,
        "errors": errors if errors else None,
    }


@router.post("/feedback", tags=["Feedback"])
async def submit_feedback(
    request: FeedbackRequest,
    background_tasks: BackgroundTasks,
    is_reviewer: bool = Depends(_is_reviewer),
) -> dict:
    """
    Submit a correction or annotation for a previous analysis result.

    Anyone may submit (counted in-memory). Only reviewer/admin keys persist
    the correction into the retraining set, so anonymous callers cannot
    poison training data.
    """
    can_learn = is_reviewer and bool(request.text)
    entry = {
        "analysis_id": request.analysis_id,
        "correct_label": request.correct_label,
        "user_comment": request.user_comment,
        "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _feedback_store[request.analysis_id] = entry

    # Persist correction for continuous learning (non-blocking)
    def _persist_and_increment() -> None:
        _stats["feedback_count"] += 1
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
                )
            except Exception:
                pass  # learning is best-effort, never break the response

    background_tasks.add_task(_persist_and_increment)

    return {
        "status": "accepted",
        "analysis_id": request.analysis_id,
        "message": "Feedback recorded." + (" Saved for continuous learning." if can_learn else ""),
        "learning_enabled": can_learn,
    }


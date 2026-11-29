import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from app.api.routes import router

# ---------------------------------------------------------------------------
# Rate limiter — configurable via RATE_LIMIT env var (default 60/minute)
# ---------------------------------------------------------------------------
_RATE_LIMIT = os.environ.get("RATE_LIMIT", "60/minute")
limiter = Limiter(key_func=get_remote_address, default_limits=[_RATE_LIMIT])

# Supported deployment: ONE worker process. Both the rate-limit counters
# (slowapi in-memory storage) and the feedback-file lock are per process, so
# N workers would silently allow N x RATE_LIMIT and race on feedback writes.
# Scaling out needs a shared rate-limit store and a database for feedback
# first (docs/DEPLOYMENT.md). uvicorn reads WEB_CONCURRENCY as its worker
# count, so checking it here keeps the two in agreement.
if int(os.environ.get("WEB_CONCURRENCY", "1") or "1") > 1:
    raise RuntimeError(
        "WEB_CONCURRENCY > 1 is not supported: this server must run as a single worker "
        "(per-process rate limiting and feedback locking). See docs/DEPLOYMENT.md."
    )


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent  # app/
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    logger.info("Risk classifier API starting (local engine only, no cloud inference).")

    # Auto-retraining overwrites model artifacts while serving, which breaks
    # reproducibility. Opt in explicitly; offline retraining is the default.
    if os.environ.get("RETRAIN_AUTOSTART", "false").lower() == "true":
        try:
            from app.agents.retrain_scheduler import start_scheduler
            start_scheduler()
        except Exception as exc:
            logger.warning("Could not start retrain scheduler: %s", exc)

    yield


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    lifespan=lifespan,
    title="Suicidal Ideation Detection API",
    description=(
        "Experimental decision-support classifier for self-harm and "
        "harm-to-others risk signals in short posts. Runs locally on CPU; "
        "no cloud inference. Not clinically validated; results need human review."
    ),
    version="1.0.0",
    contact={
        "name": "Mental Health NLP Research",
        "url": "https://github.com/your-org/suicidal-ideation-detection",
    },
    license_info={
        "name": "MIT",
    },
    docs_url="/docs",
    redoc_url="/redoc",
)

# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)

# ---------------------------------------------------------------------------
# CORS - explicit origins from CORS_ORIGINS (comma-separated). No credentials:
# auth uses the X-API-Key header, never cookies.
# ---------------------------------------------------------------------------
_CORS_ORIGINS = [o.strip() for o in os.environ.get("CORS_ORIGINS", "http://localhost:8000").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Static files & templates
# ---------------------------------------------------------------------------
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
else:
    logger.warning("Static directory not found at %s. /static will not be served.", STATIC_DIR)

templates: Jinja2Templates | None = None
if TEMPLATES_DIR.exists():
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
else:
    logger.warning(
        "Templates directory not found at %s. The root route will return a plain response.",
        TEMPLATES_DIR,
    )

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(router, prefix="/api/v1")
app.include_router(router, prefix="/api", include_in_schema=False)  # legacy alias for the current frontend

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    return Response(status_code=204)


@app.get("/", response_class=HTMLResponse, tags=["Frontend"], include_in_schema=False)
async def root() -> HTMLResponse:
    """Serve the main frontend page."""
    html_file = TEMPLATES_DIR / "index.html"
    if html_file.exists():
        return FileResponse(str(html_file), media_type="text/html")

    # Fallback if templates directory is missing
    return HTMLResponse(
        content=(
            "<html><body>"
            "<h1>MindGuard | AI Mental Wellness Analyser</h1>"
            "<p>Templates directory not found. "
            "Visit <a href='/docs'>/docs</a> for the interactive API documentation.</p>"
            "</body></html>"
        ),
        status_code=200,
    )


@app.get("/checkin", response_class=HTMLResponse, tags=["Frontend"], include_in_schema=False)
async def checkin_page() -> HTMLResponse:
    """Serve the guided check-in page."""
    return FileResponse(str(TEMPLATES_DIR / "checkin.html"), media_type="text/html")


@app.get("/dashboard", response_class=HTMLResponse, tags=["Frontend"], include_in_schema=False)
async def dashboard() -> HTMLResponse:
    """Serve the analytics dashboard page."""
    html_file = TEMPLATES_DIR / "dashboard.html"
    if html_file.exists():
        return FileResponse(str(html_file), media_type="text/html")
    return HTMLResponse("<html><body><p>Dashboard template not found.</p></body></html>", status_code=404)


@app.get("/api/info", tags=["Meta"])
async def api_info() -> dict:
    """Return project metadata and endpoint overview."""
    from app.api.routes import VERSIONS
    return {
        "project": "Risk signal classifier (decision support)",
        "versions": VERSIONS,
        "inference": "local CPU only; no cloud or LLM calls",
        "disclaimer": "Not clinically validated. LOW_RISK means no high-risk signal was detected, not that a person is safe.",
        "endpoints": {
            "POST /api/v1/analyze": "Analyse a single post.",
            "POST /api/v1/analyze/batch": "Analyse up to 10 posts.",
            "GET /api/v1/health": "Health check.",
            "GET /api/v1/stats": "Aggregate counts (no text).",
            "POST /api/v1/feedback": "Submit label corrections.",
            "GET /docs": "Interactive API documentation.",
        },
    }

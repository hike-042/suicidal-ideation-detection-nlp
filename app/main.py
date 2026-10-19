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
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    primary_provider = os.environ.get("LLM_PRIMARY_PROVIDER", "openrouter")
    fallback_provider = os.environ.get("LLM_FALLBACK_PROVIDER", "openrouter")

    if api_key:
        masked = api_key[:8] + "..." + api_key[-4:] if len(api_key) > 12 else "***"
        logger.info("ANTHROPIC_API_KEY detected (%s). Anthropic override is available.", masked)
    else:
        logger.info("ANTHROPIC_API_KEY not set. Using OpenRouter-only mode.")

    if openrouter_key:
        masked_or = openrouter_key[:8] + "..." + openrouter_key[-4:] if len(openrouter_key) > 12 else "***"
        logger.info("OPENROUTER_API_KEY detected (%s). OpenRouter mode ready.", masked_or)
    else:
        logger.warning(
            "OPENROUTER_API_KEY not set. LLM calls will fail. "
            "Set OPENROUTER_API_KEY in Vercel dashboard or use use_ml_fallback=true."
        )

    logger.info("LLM routing: primary=%s fallback=%s", primary_provider, fallback_provider)
    logger.info("MindGuard API v1.0.0 starting up.")

    # Start background retrain scheduler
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
        "A tiered NLP system for detecting and classifying suicidal ideation "
        "in social media posts. Uses a keyword prefilter, a unified Claude "
        "analysis agent, escalation for ambiguous/high-risk cases, and a "
        "motivation layer."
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
# CORS - allow all origins in development
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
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
app.include_router(router, prefix="/api")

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
    return {
        "project": "Suicidal Ideation Detection in Social Media",
        "version": "1.0.0",
        "description": (
            "Tiered NLP pipeline using normalization, rule-based signal analysis, "
            "and routed LLM calls to classify self-harm and harm-to-others risk, "
            "explain linguistic markers, recommend interventions, and generate "
            "support content."
        ),
        "llm_routing": {
            "primary_provider": os.environ.get("LLM_PRIMARY_PROVIDER", "openrouter"),
            "fallback_provider": os.environ.get("LLM_FALLBACK_PROVIDER", "openrouter"),
            "openrouter_fast_model": os.environ.get("OPENROUTER_FAST_MODEL", "openrouter/free"),
            "openrouter_smart_model": os.environ.get("OPENROUTER_SMART_MODEL", "openrouter/free"),
        },
        "agents": {
            "normalization_agent": {
                "description": "Repairs merged words, slang, and generation-specific phrasing before analysis.",
                "model": "local rules",
            },
            "keyword_prefilter": {
                "description": "Zero-token rules for obvious high/moderate/low-risk phrases.",
                "model": "local rules",
            },
            "unified_analysis": {
                "description": "Classifies risk, explains markers, and recommends interventions.",
                "model": "claude-haiku / claude-sonnet",
            },
            "motivation": {
                "description": "Adds supportive coping strategies and motivational guidance.",
                "model": "claude-haiku",
            },
        },
        "endpoints": {
            "POST /api/analyze": "Analyse a single post.",
            "POST /api/analyze/batch": "Analyse up to 10 posts.",
            "GET /api/health": "Health check.",
            "GET /api/stats": "In-memory usage statistics.",
            "POST /api/feedback": "Submit label corrections.",
            "GET /api/info": "This endpoint.",
            "GET /docs": "Interactive Swagger UI.",
            "GET /redoc": "ReDoc documentation.",
        },
        "crisis_resources": {
            "988_lifeline": "Call or text 988 (US)",
            "crisis_text_line": "Text HOME to 741741",
            "iasp": "https://www.iasp.info/resources/Crisis_Centres/",
        },
    }

# Deployment: Local-First Inference Server

The backend classifies text **on the host CPU**. No cloud AI or LLM API is called and no API key is needed for classification.
The frontend (currently served by FastAPI from `app/templates`) can be split out and deployed separately; it only calls `/api/v1/*`.

> No production migration or paid hosting has been set up. Any change in that direction needs approval first.

## 1. Local development

```powershell
pip install -r requirements-train.txt    # full: training, evaluation, tests
python run.py --reload                    # http://localhost:8000
python -m unittest discover -s tests
```

Server-only install (what the container uses):
```powershell
pip install -r requirements-runtime.txt   # fastapi, uvicorn, jinja2, dotenv, pydantic, anyio, slowapi, httpx
```

## 2. Offline inference
- The engine (`app/agents/local_engine.py`) is pure Python rules: no model download and no network access.
- `tests/test_offline_privacy.py` blocks network sockets and checks that classification still works and that no LLM SDK is imported.
- Every result carries `versions.engine` and `versions.rules_sha256`, a hash of all the rule files, so each prediction can be traced to an exact rule set.
- From P3 onward, encoder models will live in `models/<name>/<revision>/` with a `manifest.json` (SHA-256, revision, license), downloaded once by `scripts/fetch_models.py` and verified at startup. Inference will never download.

## 3. Container

```bash
docker build -t risk-classifier .
docker run --rm -p 8000:8000 \
  -e ADMIN_API_KEY=... -e REVIEWER_API_KEY=... \
  -e CORS_ORIGINS=https://your-frontend.example \
  risk-classifier
```

- Image: `python:3.13-slim`, non-root user, health check on `/api/v1/health`.
- Copies only `app/` and `src/data/generation_lexicon.py`. Vercel config was removed: the container is the only supported backend runtime (`tests/test_deployment_config.py` enforces this). Datasets, outputs, tests and training code are excluded (`.dockerignore`).
- One uvicorn worker per container (enforced). Throughput figures are per worker.
- After deploying, run `python -m scripts.smoke_test --base-url <url>` (health, versions, a known HIGH, LOW notice, input cap, admin endpoints closed).
- Docker was not available on the build machine. The runtime dependency set was checked by installing `requirements-runtime.txt` into a clean virtual environment and smoke-testing the copied files (health, analyze, frontend all returned 200; no NumPy, pandas, scikit-learn, torch or Anthropic modules loaded). **Build the image once before relying on it.**

### Environment variables
| Variable | Default | Purpose |
|---|---|---|
| `ADMIN_API_KEY` | unset (admin endpoints return 503) | dashboard, export, feedback reports |
| `REVIEWER_API_KEY` | unset | reviewers may save corrections for retraining |
| `CORS_ORIGINS` | `http://localhost:8000` | comma-separated allowed origins; credentials are disabled |
| `RATE_LIMIT` | `60/minute` | per client IP (slowapi) |
| `WEBHOOK_URL` / `WEBHOOK_SECRET` | unset | HIGH-risk notification: id, label, score and time only, never text |
| `RETRAIN_AUTOSTART` | `false` | keep false; model files must not change while serving |
| `FEEDBACK_STORE_TEXT` | `false` | store post text and comments with reviewer corrections (only while collecting retraining data) |
| `FEEDBACK_RETENTION_DAYS` | `90` | feedback records older than this are purged on every read and write |
| `WEB_CONCURRENCY` | `1` | worker processes (see rate limiting below) |
| `METRICS_DB` | `data/state/metrics.sqlite3` | persisted aggregate counters (no text, ids or IPs) |

**Single worker, enforced.** `app/main.py` refuses to start with `WEB_CONCURRENCY > 1`. Rate-limit counters (slowapi in-memory storage) and the feedback-file lock are per process, so N workers would silently allow `N × RATE_LIMIT` and race on feedback writes. One worker handles about 1,400 posts/s with the rules engine. To scale out later: move rate limiting to a shared store (slowapi `storage_uri`, e.g. Redis) or the reverse proxy, move feedback to a database, then lift the guard.

## 4. Measured resource use (rules engine, AMD Zen 3 laptop, Python 3.13)
| Metric | Value | Source |
|---|---|---|
| RSS per worker after 2,000 analyses | 66 MB | ad-hoc measurement, 2026-10-20 |
| End-to-end latency p50 / p95 / p99 | 0.66 / 1.09 / 1.29 ms | `outputs/experiments/p6_local_only/perf.json` |
| Worst case (2,778-char input, above the 2,000 cap) | about 32 ms | ad-hoc |
| Throughput per worker | about 1,400 posts/s | perf.json |
| Cold import | 0.17 s | perf.json |

Sizing: one worker uses about 66 MB. Leave headroom: **512 MB** is comfortable today.
After P3 (encoder): expect roughly +100–300 MB per worker for an ONNX MiniLM-class model, plus about 10 ms per post. Measure again then; do not size from this estimate.

## 5. Expected hosting cost (indicative, unverified; check the provider page before buying)
| Option | Spec | Approx. monthly | Notes |
|---|---|---|---|
| Hetzner Cloud CX23 | 2 vCPU, 4 GB | about €5.50 + VAT (EU) | VM; you run Docker yourself; most headroom for P3 |
| Render Starter web service | 0.5 vCPU, 512 MB | about $7 + workspace fee | managed; enough for rules today, tight after P3 |
| Your own machine | any | €0 | fine for demos; not for real users |

Sources for prices: third-party 2026 summaries, not the providers' live pricing pages. Prices change; confirm before choosing.

## 5b. Model artifacts in production
- The current server loads **no** serialized model (the rules engine needs none).
- When P3 adds artifacts: mount them **read-only** (`-v /srv/models:/srv/models:ro`). The image's `app/` (including `app/model_manifest.json`) is copied as root and run as the non-root `app` user, so the running process cannot edit code or the trusted manifest.
- Only approved artifacts load (`python -m scripts.approve_artifacts --reviewer <id> <path>`, then commit the manifest). Restrict who can merge changes to `app/model_manifest.json` (CODEOWNERS / branch protection).
- Residual risk and migration plan: `docs/KNOWN_RISKS.md` (R1).

## 6. Feedback data (retention and deletion)
- Only callers with a reviewer or admin key persist corrections (`data/feedback/corrections.jsonl`).
- **Default: no post text.** A record keeps labels, error type, matched evidence phrases, a pseudonymous reviewer ID (12 hex chars of SHA-256 of the key; no names, no stored mapping) and a timestamp. Text and comments are kept only with `FEEDBACK_STORE_TEXT=true`.
- **Retention:** `FEEDBACK_RETENTION_DAYS` (default 90), enforced by purging on every read and write.
- **Deletion:** `DELETE /api/v1/records/{analysis_id}` (admin) removes the persisted feedback, the in-memory feedback entry and the recent-analysis record. `tests/test_feedback_store.py` checks the file on disk, not just the response.
- `/feedback/patterns` returns phrases and counts only, never post snippets.

## 7. What is not in place yet
- Recent-analysis records for export (ids and labels only) are in memory and reset on restart. Aggregate counters are persisted (`METRICS_DB`).
- TLS termination: use the host's proxy or load balancer.
- Shared rate-limit store across workers.
- Log retention policy: post text is never logged, but access logs still record IPs.


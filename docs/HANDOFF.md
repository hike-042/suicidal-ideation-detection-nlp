# Handoff — Suicidal Ideation "Next Level" (2026-10-20)

Plan lives in `docs/ROADMAP.md` (3 phases). This note is the current state, so a
second session can take Phase 2 or Phase 3 while Phase 1 continues here.

## Current state

- Repo: `D:\Suicidal Ideation`, branch with **30 uncommitted files** (+1753 lines,
  new modules: `ml_classifier.py`, `multilang.py`, `feedback_store.py`,
  `pattern_learner.py`, `retrain_scheduler.py`, `dashboard.html`, `train_ml.py`,
  Vercel files). Owner chose not to commit yet. Do not `git stash`/`reset`.
- Tests: `python -m unittest discover -s tests` → 24 pass.
- Python 3.13 on PATH; no venv.

## Measured baseline (fallback mode, no LLM)

| Set | Rows | Accuracy | Recall LOW | Recall MOD | Recall HIGH self | Recall HIGH others |
|---|---|---|---|---|---|---|
| Dev `system_benchmark.csv` | 205 | 0.888 | 1.00 | 0.84 | 0.82 | 0.85 |
| Held-out `heldout_benchmark.csv` (new) | 65 | **0.385** | 0.90 | **0.06** | **0.28** | **0.00** |

The dev score is inflated: rules were tuned on those same rows. The held-out set
(written before any fix, never to be used for tuning) is the honest number.
Nearly every error is an under-call (real risk → LOW_RISK). Two over-calls:
professional context ("suicide prevention helpline", "psychology class discussed self harm").

Command: `python -m scripts.benchmark_system --mode fallback --data data/benchmarks/heldout_benchmark.csv --output-dir outputs/benchmark/heldout_baseline`

## Root causes (verified by tracing)

1. **Normalizer erases signals.** `src/data/generation_lexicon.py` rewrites text
   ("unalive" → "dead", "giving up" → "losing the will to continue",
   "done with life" → "emotionally exhausted with life", "empty inside" → "emotionally empty");
   pattern lists then search for the original phrases. Normalization runs twice
   (NormalizationAgent, then again inside `analyze_signals`).
2. **Substring-only matching.** No composition of speaker + intent verb + target + time,
   so "i want to shoot my coworker" / "i am ready to die" score 0.
3. **TF-IDF model unused.** `models/tfidf_*.pkl` exist; `MLFallbackClassifier` never calls it.

## Phase ownership (to avoid edit conflicts)

| Phase | Owner | Files it may edit |
|---|---|---|
| 1 Safety accuracy (rules) | this session | `app/agents/signal_engine.py`, `app/agents/orchestrator.py` (KeywordPreFilter, MLFallbackClassifier), `src/data/generation_lexicon.py`, `benchmark_system.py`, `tests/`, `data/benchmarks/` |
| 2 ML model | open | `app/agents/ml_classifier.py`, `train_ml.py`, new `src/models/*`, `models/`; integration into fusion via a new function, not edits to Phase 1 rule code |
| 3 Product | open | `app/api/routes.py`, `app/templates/*`, `app/static/*`, `app/main.py`, feedback/review modules |

Shared touchpoint: `signal_engine.synthesize_risk` (fusion). Phase 2 should coordinate before changing it.

## Security blockers (verified 2026-10-20, fix before any deploy — Phase 3 files)

1. HIGH, stored XSS: `app/templates/dashboard.html:407` puts user text (`text_preview`)
   into `innerHTML` unescaped. Any `/analyze` input executes in the admin's browser.
   Fix: build rows with `textContent`, or an `esc()` helper on every interpolated value.
2. HIGH, stored XSS: `dashboard.html:426` renders `top_corrections` pairs unescaped;
   `predicted_label` in `FeedbackRequest` (`routes.py:159`) has no allowlist validator.
   Fix: validate `predicted_label` against the risk labels and escape on render.
3. MEDIUM, fail-open auth: `_require_admin` / `_require_reviewer` (`routes.py:30-42`)
   allow everything when no key env var is set; `!=` comparison is not constant-time.
   Fix: return 503 when the key is unset; use `hmac.compare_digest`.
4. MEDIUM, sensitive data exposure: `/feedback/patterns` and `/feedback/stats` have no auth
   and return user text snippets (mental-health content). Fix: require admin; drop raw text examples.

## Rules for any phase

- Never tune on `heldout_benchmark.csv`. Add new tuning rows to `system_benchmark.csv` only.
- Safety-first metric: recall on HIGH classes before accuracy. Report both sets every change.
- Output is decision support, not diagnosis. Keep the disclaimer and human-review framing.
- Crisis resources for India: Tele-MANAS 14416, KIRAN 1800-599-0019.

## Phase 1 next steps (in progress here)

1. Dual-view matching (raw + normalized text) in one shared matcher.
2. Compositional intent regex (self vs other target, readiness/decision verbs, means/method, time).
3. Professional/educational context dampener (fixes the 2 over-calls).
4. Never-miss regression test; recall-first gate.

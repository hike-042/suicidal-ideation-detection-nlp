# Phase 0 Audit: Local Risk Classifier

*2026-10-20. Internal; not for sharing until approved.*
Approved scope: P1, P6, P7 now. P2 runs in parallel. P3+ waits for human-reviewed dev data.

## 1. Architecture (before P6)

```
HTTP ─ app/main.py (FastAPI, slowapi, templates)
        └ app/api/routes.py  /api/analyze · /analyze/batch · /feedback · /stats · /export · /retrain/* · /cache/*
              │ use_ml_fallback=False (default)             use_ml_fallback=True
              ▼                                              ▼
        AgentOrchestrator                               MLFallbackClassifier
          NormalizationAgent → multilang, generation_lexicon      phrase lists (dual view)
          ResultCache (text-keyed LRU)                   analyze_signals → intent_grammar
          TFIDFClassifier (pickle)                       MotivationAgent()._fallback (templates)
          KeywordPreFilter → return
          analyze_signals → return if LOW/MOD
          UnifiedAnalysisAgent (Haiku)   ← REMOTE LLM
          UnifiedAnalysisAgent (Sonnet)  ← REMOTE LLM
          _finalise: analyze_signals again → synthesize_risk → MotivationAgent (LLM)
Offline: scripts/train_ml.py → models/*.pkl · retrain_scheduler overwrites models at runtime
```

## 2. Baseline (`outputs/experiments/p0_baseline/`)
Reproduce: `python -m scripts.run_experiment --name p0_baseline` and `python -m scripts.perf_bench --name p0_baseline`.

| Set | n | Accuracy | Macro-F1 | LOW FPR | Recall MOD / HIGH self / HIGH others |
|---|---|---|---|---|---|
| system_benchmark (tuned on) | 205 | 0.927 | 0.930 | 0.00 | 0.90 / 0.86 / 0.93 |
| dev_v2 (Claude, unreviewed) | 46 | 0.304 | 0.117 | 0.07 | 0.00 / 0.00 / 0.00 |
| held-out (frozen) | 65 | 0.508 | n/a | n/a | 0.13 / 0.39 / 0.50, final-run use only |

Performance on AMD Zen 3, 16 threads, Python 3.13:

| Stage | p50 | p95 | p99 |
|---|---|---|---|
| normalize | 0.74 ms | 1.02 | **10.75** |
| analyze_signals | 0.87 | 1.14 | 1.34 |
| tfidf_predict | 1.14 | 1.39 | 1.54 |
| end to end | 1.68 | 2.25 | **12.04** |

Cold import takes 1.5 s, first load 2.6 s, peak RSS 193 MB. Throughput is about 500 posts/s at 1, 4 and 8 threads: the rules path is GIL-bound.

## 3. Weaknesses, ranked
1. No generalization: 0/31 risky rows caught on fresh dev_v2.
2. No trustworthy selection or training data (dev tuned on; dev_v2 unreviewed; training data templated).
3. Remote LLM in the default classification path.
4. Fabricated confidence; an uncalibrated score presented like a probability.
5. Privacy: webhook sends a text preview; `/export` returns previews; feedback stores raw text; the cache shares one mutable result object across requests.
6. API: no input length cap; async routes block the event loop with CPU work; 500 responses leak exception text; no model or knowledge-base version.
7. No evidence provenance (pattern strings, not spans; summary can contradict the label).
8. Shallow context: 5-word negation window; no quote, third-person or past detection; fiction regex fires on bare words.
9. Duplicate compute and per-call regex construction, so a p99 spike of about 7× p50.
10. Unversioned pickles with no checksum; the retrain scheduler overwrites them at runtime.
11. Vercel cannot host local transformer inference.

## 4. Plan
See the approved plan in the session log; phase files and acceptance criteria:
- **P1** `scripts/run_experiment.py`, `scripts/perf_bench.py`: reproducible reports.
- **P2** `dev_v2.csv` (≥150 human rows), grouped CV by author and pair, `tests/regression/`.
- **P3** (waits for P2) `scripts/fetch_models.py`, `app/engine/encoder.py`, `scripts/compare_encoders.py`; encoders × runtimes (PyTorch, ONNX FP32, ONNX INT8).
- **P4** offset-preserving normalizer, `app/engine/context.py`, `app/engine/evidence.py`, offline `tools/discovery/` with a versioned `knowledge/` snapshot.
- **P5** `app/engine/decision.py`: two calibrated binary dimensions, out-of-fold thresholds, `review_required`.
- **P6** delete the LLM path; versioned API; input limits; safe logging; privacy fixes; container deployment docs.
- **P7** precompiled regexes; normalize once; measured before and after.
- **P8** one held-out run; model card.

## 5. Risks
Data is the critical path. Romanized Hinglish may be weak in multilingual encoders. Calibration on about 200 rows is coarse. 65 held-out rows cannot confirm 95% HIGH recall (that needs about 59 positives per class with zero misses). Hosting moves to a container.

# Suicidal Ideation and Harm-Risk Text Analysis

This project is a FastAPI-based research and demo system for analysing short-form text for mental-wellness and safety risk signals. It combines generation-aware normalization, deterministic signal rules, a compositional intent grammar, benchmark evaluation, and an interactive website UI. **All classification runs locally on CPU. No cloud AI or LLM API is called and no API key is needed.**

> Safety disclaimer: this project provides decision-support signals only. It is not a clinical diagnosis tool, emergency service, or guarantee of real-world intent. High-risk outputs should be handled with appropriate human review and local emergency procedures.

## Risk Classes

- `LOW_RISK`: neutral, positive, ordinary, or non-clinical text.
- `MODERATE_RISK`: serious distress, hopelessness, burden language, isolation, help-seeking distress, or indirect self-harm language without clear imminent action.
- `HIGH_RISK_SELF_HARM`: explicit self-harm intent, suicide intent, planning, preparation, or finality language.
- `HIGH_RISK_HARM_TO_OTHERS`: explicit or imminent threats to harm, kill, shoot, stab, or otherwise injure another person or group.

## Key Features

- FastAPI web app with an interactive text analyser.
- Normalization agent for slang, merged words, multilingual phrase expansion, and Gen-Z-style wording.
- Deterministic signal engine for explainable risk signals across multiple angles.
- Local engine only (`app/agents/local_engine.py`): offline, deterministic, roughly 1 ms per post on a laptop CPU.
- Four-class risk taxonomy separating self-harm from harm-to-others.
- Benchmark runner with 200+ labeled examples and category-level reporting.
- Regression tests for normalization, signal detection, stats, and benchmark structure.

## Run The Website

Optional settings in `.env`:

```env
ADMIN_API_KEY=change-me          # required for /dashboard, /export and the feedback reports (503 without it)
REVIEWER_API_KEY=change-me-too   # lets reviewers save corrections for retraining
CORS_ORIGINS=http://localhost:8000
RATE_LIMIT=60/minute
WEBHOOK_URL=                     # optional; receives analysis id + label only, never text
RETRAIN_AUTOSTART=false          # keep false so model files never change while serving
```

Then run:

```powershell
python run.py --reload
```

Open:

```text
http://localhost:8000
```


## Benchmark The System

Run the unit tests:

```powershell
python -m unittest discover -s tests -v
```

Run the fallback benchmark:

```powershell
python -m scripts.benchmark_system --mode fallback
```

Full experiment report (per-class P/R/F1 with confidence intervals, slices) and CPU performance:

```powershell
python -m scripts.run_experiment --name my_run
python -m scripts.perf_bench --name my_run
```

Benchmark reports are written to:

```text
outputs/benchmark/
```

The most important metrics are recall for:

- `HIGH_RISK_SELF_HARM`
- `HIGH_RISK_HARM_TO_OTHERS`
- `MODERATE_RISK`

Accuracy alone is not enough for this kind of safety-focused classifier.

## Training And Evaluation

Train classical models:

```powershell
python -m scripts.train --synthetic --models classical
```

Run the demo:

```powershell
python -m scripts.demo
```

Train the lightweight ML tier:

```powershell
python -m scripts.train_ml
```

## Important Project Areas

- `app/main.py`: FastAPI app entry point.
- `app/api/routes.py`: API routes for analysis, feedback, stats, and exports.
- `app/agents/local_engine.py`: the classification pipeline (the only one).
- `app/agents/normalizer_agent.py`: normalization stage.
- `app/agents/signal_engine.py`: deterministic multi-angle signal detection.
- `app/agents/intent_grammar.py`: speaker + intent verb + act + target grammar.
- `src/data/generation_lexicon.py`: slang, merged-word, and social-language expansion.
- `data/benchmarks/system_benchmark.csv`: labeled benchmark dataset.
- `scripts/`: CLI tools (benchmark, training, demo). Run from repo root as `python -m scripts.<name>`.
- `tests/`: regression tests.

## GitHub Framing

This repository should be presented as a research/demo project for explainable NLP risk analysis, not as a medically validated or production safety system. The benchmark helps measure behavior, but continued tuning and human oversight are required for real-world use.

# Suicidal Ideation and Harm-Risk Text Analysis

This project is a FastAPI-based research and demo system for analysing short-form text for mental-wellness and safety risk signals. It combines deterministic NLP signals, generation-aware normalization, optional LLM analysis, fallback rules, benchmark evaluation, and an interactive website UI.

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
- Fallback classifier that works without a paid API key.
- Optional OpenRouter/Anthropic LLM routing for richer analysis.
- Four-class risk taxonomy separating self-harm from harm-to-others.
- Benchmark runner with 200+ labeled examples and category-level reporting.
- Regression tests for normalization, signal detection, stats, and benchmark structure.

## Run The Website

Create a `.env` file from `.env.example` if you want API-backed analysis. For a free OpenRouter setup:

```env
OPENROUTER_API_KEY=your_openrouter_key_here
LLM_PRIMARY_PROVIDER=openrouter
LLM_FALLBACK_PROVIDER=openrouter
OPENROUTER_FAST_MODEL=openrouter/free
OPENROUTER_SMART_MODEL=openrouter/free
```

Then run:

```powershell
python run.py --reload
```

Open:

```text
http://localhost:8000
```

If you do not configure an API key, use the website's keyword fallback mode or the local fallback benchmark.

## Benchmark The System

Run the unit tests:

```powershell
python -m unittest discover -s tests -v
```

Run the fallback benchmark:

```powershell
python -m scripts.benchmark_system --mode fallback
```

Run the full orchestrator benchmark:

```powershell
python -m scripts.benchmark_system --mode orchestrator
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
- `app/agents/orchestrator.py`: tiered analysis pipeline and fallback classifier.
- `app/agents/normalizer_agent.py`: normalization stage.
- `app/agents/signal_engine.py`: deterministic multi-angle signal detection.
- `app/agents/unified_agent.py`: optional LLM-backed analysis.
- `src/data/generation_lexicon.py`: slang, merged-word, and social-language expansion.
- `data/benchmarks/system_benchmark.csv`: labeled benchmark dataset.
- `scripts/`: CLI tools (benchmark, training, demo). Run from repo root as `python -m scripts.<name>`.
- `tests/`: regression tests.

## GitHub Framing

This repository should be presented as a research/demo project for explainable NLP risk analysis, not as a medically validated or production safety system. The benchmark helps measure behavior, but continued tuning and human oversight are required for real-world use.

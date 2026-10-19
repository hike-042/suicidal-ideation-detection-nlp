# Roadmap — Next Level

Baseline (2026-10-20, fallback mode, `system_benchmark.csv`, 205 rows):
accuracy 0.888 · recall HIGH_SELF_HARM 0.82 · recall HARM_TO_OTHERS 0.85 · recall MODERATE 0.84.
All 23 errors are **under-calls** (risk labelled lower than truth); 0 over-calls.

## Root causes found

1. **Normalizer erases signals.** `generation_lexicon` rewrites phrases
   ("giving up" → "losing the will to continue", "unalive" → "dead",
   "empty inside" → "emotionally empty"), then pattern lists search for the
   original phrases on the rewritten text. Normalization also runs twice
   (NormalizationAgent, then again inside `analyze_signals`).
2. **Substring-only matching.** Every tier is exact phrase lookup. No way to
   compose *speaker + intent verb + target + time* ("i want to shoot my coworker",
   "i am ready to die").
3. **No held-out evaluation.** Rules were tuned on the same 205 rows that score them.
4. **Trained TF-IDF model is unused** in fallback mode (`models/*.pkl` exists,
   `MLFallbackClassifier` never calls it).

## Phase 1 — Safety accuracy (rules)

- [ ] Frozen held-out set `data/benchmarks/heldout_benchmark.csv`, written before any fix,
      never used for tuning. Benchmark runner reports both sets.
- [ ] "Never-miss" regression test: canonical high-risk statements must never be LOW_RISK.
- [ ] Dual-view matching: patterns match against raw text OR normalized text.
- [ ] Compositional intent grammar (regex): first-person + intent/readiness + death/harm
      verb + target (self vs other person) + optional time marker. Negation/fiction aware.
- [ ] Recall-first gate: any HIGH signal never resolves below MODERATE.
- Exit: HIGH recall ≥ 0.95 on both sets, LOW precision not worse than baseline − 0.05.

## Phase 2 — Real ML model

- [ ] Wire existing TF-IDF model into fallback as a vote (safety-max fusion).
- [ ] Fine-tune small transformer (DistilRoBERTa) on public labeled data
      (e.g. Reddit C-SSRS-style datasets), 4-class head, CPU-servable export.
- [ ] Calibrated probabilities + per-class thresholds chosen for recall.
- [ ] Ensemble: rules + transformer + optional LLM; ablation table for the report.
- Exit: held-out macro-F1 above Phase 1, no HIGH recall regression.

## Phase 3 — Product

- [ ] Conversation mode: risk trajectory across a sequence of messages (escalation detection).
- [ ] Human review queue for HIGH results (reviewed / escalated / dismissed).
- [ ] Locale crisis resources (India: Tele-MANAS 14416, KIRAN 1800-599-0019; configurable).
- [ ] Dashboard: confusion matrix, per-category recall, drift from feedback store.
- [ ] Deploy (Vercel config exists) + live link in README.

## Non-goals

Clinical validation claims. Automated action without human review.

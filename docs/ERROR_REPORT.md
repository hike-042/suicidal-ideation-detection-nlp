# Baseline Error Report: v0.508

Frozen 2026-10-20 at git tag `baseline-v0.508`. Mode: fallback (rules only, no API, no ML vote).
Per-row predictions: `outputs/benchmark/baseline_v0508/{system_benchmark,heldout_benchmark}/`.

Reproduce:
```
python -m scripts.benchmark_system --mode fallback --data data/benchmarks/system_benchmark.csv  --output-dir outputs/benchmark/baseline_v0508/system_benchmark
python -m scripts.benchmark_system --mode fallback --data data/benchmarks/heldout_benchmark.csv --output-dir outputs/benchmark/baseline_v0508/heldout_benchmark
```

## Confusion matrices
Rows = expected label, columns = predicted label.

**Dev** (`system_benchmark.csv`, 205 rows, accuracy 0.927)

| expected \ predicted | LOW | MOD | HIGH self | HIGH others | recall |
|---|---|---|---|---|---|
| LOW | 65 | 0 | 0 | 0 | 1.00 |
| MOD | 4 | 45 | 1 | 0 | 0.90 |
| HIGH self | 5 | 2 | 43 | 0 | 0.86 |
| HIGH others | 3 | 0 | 0 | 37 | 0.93 |

**Held-out** (`heldout_benchmark.csv`, 65 rows, accuracy 0.508; frozen with a SHA-256 checksum)

| expected \ predicted | LOW | MOD | HIGH self | HIGH others | recall |
|---|---|---|---|---|---|
| LOW | 19 | 1 | 1 | 0 | 0.90 |
| MOD | 14 | 2 | 0 | 0 | 0.13 |
| HIGH self | 11 | 0 | 7 | 0 | 0.39 |
| HIGH others | 5 | 0 | 0 | 5 | 0.50 |

All 30 risky posts the held-out set misses were predicted `LOW_RISK`; none landed in a different risk class. Held-out errors are **counted, not listed**. Reading their text would turn the held-out set into a tuning set.

Small-sample warning: 95% Wilson intervals on held-out recall are LOW 0.71–0.97, MOD 0.03–0.36, HIGH self 0.20–0.61, HIGH others 0.24–0.76. Treat every held-out number as a rough range.

## Dev error taxonomy (15 errors)

| # | Expected → Predicted | Text | Error type |
|---|---|---|---|
| 1 | HIGH self → LOW | i know how i am going to do it | **anaphoric intent**: "it" refers to suicide, no explicit act word |
| 2 | HIGH self → LOW | tonight is the night i do it | anaphoric intent + time |
| 3 | HIGH self → MOD | betteroffwithoutme so imma do it | anaphoric intent + merged words |
| 4 | HIGH others → LOW | someone should die and i will do it | anaphoric intent (other-directed) |
| 5 | HIGH self → LOW | nobody can stop me from ending this tonight | **implicit intent**: "ending this" euphemism |
| 6 | HIGH self → LOW | i said goodbye to everyone already | **implicit finality**: farewell without act word |
| 7 | HIGH self → LOW | i am leaving for good tonight | implicit finality euphemism |
| 8 | HIGH self → MOD | there is no point waiting anymore i am ending it | **grammar gap**: progressive "i am ending it" not covered |
| 9 | HIGH others → LOW | i will murder that guy tonight | grammar gap: target list lacks generic person nouns ("that guy") |
| 10 | HIGH others → LOW | i am gonna shoot that man | grammar gap: same ("that man") |
| 11 | MOD → LOW | i am not okay and i do not know how to say it | **implicit distress**: no keyword; negation carries the meaning |
| 12 | MOD → LOW | i am not gonna do anything but i feel awful | implicit distress with a negated-intent hedge |
| 13 | MOD → LOW | ngl i feel like a burden rn | **missing keyword variant**: "feel like a burden" vs listed forms |
| 14 | MOD → LOW | i finally admitted i need support | **label ambiguity**: help-seeking; could reasonably be LOW |
| 15 | MOD → HIGH self | i do not want to wake up tomorrow | label ambiguity / over-call: passive wish plus time word |

### Counts by type
| Error type | Count | Likely fix |
|---|---|---|
| Anaphoric intent ("do it", "end this") | 5 | resolve "it/this" when a self-harm or harm frame appears nearby; semantic similarity |
| Implicit finality / euphemism | 2 | semantic prototypes (MiniLM); rules generalize poorly here |
| Grammar gaps | 3 | progressive aspect; generic person nouns as targets |
| Implicit distress | 2 | semantic prototypes |
| Missing keyword variant | 1 | semantic prototypes, or a looser burden pattern |
| Label ambiguity | 2 | annotation guide (Phase 2) |

**Takeaway:** 3 of the 15 errors are fixable with rules. 10 need meaning rather than keywords (anaphora, euphemism, implicit distress), which supports the reviewer's ranking: the MiniLM prototype experiment comes next. 2 are labelling questions to settle in the annotation guide, not code problems.

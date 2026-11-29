# Research Insights for the Check-in

Knowledge base built 2026-11-29: 111 open-access full texts (Europe PMC, `research/papers/PMC*.txt`,
`research/index.json`), 49 landmark works with abstracts (OpenAlex, `research/openalex_index.json`),
and 38 registered trials (ClinicalTrials.gov, `research/trials.json`).
Every number below is quoted from those files. "Source" gives the ID to check it against.

## 1. The evidence, as numbers

### Screening instruments

| Instrument | Sensitivity | Specificity | Other | Source |
|---|---|---|---|---|
| **ASQ** (4 items + acuity question) | **0.969** | 0.876 | NPV 0.997 (medical patients); best of 17 candidate questions | Horowitz 2012 (W1979187768) |
| ASQ, emergency department youth, external | 0.951 | 0.588 | PPV 0.127; specificity lower in girls (0.57 vs 0.76) | PMC9932829 |
| ASQ positive, universal screening | | | HR 6.8 for later suicide-related outcomes | PMC6822088 |
| PHQ-9 at a cut-off of 10 or more (depression) | 0.85 to 0.88 | 0.85 | AUC 0.90 against a semi-structured interview | PMC6454318, PMC8491108 |
| PHQ-2 at 3 or more | 0.899 | 0.726 | Good first-stage gate | PMC4995584 |
| GAD-7 at 8 or more | 0.83 | 0.84 | AUC 0.91 | PMC6431620 |
| GAD-2 at 3 or more | 0.76 | 0.81 | | PMC6431620 |
| PHQ-9 item 9 | | | 1-year attempt risk 0.4% ("not at all") vs 4% ("nearly every day"): **10x**. Death 0.03% vs 0.3%. Holds after adjusting for depression severity | Simon 2013 (W2118343190) |
| C-SSRS screen, ideation 3 or more | 0.565 | 0.756 | AUC 0.72 for suicide within 7 days | PMC9811343 |
| CAT-SS (adaptive) | | | **About 10 adaptive items correlate 0.96 with the full 111-item bank**; 52-fold range in likelihood of ideation | Gibbons 2017 (W2612262780) |

### Prediction: the hard ceiling

| Finding | Number | Source |
|---|---|---|
| Single risk factors, after 50 years of research | "Only slightly better than chance"; no improvement over 50 years; factors rarely combined | Franklin 2017 (W2554980225) |
| Prior self-injurious thoughts or behaviour | OR about 2.1; sensitivity 10 to 26%; AUC 0.60 to 0.62 | Ribeiro 2016 (W1893670457) |
| Clinician judgement alone | AUC 0.67 (1 month) | PMC8796020 |
| **Patient self-report** | **AUC 0.76 to 0.77, the best single source** | PMC8796020 |
| Self-report + health record + clinician | AUC 0.77 | PMC8796020 |
| Machine learning on health records | AUC 0.84, precision 0.79 (but cases vs self-injury controls) | Walsh 2017 (W2605512411) |
| Machine-learning review | Median sensitivity 0.79, specificity 0.87 across 31 or more studies | PMC7460360 |
| Perceived burdensomeness (interpersonal theory) | OR 2.34; AUC 0.729 for future attempts | PMC7576651 |
| Sleep disturbance | RR 1.95 to 2.95 for ideation, attempts and death; independent of depression | Pigeon 2012 (W2057262930) |
| Sleep (daily tracking) | Poor sleep predicts **next-day** suicidal ideation | PMC6331731, PMC8793208 |
| Pain × hopelessness (three-step theory) | Interaction β = 0.65 on ideation | PMC10654840 |

### Safety of asking, and what helps

| Finding | Number | Source |
|---|---|---|
| Asking about suicide | No rise in distress or ideation (4.7% vs 3.9%, p = 0.49), including high-risk students | Gould 2005 RCT, n = 2,342 (W2057360643) |
| Safety Planning Intervention + follow-up | **45% fewer suicidal behaviours** (3.03% vs 5.29%), odds about halved over 6 months | Stanley 2018 (W2846110109) |
| ASSIP brief therapy | HR 0.17, 83% fewer attempts over 24 months | PMC5934886 |
| Brief contact interventions (caring contacts) | Effective in several trials; mechanism is connectedness | PMC4898450, PMC6224763 |
| Theory | Dangerous desire = thwarted belongingness + perceived burdensomeness + hopelessness; capability is separate from desire | Van Orden 2010; Klonsky 2015 (3ST) |

## 2. What this means for our system

1. **Self-report beats clinicians and records** (AUC 0.76 vs 0.67). A good questionnaire is the right core, which validates the check-in design.
2. **Add the ASQ.** It is the most sensitive brief screen (0.969) and it is public domain (NIMH). Its 5th question
   ("thoughts of killing yourself right now?") is a ready-made acuity gate. Today we rely on PHQ-9 item 9
   plus the C-SSRS. The ASQ should run alongside them, and any yes opens the full safety block.
3. **Item 9 is graded, not yes/no.** Risk rises about 10x from "not at all" to "nearly every day". Fusion should use
   its level ("nearly every day" → urgency "today" even without C-SSRS yes), not just "above 0".
4. **Add interpersonal-theory and three-step-theory constructs:** burdensomeness, belongingness, psychological pain,
   hopelessness and connectedness. They predict on top of depression, and today we ask none of them
   directly. (Belonging is only partly covered by "anyone you can talk to".)
5. **Sleep matters on its own** (RR about 2 to 3, and next-day prediction). Our sleep question is optional and gated
   by area choice. Make one sleep item universal.
6. **Single factors are weak** (Franklin). The gain comes from combining many weak signals. That calls for a
   Bayesian or likelihood-ratio combination, not a longer list of yes/no rules.
7. **Adaptive testing works** (CAT-SS: about 10 items ≈ 111). Choose each next question for the most information,
   not in a fixed order.
8. **Prevalence kills PPV.** Even with ASQ-level accuracy, PPV is 0.13 in emergency departments and lower on the open web.
   So the output must stay "needs a human conversation", never a verdict.
9. **Safety plan + follow-up has the strongest outcome evidence** (−45%). Add an optional check-in reminder
   (caring contact) that the person opts into and stores on their own device.
10. **Specificity differs by sex** (ASQ: 0.57 in girls vs 0.76 in boys). Report subgroup metrics, not one number.

## 3. Mathematical models to use

### 3a. Likelihood-ratio (Bayesian) evidence combination

For a binary screen with sensitivity *Se* and specificity *Sp*:

```
LR+ = Se / (1 − Sp)          LR− = (1 − Se) / Sp
posterior_odds = prior_odds × Π LR_i            (naive Bayes: assumes conditional independence)
P(risk | answers) = posterior_odds / (1 + posterior_odds)
```

| Evidence | LR+ | LR− | Derived from |
|---|---|---|---|
| ASQ positive | 7.8 | 0.035 | 0.969 / 0.876 |
| PHQ-9 at 10 or more | 5.7 | 0.18 | 0.85 / 0.85 |
| PHQ-2 at 3 or more | 3.3 | 0.14 | 0.899 / 0.726 |
| GAD-7 at 8 or more | 5.2 | 0.20 | 0.83 / 0.84 |
| C-SSRS ideation 3 or more | 2.3 | 0.58 | 0.565 / 0.756 |

Not likelihood ratios. These are kept as their original effect measures and **must not be multiplied in**:
item 9 "nearly every day" vs "not at all" is a risk ratio of about 10 (Simon 2013), sleep disturbance a relative risk of about 2 to 3
(Pigeon 2012), and high burdensomeness an odds ratio of 2.34 (PMC7576651).

**Superseded (2026-11-29, external biostatistics review in `answer_from_gpt.md`):** these LRs target different
outcomes (depression diagnosis, current ideation, future attempt), populations and reference standards, so
multiplying them is not a valid risk engine. Use them only to choose candidate predictors. The probability layer is
**penalised (ridge) logistic regression** fitted on our own outcome-defined data, with bootstrap shrinkage and calibration,
added only after Phase 1 to 3 of that review. It may only escalate the hard-rule tier: `T_final = max(T_hard, T_stat)`.
The hard safety rules (acuity yes → crisis; any ideation → safety block) stay above the probability model.

### 3b. PPV depends on prevalence (why "1000% correct" is impossible)

```
PPV = Se·p / (Se·p + (1 − Sp)(1 − p))
```

ASQ (Se 0.969, Sp 0.876) at p = 5% → PPV ≈ 0.29. At p = 1% → PPV ≈ 0.07. A screen that catches nearly
everyone must over-flag. That is a safe trade only when a flag means "talk to a person", not a label.

### 3c. Adaptive item selection (computerized adaptive testing)

Item response theory (2-parameter logistic): `P(endorse | θ) = 1 / (1 + e^(−a(θ − b)))`.
Item information: `I(θ) = a² · P(θ) · (1 − P(θ))`.
Next item = argmax of I(θ̂) among unasked items, **subject to safety constraints** (required safety items always asked,
no hard rule bypassed; information gain never decides whether a safety question is shown). Stop when SE(θ̂) = 1/√ΣI < threshold or the item budget is used.
Simpler version without fitted IRT parameters: choose the item that most reduces the entropy of P(risk).
Needs about 500 or more labelled responses per item to fit *a* and *b*. Until then, use the ordered rule-based gates we have.

### 3d. Evaluation metrics to report (every release)

Sensitivity at a fixed specificity, specificity, PPV and NPV at realistic prevalence, AUC-ROC **and** AUC-PR,
calibration (Brier score, reliability curve), subgroup metrics (sex, age band, language), and the confusion matrix
with **false negatives listed one by one**.

## 4. Limits of this evidence

- The populations are mostly clinical (emergency departments, outpatients), not anonymous web users. The numbers will shift.
- No study validates these instruments together as a web self-check. Our combination needs its own validation.
- Paywalled papers (Franklin, Ribeiro, Stanley, Posner) contributed abstracts only.
- Trials are listed in `trials.json`; results were not extracted.

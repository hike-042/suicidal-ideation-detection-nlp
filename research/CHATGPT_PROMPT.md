# Prompt for ChatGPT: analytics plan for a suicide-risk screening check-in

Copy everything below the line into ChatGPT.

---

You are a senior biostatistician and data analyst who specialises in diagnostic-accuracy studies and
clinical risk prediction. I need a rigorous analytics and validation plan. Be concrete: name the metrics,
the formulas, the graphs and the sample sizes. Push back where my plan is weak.

## The system

A web "check-in" for adults who may be struggling. It is an adaptive questionnaire, one question at a time,
that runs as a deterministic state machine, with no LLM and no data stored on the server. It combines:

- **Validated instruments:** PHQ-9 (depression), GAD-7 (anxiety), ASQ (4 items + an acuity item; suicide risk),
  and the C-SSRS screener (6 items, with Columbia skip logic).
- **New, not-yet-validated items:** perceived burdensomeness, belongingness, psychological pain (0-10),
  hopelessness (0-10), entrapment, connectedness, nights of bad sleep (0-7), access to means, and alcohol or drugs today.
  Each has 2 or 3 worded variants that we want to A/B test.
- **A rules-based text classifier** on the person's free-text story, with 4 labels: low, moderate,
  high self-harm, and high harm-to-others. On our held-out set it scores only 0.51 accuracy.
- **Gating:** PHQ-2 at 3 or more unlocks the full PHQ-9; GAD-2 at 3 or more unlocks the full GAD-7. Any ideation signal moves the
  safety questions forward. Acuity "yes", intent, a plan, an attempt in the past 3 months, or "not safe right now"
  ends the interview and shows crisis help.
- **Fusion:** the safety tier is the maximum over all sources. Hard safety rules can never be lowered by any score.
- **Proposed probability layer:** naive-Bayes likelihood ratios from the literature, used as priors and then
  calibrated by logistic regression:
  ASQ LR+ 7.8 / LR− 0.035; PHQ-9 at 10 or more LR+ 5.7; PHQ-2 at 3 or more LR+ 3.3; GAD-7 at 8 or more LR+ 5.2; C-SSRS ideation at 3 or more LR+ 2.3;
  PHQ-9 item 9 "nearly every day" ≈ 10x one-year attempt risk; sleep disturbance RR about 2 to 3; burdensomeness OR 2.34.
  Next question = maximum expected entropy reduction (later: IRT Fisher information).

## Published benchmarks we're anchoring to

- ASQ: sensitivity 0.969, specificity 0.876 (development); 0.951 / 0.588, PPV 0.127 (external emergency-department cohort).
  Specificity is lower in girls (0.57) than in boys (0.76).
- PHQ-9 at 10 or more for major depression: sensitivity 0.85, specificity 0.85, AUC 0.90 (individual-participant meta-analysis).
- Patient self-report predicts attempts better than clinicians (AUC 0.76 vs 0.67).
- Franklin 2017: single risk factors predict only slightly better than chance; combining factors is the open problem.
- Safety planning with follow-up: 45% fewer suicidal behaviours over 6 months.

## Our honest constraint

No screening system is 100% accurate. Suicidal behaviour is rare, so PPV is low even for excellent screens
(for example, ASQ at 1% prevalence gives PPV ≈ 0.07). Our design goal is **near-zero false negatives at an acceptable
false-positive rate**, where a positive result means "talk to a human soon", never a diagnosis.

## What I need from you

1. **Primary and secondary metrics.** Which to optimise, and why. For example: sensitivity at a fixed specificity,
   NPV, AUC-ROC vs AUC-PR, calibration (Brier score, calibration slope and intercept), net benefit.
2. **Graphs.** The exact set of plots for a validation report and what each one reveals: ROC, precision-recall,
   calibration curve, decision curve, threshold sweep, subgroup forest plot, Sankey of question paths,
   item information curves, confusion matrices. Note any that would mislead at low prevalence.
3. **Reference standard and study design.** What "ground truth" should be (a clinician-administered C-SSRS? a
   semi-structured interview?), how to avoid incorporation and verification bias, and prospective vs cross-sectional designs.
4. **Sample size.** How many participants and how many positive cases are needed to estimate sensitivity of about 0.95 with a
   95% CI half-width of 0.03 or less, at prevalence 5% and 10%. Include the formula.
5. **Validating the new items.** Cognitive interviewing, factor analysis, IRT (2PL/GRM) parameter fitting,
   measurement invariance across sex, age and language (English vs romanised Hindi/Hinglish), test-retest.
6. **The A/B test of item wording.** How to compare variants without hurting safety, and which metric decides the winner.
7. **The probability layer.** Is naive Bayes with literature likelihood ratios defensible as a prior? How to calibrate it, how
   to handle correlated items, and when to switch to penalised logistic regression or gradient boosting. How
   to guarantee that the model never overrides a hard safety rule downward.
8. **Adaptive testing evaluation.** How to show that adaptive stopping loses no sensitivity compared with asking every item.
9. **Fairness and drift.** Subgroup metrics to monitor, the alert thresholds, and how often to monitor after launch.
10. **Failure analysis.** A protocol to review every false negative.
11. **What would make you distrust this system.** Red flags in the design.

Return a structured plan with headings, formulas in plain text, and a prioritised checklist.
Don't give clinical advice about individual people.

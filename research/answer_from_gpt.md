# **Clinical Analytics & Validation Plan**

## **Adaptive Mental Health and Suicide-Safety Check-in System**

Statistical validation framework

High-risk clinical application

Prospective validation required

**My overall assessment:** The architecture has several good foundations: validated screening instruments, deterministic question routing, explicit safety overrides, and an intention to prioritise sensitivity over diagnostic classification.

However, I would not approve the proposed probability layer or adaptive stopping strategy for clinical deployment in their current forms.

There are five particularly important problems:

1. You are combining instruments designed to measure different constructs and, potentially, different outcomes.
2. Literature likelihood ratios are being treated as if they were interchangeable predictors of one common outcome.
3. A 0.51-accuracy text classifier is not sufficiently validated for a safety-critical decision.
4. Entropy reduction is not an appropriate standalone objective for selecting the next safety question.
5. You have not yet defined a sufficiently precise clinical reference standard or prediction horizon.

I would organise the work into three distinct validation programmes:

**Programme A — Clinical safety validation**

Does the system correctly identify people requiring human assessment, without missing clinically important cases?

Highest priority

**Programme B — Measurement validation**

Do the new questions measure what they claim to measure, consistently across populations?

**Programme C — Algorithm and adaptive validation**

Does the routing, probability estimation, and question selection improve efficiency without compromising safety?

These programmes should be evaluated separately before their results are combined into an overall deployment decision.

# **1. Primary and secondary performance metrics**

## **1.1 Define the target before selecting metrics**

This is the first methodological decision I would require.

Your system currently appears to mix three different prediction problems:

| Prediction problem        | Target                                                               |
| ------------------------- | -------------------------------------------------------------------- |
| Current safety screening  | Current suicidal ideation, intent, plan or acute safety concern      |
| Near-term risk prediction | Suicide attempt or suicidal behaviour within a defined future period |
| Mental health screening   | Possible depression or anxiety requiring further assessment          |

These are not interchangeable outcomes.

For example, PHQ-9 sensitivity for major depression cannot be used as evidence that the overall system detects suicide attempts with equivalent sensitivity.

I recommend defining separate endpoints:

- **Endpoint A:** Clinically significant current suicide-safety concern at check-in.
- **Endpoint B:** Suicide attempt or suicidal behaviour within 30 days.
- **Endpoint C:** Suicide attempt or suicidal behaviour within 90 days.
- **Endpoint D:** Major depressive disorder established through an appropriate diagnostic interview.
- **Endpoint E:** Clinically significant anxiety established through an appropriate diagnostic assessment.

Report performance separately for each endpoint.

## **1.2 Primary metric hierarchy**

I would not optimise AUC first.

For this application, the most important objective is identifying as many clinically important cases as possible while keeping the referral burden manageable.

**Primary endpoint: sensitivity at a prespecified minimum specificity**

\\[ Sensitivity=\frac{TP}{TP+FN} \\]

\\[ Specificity=\frac{TN}{TN+FP} \\]

Suggested research targets, not established clinical safety standards:

- Sensitivity: target at least 0.95.
- Specificity: report at 0.70, 0.80 and 0.90 operating points.
- Report the 95% confidence interval for every estimate.
- Require an adequately high lower confidence bound before considering deployment.

A sensitivity estimate of 95% with a very wide confidence interval is not convincing evidence of safety.

### **Recommended metrics**

| Priority | Metric                      | Formula / interpretation                      |
| -------- | --------------------------- | --------------------------------------------- |
| 1        | Sensitivity                 | TP / (TP + FN)                                |
| 2        | NPV                         | TN / (TN + FN)                                |
| 3        | Specificity                 | TN / (TN + FP)                                |
| 4        | False-negative rate         | FN / (TP + FN)                                |
| 5        | Referral rate               | (TP + FP) / N                                 |
| 6        | PPV                         | TP / (TP + FP)                                |
| 7        | AUC-ROC                     | Overall discrimination                        |
| 8        | AUC-PR                      | Precision-recall performance                  |
| 9        | Brier score                 | Mean squared probability error                |
| 10       | Calibration slope/intercept | Agreement between predicted and observed risk |

### **Why NPV matters**

\\[ NPV=\frac{TN}{TN+FN} \\]

NPV is important because your objective is to minimise missed cases.

However, NPV is prevalence-dependent.

A system can achieve an excellent NPV simply because the outcome is uncommon. Therefore, never report NPV without reporting prevalence, sensitivity and the underlying confusion matrix.

### **Why AUC-PR matters**

AUC-ROC can appear impressive in imbalanced datasets.

Precision-recall analysis is especially useful when the positive outcome is rare.

\\[ Precision=\frac{TP}{TP+FP} \\]

\\[ Recall=\frac{TP}{TP+FN} \\]

At low prevalence, the baseline precision of a non-informative classifier is approximately the prevalence itself.

I would report both ROC-AUC and PR-AUC, but neither should replace operating-point sensitivity.

## **1.3 Probability calibration**

If your system produces a probability, that probability must mean something.

For example, among 100 people receiving an estimated risk of 10%, approximately 10 should experience the specified outcome within the specified prediction horizon, subject to sampling uncertainty.

Use:

**Brier score**

\\[ BS=\frac{1}{N}\sum\_{i=1}^{N}(p_i-y_i)^2 \\]

Where:

- \\(p_i\\) = predicted probability.
- \\(y_i\\) = observed binary outcome.

Lower is better.

**Calibration intercept and slope**

Fit:

\\[ logit(Y)=\alpha+\beta logit(\hat p) \\]

Ideal values:

- Intercept: 0.
- Slope: 1.

Interpretation:

| Result            | Interpretation                         |
| ----------------- | -------------------------------------- |
| Intercept above 0 | Overall underprediction                |
| Intercept below 0 | Overall overprediction                 |
| Slope below 1     | Predictions are generally too extreme  |
| Slope above 1     | Predictions are insufficiently extreme |

Also report:

- Calibration-in-the-large.
- Observed-to-expected ratio.
- Flexible calibration curves.
- Confidence intervals using bootstrap resampling.

## **1.4 Decision-curve analysis**

This is particularly useful because a positive result means human assessment, not diagnosis.

Calculate net benefit:

\\[ NB=\frac{TP}{N}-\frac{FP}{N} \left(\frac{p_t}{1-p_t}\right) \\]

Where \\(p_t\\) is the decision threshold representing the relative cost of false positives and false negatives.

Compare:

1. Your complete system.
2. Existing validated screening instruments.
3. Refer everyone.
4. Refer nobody.
5. A simple rule-based baseline.

Do not select a threshold purely because it maximises net benefit mathematically. It must reflect actual referral capacity, the consequences of missed cases, and clinical governance.

# **2. Graphs required in the validation report**

I recommend a minimum of 12 analytical visualisations.

## **2.1 Discrimination and classification**

[Biostatistics & Epidemiology Flashcards | Quizlet](https://images.openai.com/static-rsc-4/Fklx2EIgHNMGDu1pp06mRFcrjCVL0LMrjs_v6JKDFeqdEsxMzX8yYzUtkKaTeRyC-ZpeB4k3IcYvjMylVa8v7Gi6Qdl-I9yM4sAXxSuLjVWe0eV3JuGxYcgaXs909gkm6vHk-dSoDmjI-Q491FS0Kw-DcV_t1AAD3_yJSmL4_hg?purpose=inline)

**1. ROC curve**

- X-axis: 1 − specificity.
- Y-axis: sensitivity.
- Show AUC and 95% CI.
- Include validated instrument comparators.

Reveals the sensitivity-specificity trade-off across thresholds.

[Common Mistakes in ROC Curve Analysis | MetricGate](https://images.openai.com/static-rsc-4/RmycJZU8qjcv1JD7qzui0FXRpIJVgU3_CdrsEx5GRl9AbNCaTeYHIyfqwuhuYBpANjmxGzT2KR9czNGirqu0jEYnLbSMim_pzAaxaqTGh8VFaK3dUE3hsDSUW-MdNc7k7MUfo5vFixIYPUXeDl4hUm2vUAG2YYx7iA2VeFBDuCU?purpose=inline)

**2. Precision-recall curve**

- X-axis: recall.
- Y-axis: precision.
- Include prevalence as the baseline.

Reveals whether the system generates too many false alarms relative to true detections.

[6.2: Classification Using Machine Learning - Engineering LibreTexts](https://images.openai.com/static-rsc-4/9dAmN-qrQcSuHjO9eSCz9SXXrfYnDFoOM21cHh0NR5jzOZetFPJgMHBbihAz5QZu-fmM9Ca0QxIKJSRRVL_XU7choH8vxPiyfqNCO1IQr5BNgbe9hJD-AyCNt8BIxRtuiCidn51CCXPPjlrW7GIYtT8BxpEIGPRW7dtP7lftzSs?purpose=inline)

**3. Confusion matrices**

Show TP, FP, TN and FN.

Produce separate matrices for:

- Current safety endpoint.
- 30-day outcome.
- 90-day outcome.
- Individual validated instruments.
- Final fused system.

Never hide the absolute false-negative count.

[Molecular barcoding of native RNAs using nanopore sequencing and deep learning - PMC](https://images.openai.com/static-rsc-4/MSlM5i9_EvS5a4vIY31cyeoYxOK_4xYmP-WmsVJpD4Dm9BCeAhSSEeUvS8Sqo95i7Gy6xmiBP1a0oaSSSfcDz12hqS47oEV3ZN8-J3JpuMEX55Nx0uMXLX75U-XCkHojqQe-UgdSwPlPpiEitVeJFRY-LqCYPT1v9a1pDHVqeIA?purpose=inline)

**4. Threshold-sweep plot**

Plot sensitivity, specificity, PPV, NPV and referral rate against the decision threshold.

Reveals how changing the threshold affects workload and safety.

## **2.2 Calibration and clinical utility**

[BNP-Informed Prediction of In-Hospital Mortality in Acute Decompensated Heart Failure: An Admission-Based Model in a Cardiorenal Syndrome-Enriched Cohort\[v1\] | Preprints.org](https://images.openai.com/static-rsc-4/B9IIYtcKNoAWUY40Mgvn6hZQtNrgUMynUoTGN8c5QB1lr9QwxNd0LQMg8zb98znEs6BThsgh9lzCeNTMxVYYfh1Vsd56Rqndi8jPat_MFr4VG85QcKj-139qvypf0wxLU3Udtp-aXg7x5YBHbQSL2tnsZp8YLo-VRD75imRS_RI?purpose=inline)

**5. Calibration plot**

- X-axis: predicted probability.
- Y-axis: observed outcome frequency.
- Add a 45-degree ideal line.
- Add confidence intervals.

This is mandatory if probabilities are displayed.

[A simple, step-by-step guide to interpreting decision curve analysis | Diagnostic and Prognostic Research | Springer Nature Link](https://images.openai.com/static-rsc-4/VRtMjRj1etCGBazr5dvOAPhQX928XIJd10kfauw8hhm1RoOqmTbziwKsygQpR9wB9vKq8mfLDxNXmvBc9TFZQnZbahp0sjQCAhF6nOtjgKc4pdcoyEhE3e-Nq4dhdYEmThulgExvC-axlMiQl-g_RCWqcel1bwZbbrUBiorlcRg?purpose=inline)

**6. Decision curve**

Plot net benefit against decision threshold.

Reveals whether the system improves decisions over refer-all and refer-none strategies.

[Influence of renal function on blood pressure control and outcome in thrombolyzed patients after acute ischemic stroke: post-hoc analysis of the ENCHANTED trial - PubMed](https://images.openai.com/static-rsc-4/USbn_ScpbQJwJWDSVBbOuE-8igZ3oWt8f8WriX2HXyTV71Yxo-2cHEqU-1hstSwHXhwmDEbYbUWn5B_vCVj7MefxvWRm4nLOeYdM1HuvHIOt9apQNUGGtJ5aAEEId3lotCInBnM1oFc8guiKFa_swVrci_AIC_voCeApGQqTIUg?purpose=inline)

**7. Subgroup forest plot**

Show sensitivity, specificity and confidence intervals for each subgroup.

Reveals potential disparities that an overall AUC conceals.

## **2.3 Adaptive questionnaire analysis**

[How Do Symptom Navigators Affect Patient Actions?](https://images.openai.com/static-rsc-4/kBDtPtEu_EKCqRjx-GPWiWDz-bFr-J-bAx8bY2_qe7GVkYVrPhxRDktv_B5i0wk44EbOgOCY0l0HHJtesMaHwQE5gjywYx0djCUaWcdBHXybUbIphcmn7Haek7v85bzLRwL_BRhgPrOpclxt1YuJPEz9C4lz7kvRI2orWJlFQ10?purpose=inline)

**8. Sankey diagram of question paths**

Show the number of participants moving through each gate, branch and stopping point.

Include the percentage of users receiving each safety question.

[Bayesian Design Optimization: An Application to Item Reduction in Scale Development Research | Computational Psychology](https://images.openai.com/static-rsc-4/qPWRUGKADeHJdCluTjpaeDniMxbmMjaFmBQpdWuBfD990ckdhcxjLZYqWuz8gkB09_ZLiLFUiLVRkCS4lBYLAZBX43aPd6rX7LbNqZW5P1wRDYDBrY9dLpS4JN6jnr2IUuaxVFxgozjbQU5g9BSOWqU3j5h8SgDn9a_EJ6bo2JY?purpose=inline)

**9. Item information curves**

Plot information against latent trait level.

Only use for coherent psychometric constructs where an appropriate IRT model fits.

[Frontiers | Resilience measurement scale in family caregivers of children with cancer: Multidimensional item response theory modeling](https://images.openai.com/static-rsc-4/5IaNptLPxMev3fH4_OVSszjEmGsPkjYkxzZ0PPUaOCEzHxeclorGBN4sN1dutOPwhJJOQhU66Pj53JB1eiYBEFe8ovU2XPOazNfib-kMnhXIXtMXQP6owJFGKilX2nYH_UVn9oXH5klP35Ej43MjbNPMLZ-ch7F-rRqISKhHhJA?purpose=inline)

**10. Item characteristic curves**

Show how response probability changes across latent trait levels.

Useful for evaluating discrimination and category thresholds.

[Checking your browser - reCAPTCHA](https://images.openai.com/static-rsc-4/R_boV6mxMPSxwyACvN3UbEbxgnaMUiKM8vnIPLaZ5vDaIBnnxdbGY1Avg70mHBP7t5Xg9LiLhT_FKjKoZ5cW6RAJM4DtmqD8zzIyRdvxcj-efFBhwYwLX5Z7iSV6QzVjzDZ-rFliUzvNTVXgY6KPAzYNHFeuHxNKhhjwLwMKl78?purpose=inline)

**11. Time-to-event curves**

Show cumulative incidence of attempts over follow-up.

Useful for 30-day and 90-day predictive studies, with appropriate handling of censoring and competing risks.

[Data Drift tab: DataRobot docs](https://images.openai.com/static-rsc-4/4Hihke29pH5rJkpcR5sxoi8EM0TOO7EN-UgfP5c_GXIO_67lxWj4dSwP1LO1Fcbrt6CyEq0EeqV9eqnyo92q7Gy-YaGR2gexS0EuVd1rwfrey7vrrVB6Vj6eyRIPenj7Zx-90RgdzK1XDz2qlWoYw0NtWbNGj4jkEjPG2CrmbTM?purpose=inline)

**12. Drift monitoring charts**

Show changes in predictor distributions, missingness, referral rates and outcome prevalence over time.

**Important:** A Sankey diagram can show how the questionnaire behaves, but it cannot demonstrate that the routing is clinically safe.

Similarly, an item information curve is not evidence that an item predicts future suicidal behaviour.

At low prevalence, always display raw counts alongside percentages. A confusion matrix with 2,000 true negatives and 5 false negatives can visually conceal a clinically important problem if the chart is normalised.

# **3. Reference standard and study design**

This is arguably the most important part of the entire research programme.

## **3.1 What constitutes ground truth?**

I would reject the idea of using a single C-SSRS administration as the universal gold standard.

There is a specific problem: your index system already includes the C-SSRS.

If the reference standard uses the same questions and scoring, you introduce incorporation bias.

The index test is partly being evaluated against itself.

Instead, use different reference standards for different outcomes.

| Outcome                              | Recommended reference                                            |
| ------------------------------------ | ---------------------------------------------------------------- |
| Current suicidal ideation and acuity | Independent clinician-administered structured assessment         |
| Suicidal intent and planning         | Independent semi-structured clinical interview                   |
| Major depressive disorder            | SCID-5 or another appropriately validated diagnostic interview   |
| Anxiety disorder                     | Appropriate structured diagnostic interview                      |
| Subsequent suicide attempt           | Prospectively ascertained event with independent adjudication    |
| Self-harm without suicidal intent    | Explicitly defined clinical outcome and independent adjudication |

The C-SSRS can remain a comparator instrument, but should not be the sole reference standard for evaluating an algorithm that already contains it.

## **3.2 Recommended clinical assessment process**

1. **Index assessment**

   Participant completes the adaptive questionnaire.
2. **Independent clinical assessment**

   A trained assessor conducts a standardised interview without seeing the system's classification or probability.
3. **Independent outcome adjudication**

   Two qualified clinicians independently assess predefined outcome criteria, with a third reviewer resolving disagreements.
4. **Outcome follow-up**

   For prospective prediction, assess outcomes at 30 and 90 days, with a defined longer-term follow-up where justified.
5. **Blinded statistical evaluation**

   Lock the algorithm before examining the validation outcomes.

## **3.3 Avoiding the major biases**

| Bias                      | Prevention                                                                                                      |
| ------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Incorporation bias        | Reference assessment independent of index questions                                                             |
| Verification bias         | Assess all participants, not only those flagged positive                                                        |
| Partial verification bias | Randomly sample screen-negative participants only if full verification is impossible; use appropriate weighting |
| Review bias               | Clinicians blinded to algorithm outputs                                                                         |
| Spectrum bias             | Recruit a representative intended-use population                                                                |
| Timing bias               | Keep index and reference assessments close together                                                             |
| Attrition bias            | Document and analyse loss to follow-up                                                                          |
| Missing-data bias         | Prespecify missingness analysis and sensitivity analyses                                                        |

STARD 2015 specifically emphasises transparent participant flow and the problems created when only some participants receive reference-standard verification.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pmc.ncbi.nlm.nih.gov\&sz=32)

PubMed Central (PMC)+1



## **3.4 Cross-sectional versus prospective study**

You need both, but they answer different questions.

**Study A — Cross-sectional diagnostic accuracy**

First study

Purpose:

- Assess current-state screening.
- Compare the system against independent clinical assessment.
- Measure sensitivity, specificity, PPV and NPV.
- Evaluate the safety-rule implementation.

Limitation: It cannot establish the ability to predict future attempts.

**Study B — Prospective cohort**

Second study

Purpose:

- Assess 30-day and 90-day outcomes.
- Evaluate prospective calibration.
- Measure time-dependent discrimination.
- Determine whether the probability model predicts future events.

Limitation: Rare outcomes require substantially larger cohorts and careful follow-up.

I would not combine these studies into one headline accuracy result.

# **4. Sample-size calculation**

You requested a concrete calculation for sensitivity of approximately 0.95, with a 95% confidence interval half-width no greater than 0.03.

We can calculate this using the normal-approximation precision formula.

## **4.1 Formula**

\\[ n\_+=\frac{Z\_{1-\alpha/2}^{2}\times Se(1-Se)}{d^2} \\]

Where:

- \\(n\_+\\) = required number of reference-positive participants.
- \\(Z=1.96\\) for 95% confidence.
- \\(Se=0.95\\).
- \\(d=0.03\\) = desired half-width.

Substitution:

\\[ n\_+=\frac{1.96^2\times0.95\times0.05}{0.03^2} \\]

\\[ n\_+=202.74 \\]

Round upward:

# **203**

Required reference-positive participants

## **4.2 Total recruitment by prevalence**

\\[ N=\frac{n\_+}{Prevalence} \\]

**Scenario A — 5% prevalence**

# **4,060**

Total participants required

\\[ 203/0.05=4,060 \\]

**Scenario B — 10% prevalence**

# **2,030**

Total participants required

\\[ 203/0.10=2,030 \\]

These are approximate planning estimates under the assumed sensitivity and prevalence, not guaranteed exact-binomial confidence-interval guarantees.

## **4.3 Recruitment allowance**

Allow for 10% unusable or incomplete reference assessments.

| Prevalence | Minimum evaluable N | Recruitment target |
| ---------- | ------------------- | ------------------ |
| 5%         | 4,060               | 4,512              |
| 10%        | 2,030               | 2,256              |

I would round these recruitment targets upward in the protocol.

## **4.4 Important limitation**

The 203 positive cases only address sensitivity precision.

They do not establish adequate precision for:

- Specificity.
- PPV.
- NPV.
- Calibration.
- Subgroup sensitivity.
- 30-day or 90-day event prediction.
- Performance of the text classifier's four individual classes.

For example, if you need 203 positive cases in each of four separately evaluated language/sex subgroups, you are looking at a much larger recruitment programme.

Use exact binomial confidence intervals, such as Clopper–Pearson, or Wilson intervals in the final report. Also conduct a separate sample-size calculation for specificity and for prospective event prediction.

The Buderer approach is a useful starting point for diagnostic-accuracy study planning.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pmc.ncbi.nlm.nih.gov\&sz=32)

PubMed Central (PMC)+1



# **5. Validation of the new, unvalidated questions**

This requires a psychometric research programme, not simply comparing which wording receives more positive responses.

Your proposed items cover several distinct psychological constructs:

| Construct                | Example item domain               | Suggested measurement approach            |
| ------------------------ | --------------------------------- | ----------------------------------------- |
| Perceived burdensomeness | Feeling like a burden             | Multi-item psychometric validation        |
| Belongingness            | Feeling disconnected              | Multi-item psychometric validation        |
| Psychological pain       | Pain or distress, 0–10            | Ordinal/continuous measurement evaluation |
| Hopelessness             | Hopelessness, 0–10                | Ordinal measurement evaluation            |
| Entrapment               | Feeling trapped                   | Multi-item psychometric validation        |
| Connectedness            | Social connection                 | Multi-item psychometric validation        |
| Sleep disturbance        | Nights of bad sleep               | Count/frequency measure                   |
| Access to means          | Access-related safety information | Safety indicator                          |
| Alcohol or drugs today   | Recent substance use              | Categorical safety indicator              |

**Important statistical distinction:** These nine domains should not automatically be combined into one latent psychological scale.

Some are reflective constructs, while others are individual risk or contextual indicators.

For example, access to means is not necessarily a manifestation of a single underlying psychological trait. It is a separate safety-relevant variable. Applying factor analysis to all nine items together would be methodologically questionable.

## **5.1 Stage 1 — Cognitive interviewing**

Start here

Before collecting thousands of observations, determine whether participants understand the questions as intended.

Recruit approximately:

- 20–30 participants for initial cognitive interviews.
- 10–15 additional participants in subsequent rounds if substantial wording changes occur.
- Include variation in age, education, language proficiency and cultural background.

Use think-aloud interviews and targeted probing.

For every item, examine:

1. Comprehension: What does the participant think the question means?
2. Retrieval: What experience or period are they recalling?
3. Judgement: How do they decide their answer?
4. Response mapping: Does the response option represent their experience?
5. Emotional interpretation: Does the wording cause confusion, shame or unintended interpretation?

Example:

Instead of assuming that everyone understands perceived burdensomeness identically, ask participants to explain what they believe the phrase means.

Record misunderstandings and revise the item before quantitative testing.

COSMIN places content validity, including relevance, comprehensibility and comprehensiveness, ahead of more advanced psychometric analyses.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pubmed.ncbi.nlm.nih.gov\&sz=32)

PubMed+2



## **5.2 Stage 2 — Exploratory and confirmatory factor analysis**

Use EFA to investigate the latent structure of the genuinely psychometric constructs.

For ordinal responses, prefer:

- Polychoric correlation matrices.
- Robust weighted least squares estimation, such as WLSMV.
- Parallel analysis to determine the number of factors.
- Oblique rotation where constructs may correlate.

Recommended reporting:

| Statistic      | Working criterion                     |
| -------------- | ------------------------------------- |
| CFI            | ≥0.95 preferred                       |
| TLI            | ≥0.95 preferred                       |
| RMSEA          | ≤0.06 preferred                       |
| SRMR           | ≤0.08 preferred                       |
| Factor loading | ≥0.40 as a useful screening criterion |

These are indicative psychometric benchmarks, not universal pass/fail rules.

Do not use Cronbach's alpha as proof of validity.

An alpha of 0.90 does not establish that a scale measures the intended construct.

## **5.3 Stage 3 — Item Response Theory**

IRT is a reasonable next step once you have established that an item set measures a sufficiently coherent latent construct.

Use two models:

**2PL model for binary responses**

\\[ P(X_i=1|\theta)= \frac{1}{1+e^{-a_i(\theta-b_i)}} \\]

Where:

- \\(a_i\\) = discrimination parameter.
- \\(b_i\\) = difficulty/location parameter.
- \\(\theta\\) = latent trait.

**Graded Response Model for ordinal responses**

For ordered responses, such as 0–10 psychological pain scores:

\\[ P(X_i\geq k|\theta)= \frac{1}{1+e^{-a_i(\theta-b\_{ik})}} \\]

This estimates how well the question differentiates participants across levels of the underlying construct.

Evaluate:

- Item discrimination.
- Category thresholds.
- Item fit.
- Local dependence.
- Unidimensionality.
- Test information.
- Differential item functioning.

I would target approximately 500–1,000 observations for an initial IRT development study per coherent item bank, with simulation-based sample-size justification. This is a planning range, not a universal requirement.

## **5.4 Stage 4 — Measurement invariance**

You specifically need to test:

- Sex and gender groups, with clearly defined categories.
- Age groups.
- English versus romanised Hindi/Hinglish.
- Relevant educational and cultural groups.

Use multi-group confirmatory factor analysis and/or IRT differential item functioning analysis.

For a basic invariance sequence:

1. Configural invariance.
2. Metric invariance.
3. Scalar/threshold invariance.
4. Residual invariance where appropriate.

Investigate:

- Changes in CFI.
- Changes in RMSEA.
- Item-level DIF.
- Group-specific threshold differences.

COSMIN's methodological guidance uses approximately 200 participants per group as a benchmark for IRT or regression-based measurement-invariance analyses.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://cosmin.nl\&sz=32)

COSMIN+1



For your English versus Hinglish comparison, do not merely translate the English question into Hindi words written in Roman script.

Romanised Hinglish is a distinct communication context. Participants may interpret English psychological terminology differently from conversational expressions.

Conduct cognitive interviews in both languages.

## **5.5 Stage 5 — Test-retest reliability**

Repeat appropriate items after approximately 7–14 days, provided the construct is expected to remain sufficiently stable and no intervening clinical event makes comparison inappropriate.

Use:

| Item type         | Metric                                       |
| ----------------- | -------------------------------------------- |
| Continuous scores | ICC                                          |
| Ordinal responses | Weighted Cohen's kappa                       |
| Binary responses  | Cohen's kappa                                |
| Frequency counts  | ICC or an appropriate count-agreement method |

Report 95% confidence intervals.

A useful initial target is ICC ≥0.75 for measures intended to have good reliability.

However, psychological states can genuinely change. A low test-retest coefficient does not automatically mean that an item is defective.

Also report the standard error of measurement and limits of agreement where appropriate.

# **6. A/B testing the item wording**

Your proposal to test two or three variants is reasonable, but the testing protocol needs safeguards.

The first rule:

**Never A/B test the wording of established validated instruments as though the alternatives are equivalent versions of the original instrument.**

Do not modify PHQ-9, GAD-7, ASQ or C-SSRS wording and continue claiming the original validation evidence applies.

A/B testing should initially be restricted to your new, unvalidated questions.

## **6.1 Experimental design**

For each new item:

- Variant A: Original wording.
- Variant B: Alternative wording.
- Variant C: Another alternative wording.

Randomise participants to one variant per item.

Use a between-subject design for the primary comparison. Avoid presenting every wording to the same participant as this creates recall and order effects.

Stratify randomisation where useful by:

- Language.
- Age group.
- Sex/gender.
- Recruitment site.

Maintain the same underlying construct, recall period and response options wherever possible.

## **6.2 Which metrics decide the winner?**

I would use a hierarchical decision process.

| Metric                         | Purpose                                                        |
| ------------------------------ | -------------------------------------------------------------- |
| Comprehension rate             | Is the question understood?                                    |
| Missing-response rate          | Is the question difficult or uncomfortable to answer?          |
| Response distribution          | Does it produce useful variation?                              |
| Construct validity             | Does it relate to the intended construct?                      |
| Test-retest reliability        | Is it sufficiently stable when expected?                       |
| DIF                            | Does it behave differently across groups?                      |
| Completion time                | Does it create unnecessary burden?                             |
| Clinical criterion association | Does it add information about the predefined clinical outcome? |

Do not choose the wording that simply produces the highest rate of positive answers.

That could indicate leading or ambiguous wording rather than better measurement.

## **6.3 Statistical analysis**

For binary response outcomes:

\\[ p_A=\frac{x_A}{n_A} \\]

\\[ p_B=\frac{x_B}{n_B} \\]

Compare differences in proportions using an appropriate two-proportion test or logistic regression.

For ordinal responses, use ordinal logistic regression where its assumptions are reasonable.

For multiple variants:

- Prespecify the primary comparison.
- Apply Holm correction for multiple comparisons.
- Report effect sizes and confidence intervals.
- Report subgroup interactions as exploratory unless adequately powered.

## **6.4 Safety constraints**

**Non-negotiable A/B safety rules**

1. All wording variants must preserve the ability to identify safety-critical disclosures.
2. No variant can remove or weaken an existing hard safety trigger.
3. Established instrument wording remains unchanged.
4. A concerning answer must activate the same safety pathway regardless of experimental group.
5. An independent safety reviewer must be able to pause an experiment.
6. An experimental variant must never determine whether a participant receives access to safety support.

**Which metric decides the winner?**

For initial wording selection, I would prioritise content validity and comprehension.

For subsequent clinical selection, I would require evidence of comparable safety performance and better measurement properties.

There is no scientifically defensible way to declare a wording clinically safer from a small A/B experiment that has insufficient numbers of clinical outcome events.

A/B testing should optimise measurement quality, not experiment with the delivery of safety protection.

# **7. The probability layer: naive Bayes, likelihood ratios and calibration**

This is the area where I would make the strongest changes.

## **7.1 Why the current approach is weak**

Your proposed inputs include:

- ASQ LR+ = 7.8.
- ASQ LR− = 0.035.
- PHQ-9 ≥10 LR+ = 5.7.
- PHQ-2 ≥3 LR+ = 3.3.
- GAD-7 ≥8 LR+ = 5.2.
- C-SSRS ideation ≥3 LR+ = 2.3.
- PHQ-9 item 9 relative risk.
- Sleep disturbance relative risk.
- Burdensomeness odds ratio.

These statistics do not necessarily refer to:

- The same target outcome.
- The same prediction horizon.
- The same population.
- The same clinical setting.
- The same reference standard.

You cannot simply multiply them together.

### **The central problem**

A diagnostic likelihood ratio is not a prior probability.

Bayesian updating is:

\\[ Posterior\ Odds=Prior\ Odds\times LR \\]

And:

\\[ Posterior\ Probability= \frac{Posterior\ Odds}{1+Posterior\ Odds} \\]

But this is valid only when the likelihood ratio applies to the specific target outcome and relevant population.

For example, the likelihood ratio for detecting major depression cannot be directly used as a likelihood ratio for predicting a suicide attempt.

Likewise, an odds ratio of 2.34 is not equivalent to a diagnostic LR of 2.34.

A relative risk of 2–3 is also not a likelihood ratio.

**My recommendation: do not use the current collection of literature estimates as a combined numerical suicide-risk engine.**

Use the literature to inform hypotheses and candidate predictors. Estimate their actual predictive contributions from your own representative development dataset.

## **7.2 How to build the probability model properly**

I would use the following sequence.

1. **Define the outcome**

   For example, independently adjudicated suicide attempt within 90 days.
2. **Define predictors**

   Use clinically justified variables with clearly defined measurement times.
3. **Develop a baseline model**

   Start with penalised logistic regression.
4. **Correct overfitting**

   Use bootstrap internal validation and shrinkage.
5. **Calibrate**

   Evaluate calibration intercept, slope, Brier score and calibration plots.
6. **Externally validate**

   Test the locked model on data from a separate time period or setting.

## **7.3 Correlated predictors**

Your proposed system has considerable predictor overlap.

Examples:

- PHQ-2 is contained within PHQ-9.
- PHQ-9 item 9 is part of PHQ-9.
- ASQ and C-SSRS may measure overlapping ideation-related constructs.
- Hopelessness and burdensomeness may correlate.
- Sleep disturbance may correlate with depression severity.

Naive Bayes assumes conditional independence of predictors given the outcome.

That assumption is unlikely to hold here.

If you multiply several correlated likelihood ratios, you can substantially exaggerate the evidence.

I recommend:

1. Preserve individual item-level data.
2. Examine predictor correlations.
3. Examine variance inflation and collinearity.
4. Avoid entering redundant total scores and their constituent items indiscriminately.
5. Use regularisation.
6. Compare alternative model specifications.

For a simple interpretable baseline, use ridge logistic regression.

\\[ logit(p_i)=\beta_0+\sum\_{j=1}^{k}\beta_jX\_{ij} \\]

With ridge penalisation:

\\[ Loss=-\ell(\beta)+\lambda\sum\_{j=1}^{k}\beta_j^2 \\]

Ridge regression is particularly useful when predictors are correlated.

LASSO can help with variable selection, but its selection stability must be examined. Elastic net offers a compromise.

## **7.4 When to use gradient boosting**

I would not jump immediately to XGBoost, LightGBM or another boosting algorithm.

Compare:

| Model                     | Role                                        |
| ------------------------- | ------------------------------------------- |
| Logistic regression       | Baseline, interpretable                     |
| Ridge logistic regression | Correlated predictors                       |
| Elastic net               | Regularised predictor selection             |
| Random forest             | Nonlinear comparison                        |
| Gradient boosting         | Nonlinear interactions and complex patterns |

Only advance to gradient boosting if:

- There is adequate event volume.
- There is evidence of meaningful nonlinear relationships.
- It improves external validation performance.
- Calibration remains acceptable.
- It improves clinically relevant net benefit.
- Its performance is not disproportionately poor in subgroups.

A complex model that increases AUC slightly while worsening calibration and referral burden is not necessarily an improvement.

TRIPOD+AI recommends transparent reporting of model development and evaluation, while PROBAST+AI provides a framework for assessing bias and applicability.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.bmj.com\&sz=32)

BMJ+1



## **7.5 The hard safety override**

This should be an architectural invariant, not a statistical preference.

I recommend separating the system into two components:

**Component 1 — Deterministic safety engine**

- Evaluates explicit safety triggers.
- Applies the highest applicable safety tier.
- Cannot be overridden by probability estimates.
- Uses independently tested transition rules.

**Component 2 — Statistical assessment engine**

- Estimates outcome-specific probabilities.
- Provides calibrated estimates where validated.
- Can increase the referral priority.
- Cannot decrease the safety tier established by Component 1.

**Final output**

\\[ T\_{final}=\max(T\_{hard},T\_{statistical}) \\]

Statistical output is allowed to escalate, never de-escalate, an existing hard safety classification.

There should be no code path in which a low predicted probability can negate an affirmative hard safety rule.

Test this property with exhaustive state-transition tests and property-based tests, not just a handful of manually selected examples.

Also distinguish a safety tier from a probability. A maximum across ordinal categories is meaningful only when the categories have a consistently defined ordering.

# **8. Evaluating adaptive testing and stopping**

Your maximum-expected-entropy-reduction strategy is mathematically reasonable for general information acquisition.

It is not sufficient for clinical safety.

The next question that reduces uncertainty the most is not necessarily the question that most reliably detects an acute safety concern.

For example, an item might provide excellent information about general psychological distress while providing little information about immediate safety.

## **8.1 Replace unrestricted entropy maximisation with constrained selection**

Use a constrained objective:

\\[ q^\*=\arg\max_q E[\Delta I(q)] \\]

Subject to:

- Required safety questions have been completed.
- All hard safety rules remain active.
- The next question is appropriate for the participant's previous responses.
- The question does not bypass a mandatory escalation pathway.
- No safety-critical question is omitted solely because its expected entropy reduction is low.

Here, \\(\Delta I(q)\\) can represent expected information gain or another prespecified information measure.

The constraints matter more than the particular information metric.

## **8.2 Three systems to compare**

Evaluate three versions:

| System | Description                               |
| ------ | ----------------------------------------- |
| A      | Full fixed questionnaire                  |
| B      | Current adaptive questionnaire            |
| C      | Safety-constrained adaptive questionnaire |

Use the same participants and evaluate all three against the same reference outcome.

Where participants do not answer a question because of adaptive routing, do not assume the unobserved answer is negative.

## **8.3 Primary adaptive-testing metric**

Use the paired sensitivity difference:

\\[ \Delta Se=Se\_{Adaptive}-Se\_{Full} \\]

Predefine a non-inferiority margin.

For example, an initial research margin of −0.01 means that the adaptive strategy must not lose more than one percentage point of sensitivity relative to the full questionnaire.

This is a proposed research margin, not an established acceptable clinical safety threshold.

Test:

\\[ H_0:\Delta Se\leq-0.01 \\]

\\[ H_1:\Delta Se>-0.01 \\]

The lower bound of the appropriate paired 95% confidence interval must exceed −0.01.

I would also report:

- Sensitivity by individual safety trigger.
- Number of safety-critical questions omitted.
- Referral rate.
- Median completion time.
- 90th-percentile completion time.
- Incomplete assessment rate.
- Number of cases where full assessment detected an issue missed by adaptive assessment.

Use paired methods such as McNemar analysis for discordant binary classifications, alongside an appropriate confidence interval for the paired sensitivity difference.

## **8.4 Simulation and shadow testing**

Before participant-facing adaptive deployment:

1. Generate synthetic response patterns covering every branch.
2. Test every possible hard-rule combination.
3. Simulate missing answers.
4. Test contradictory responses.
5. Test browser interruption and resumption.
6. Compare adaptive and full questionnaire outputs.
7. Run the adaptive engine in shadow mode against complete questionnaire responses.

For safety-critical stopping rules, I would want 100% coverage of the specified deterministic rule tests.

That does not mean 100% clinical sensitivity. It means the implemented rules behave exactly as specified.

## **8.5 A concern about your existing gating**

Your PHQ-2 and GAD-2 gates are reasonable screening-efficiency mechanisms only for their intended constructs.

They must not become gates to the suicide-safety assessment.

A person can have significant suicide-related concerns without meeting a PHQ-2 threshold.

Therefore:

- PHQ-2 must not control access to essential safety assessment.
- GAD-2 must not control access to essential safety assessment.
- An affirmative ideation response must activate the safety pathway independently.
- A missing response must never be silently converted into a negative response.

Also, an acuity-related response should trigger immediate presentation of appropriate safety support and a clear route to human assistance. Do not treat merely ending the questionnaire as equivalent to completing a safe escalation.

# **9. Fairness, subgroup performance and model drift**

An overall sensitivity of 95% does not guarantee that the system achieves 95% sensitivity for every population.

Your ASQ benchmark already illustrates why this matters: the reported specificity differs between girls and boys in the cited external cohort.

That difference should prompt investigation, not an assumption that every group will behave similarly in your system.

## **9.1 Subgroups to evaluate**

At minimum:

| Dimension                | Suggested analysis groups                        |
| ------------------------ | ------------------------------------------------ |
| Age                      | 18–24, 25–34, 35–49, 50+                         |
| Sex/gender               | Prespecified, appropriately collected categories |
| Language                 | English, romanised Hindi/Hinglish                |
| Education                | Lower, middle and higher educational attainment  |
| Recruitment setting      | Community, primary care, specialist settings     |
| Baseline prevalence      | Lower- and higher-prevalence populations         |
| Disability/accessibility | Relevant accessibility groups                    |
| Digital literacy         | Lower and higher digital familiarity             |

Do not collapse small or diverse populations into an artificial binary merely to obtain statistically significant results.

## **9.2 Metrics for every subgroup**

Report:

1. Sensitivity.
2. Specificity.
3. False-negative rate.
4. PPV.
5. NPV.
6. Referral rate.
7. Calibration intercept.
8. Calibration slope.
9. Brier score.
10. Missing-response rate.
11. Questionnaire completion rate.
12. Adaptive stopping rate.

For the safety endpoint, I would prioritise sensitivity and false-negative rates over aggregate accuracy.

## **9.3 Proposed fairness alert thresholds**

These are operational research triggers to investigate, not universal clinical standards.

| Signal               | Proposed alert                                                         |
| -------------------- | ---------------------------------------------------------------------- |
| Subgroup sensitivity | More than 5 percentage points below overall sensitivity                |
| Sensitivity          | Point estimate below 0.95                                              |
| Specificity          | More than 10 percentage points below overall                           |
| Calibration slope    | Outside 0.80–1.20                                                      |
| Missing responses    | More than 5 percentage points above baseline                           |
| Referral rate        | More than 20% relative increase without an explained prevalence change |
| DIF                  | Material item-level DIF after appropriate multiplicity control         |
| Language performance | Meaningful deterioration in comprehension or sensitivity               |

Use confidence intervals and minimum subgroup sample sizes before drawing conclusions.

A subgroup with only 12 positive cases cannot reliably demonstrate that sensitivity is equivalent to a subgroup with 200 positive cases.

For formal fairness comparisons, use interaction models and standardised performance estimates where appropriate.

## **9.4 Monitoring schedule**

I recommend:

**First month**

Intensive monitoring

- Weekly safety review.
- Weekly missingness and referral analysis.
- Review every reported safety incident.
- Review classifier errors.

**Months 2–6**

- Monthly performance report.
- Monthly subgroup assessment.
- Review outcome ascertainment.
- Examine changes in referral volume.

**After six months**

- Quarterly comprehensive validation review.
- Annual external validation where feasible.
- Immediate review after material algorithm or instrument changes.

A critical distinction: monitoring the input distribution is not the same as monitoring clinical performance.

For example, a change in language distribution may be visible immediately, while a change in 90-day outcome sensitivity may only become apparent after sufficient follow-up.

Use:

- Population Stability Index (PSI).
- Kolmogorov–Smirnov statistics for suitable continuous variables.
- Missingness trends.
- Outcome prevalence trends.
- Calibration monitoring.
- Subgroup-specific sensitivity.

A PSI above 0.20 can be used as an investigation trigger, but should not automatically cause model retraining.

**Never automatically retrain or recalibrate a safety model merely because drift has been detected.** First investigate the source, verify outcome data and assess the effect of any proposed change.

# **10. Failure analysis: every false negative**

This should be a formal safety-governance process.

I would make false-negative review mandatory, not optional.

## **10.1 Define a false negative precisely**

For example:

- System classification: no escalation.
- Independent reference assessment: clinically significant safety concern.

For prospective outcomes:

- System predicted below the prespecified referral threshold.
- Participant experienced the defined outcome within the prediction horizon.

Keep these two types of false negatives separate.

A system that misses current ideation and a system that fails to predict a suicide attempt three months later are not necessarily failing in the same way.

## **10.2 False-negative review workflow**

1. **Identify the case**

   Flag every independently confirmed false negative.
2. **Preserve the original algorithm version**

   Record the exact rules, item versions, threshold and routing version that were active.
3. **Reconstruct the session**

   Examine the response sequence, skipped questions, missing values and state transitions.
4. **Conduct independent clinical review**

   Have two appropriately qualified reviewers assess the available evidence independently.
5. **Classify the failure**

   Determine whether it was a measurement, routing, logic, calibration, classifier, usability or outcome-ascertainment failure.
6. **Determine preventability**

   Could the case have been identified using the information available at the time?
7. **Correct and retest**

   Implement a controlled change, rerun regression testing and conduct prospective revalidation where needed.

## **10.3 Failure taxonomy**

Use a standardised classification.

| Failure category           | Example                                            |
| -------------------------- | -------------------------------------------------- |
| Instrument failure         | Participant's response was not adequately captured |
| Wording failure            | Question misunderstood                             |
| Gating failure             | Essential safety question was never presented      |
| State-machine failure      | Incorrect transition occurred                      |
| Rule failure               | Hard safety trigger did not activate               |
| Fusion failure             | Higher safety tier was incorrectly discarded       |
| Probability failure        | Incorrect risk estimate                            |
| Classifier failure         | Free-text concern misclassified                    |
| Language failure           | Romanised language expression was not recognised   |
| Missing-data failure       | Missing response interpreted as negative           |
| User-experience failure    | Participant abandoned the questionnaire            |
| Reference-standard failure | Clinical outcome incorrectly adjudicated           |

## **10.4 Review every false negative, but don't stop there**

A false-negative-only review can create hindsight bias.

Also review:

- Randomly selected true negatives.
- Randomly selected false positives.
- All high-risk escalations.
- Incomplete sessions.
- Cases with contradictory answers.
- Cases where clinicians disagree with the system.

This gives you a more balanced understanding of the system.

## **10.5 Root-cause metrics**

Track:

\\[ FNR=\frac{FN}{TP+FN} \\]

\\[ Missed\ Case\ Rate= \frac{\text{False negatives attributable to a failure category}} {\text{All reference-positive cases}} \\]

Also calculate:

- Percentage of false negatives attributable to gating.
- Percentage attributable to wording.
- Percentage attributable to state-machine defects.
- Percentage attributable to missing data.
- Percentage attributable to classifier decisions.
- Percentage attributable to clinical-reference disagreement.

The last measure is important because your reference standard is not necessarily perfect.

## **10.6 Critical system requirement: privacy versus safety**

Your architecture says that no data is stored on the server.

That is a legitimate privacy objective, but it creates an operational question.

How will you:

- Review a false negative?
- Verify an incident?
- Reconstruct a routing failure?
- Establish which algorithm version was active?
- Determine whether the escalation pathway worked?

I would not solve this by silently introducing identifiable server-side storage.

Instead, design a consent-based research and safety-evaluation architecture with appropriate data minimisation, explicit retention periods, access controls and independent ethics/privacy review.

Keep the clinical safety response independent of research consent.

A participant declining research data collection must not lose access to safety support.

Also, do not promise that a system with no persistent data storage can provide ongoing monitoring or follow-up unless a separately governed human-service mechanism actually exists.

# **11. The text classifier: a major deployment concern**

Do not deploy as a safety decision-maker

Your classifier has four classes:

- Low.
- Moderate.
- High self-harm.
- High harm-to-others.

Its held-out accuracy is 0.51.

That number is insufficient to establish its safety.

Accuracy is particularly misleading when class distributions are imbalanced.

For example, a classifier that labels every input as the majority class can achieve apparently respectable accuracy while missing nearly every high-risk case.

## **11.1 Metrics required**

For each of the four classes, calculate:

| Metric                   | Why                                            |
| ------------------------ | ---------------------------------------------- |
| Class-specific recall    | Detects missed cases                           |
| Class-specific precision | Measures false-positive burden                 |
| Specificity              | Measures correct rejection of non-class cases  |
| Macro-F1                 | Prevents majority classes dominating the score |
| Weighted-F1              | Overall class-frequency-weighted performance   |
| Balanced accuracy        | Gives equal weight to class recall             |
| One-vs-rest PR-AUC       | Useful for rare classes                        |
| Confusion matrix         | Reveals class-specific errors                  |
| Calibration              | Required if class probabilities are produced   |

For the high self-harm and high harm-to-others classes, show recall and confidence intervals separately.

Do not allow a good low-risk classification rate to conceal poor high-risk detection.

## **11.2 How I would use it**

At present:

1. Keep the classifier out of the primary safety decision.
2. Evaluate it in shadow mode.
3. Compare its outputs against independently adjudicated examples.
4. Investigate false negatives individually.
5. Test English, Hinglish, spelling variation, colloquialisms and ambiguous expressions.
6. Assess whether it adds incremental value over structured questionnaire responses.

A low-confidence classifier should be able to abstain.

It should not convert uncertainty into a low-risk classification.

Also, high harm-to-others requires a separate, clinically governed response policy. It should not be treated as interchangeable with suicide risk.

# **12. What would make me distrust this system?**

Here are the design decisions I would challenge during a clinical validation review.

| Red flag                                      | Why it concerns me                                      | Required correction                              |
| --------------------------------------------- | ------------------------------------------------------- | ------------------------------------------------ |
| Multiplying all literature LRs                | Outcomes and populations differ                         | Use outcome-specific model development           |
| Treating OR and RR as LRs                     | Different statistical quantities                        | Preserve original effect measures                |
| PHQ-2 gating safety questions                 | Can miss people outside depression-screening thresholds | Independent safety pathway                       |
| C-SSRS used as its own reference              | Incorporation bias                                      | Independent clinician assessment                 |
| Classifier accuracy of 0.51                   | Insufficient class-specific evidence                    | Shadow evaluation                                |
| Entropy-only question selection               | Information gain does not guarantee safety              | Safety-constrained adaptive selection            |
| No prospective follow-up                      | Cannot establish future risk prediction                 | Prospective cohort                               |
| Reporting only AUC                            | Conceals operating-point failures                       | Sensitivity, calibration, PR-AUC and net benefit |
| Reporting only aggregate accuracy             | Conceals subgroup failures                              | Subgroup-specific evaluation                     |
| Using a single dataset for tuning and testing | Optimistic performance estimates                        | Locked external validation                       |
| Treating missing answers as negative          | Artificially reduces apparent risk                      | Explicit unknown state                           |
| Changing validated question wording           | Original validation may no longer apply                 | Preserve original instruments                    |
| No false-negative review                      | No systematic safety learning                           | Mandatory incident review                        |
| No tested referral pathway                    | Detection without response is insufficient              | Test the human escalation pathway                |

## **An additional issue: the intended-use population**

Your system is designed for adults who may be struggling.

That phrase is not a sufficiently precise inclusion criterion for a clinical validation protocol.

You must define:

- Age eligibility.
- Community versus clinical recruitment.
- Whether people currently receiving mental health treatment are included.
- Whether participants with previous attempts are included.
- Language eligibility.
- Digital accessibility requirements.
- Exclusion and interruption rules.

This is particularly important because sensitivity and specificity are not fixed properties independent of population and setting.

A model developed among emergency-department participants may behave differently in a general public check-in.

## **Regulatory and governance considerations**

If this is intended for public use in India or other jurisdictions, do not assume that describing it as a non-diagnostic screening tool automatically removes medical-device or other regulatory obligations.

Conduct a jurisdiction-specific regulatory assessment before deployment.

For example, the FDA's clinical decision-support framework distinguishes software intended to support independent professional judgement from functions that provide clinical outputs without that independent review.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.fda.gov\&sz=32)

FDA+1



You will also need:

- Research ethics committee approval where applicable.
- Informed consent and age verification.
- Data protection and security assessment.
- Clinical safety governance.
- Documented incident-response procedures.
- Version-controlled algorithms.
- A tested human referral and escalation arrangement.

# **13. Prioritised implementation and research checklist**

I would execute the project in the following order.

**Phase 1 — Clinical and statistical foundations**

P0

0 of 7 completed

0%

Define separate clinical endpoints and prediction horizons

Define an independent reference standard

Freeze original validated instrument wording

Document all deterministic safety rules

Ensure safety assessment is independent of PHQ-2/GAD-2 gates

Remove the 0.51-accuracy classifier from safety decisions

Define the human escalation and crisis-support pathway

**Phase 2 — Measurement development**

P1

- Complete cognitive interviews.
- Establish content validity.
- Conduct exploratory and confirmatory factor analysis.
- Fit appropriate 2PL/GRM models.
- Conduct measurement-invariance testing.
- Complete test-retest reliability assessment.
- Conduct controlled wording experiments.

**Phase 3 — Clinical validation**

P1

- Recruit at least 203 reference-positive participants for the specified sensitivity precision.
- Plan total recruitment using expected prevalence.
- Validate the system against an independent clinical reference.
- Evaluate sensitivity, specificity and NPV.
- Conduct prospective 30-day and 90-day outcome follow-up.
- Perform subgroup validation.
- Lock the statistical analysis plan.

**Phase 4 — Algorithm development**

P2

- Develop ridge logistic regression.
- Investigate correlated predictors.
- Conduct bootstrap internal validation.
- Calibrate probabilities.
- Compare gradient boosting as a secondary model.
- Test safety-constrained adaptive selection.
- Compare adaptive versus full-questionnaire sensitivity.

**Phase 5 — Deployment readiness**

P2

- Complete independent external validation.
- Conduct formal fairness assessment.
- Complete privacy and regulatory review.
- Perform deterministic safety-rule testing.
- Establish false-negative incident review.
- Establish post-deployment monitoring.
- Obtain clinical governance approval.

# **14. Recommended study sizes at a glance**

These are proposed planning targets, not a substitute for simulation-based calculations.

| Research activity                  | Initial target                                        |
| ---------------------------------- | ----------------------------------------------------- |
| Cognitive interviews               | 20–30                                                 |
| Expert content-validity panel      | 6–10                                                  |
| Initial quantitative item pilot    | 200–300                                               |
| Initial IRT development            | 500–1,000                                             |
| Measurement invariance             | Approximately 200 per group                           |
| Sensitivity validation             | 203 positive cases                                    |
| Total validation at 5% prevalence  | 4,060 evaluable                                       |
| Total validation at 10% prevalence | 2,030 evaluable                                       |
| Test-retest study                  | 100–150, subject to reliability precision calculation |
| False-negative review              | Every identified case                                 |

For the prospective prediction model, do not use these cross-sectional sample-size figures as your event requirement.

Calculate the prospective sample size using:

- Expected event incidence.
- Number of candidate predictor parameters.
- Anticipated model fit.
- Desired shrinkage.
- Calibration precision.
- Expected follow-up and attrition.

For example, 203 current-positive participants do not necessarily provide enough future suicide attempts to develop a reliable 90-day prediction model.

# **15. My recommended final architecture**

I would preserve your deterministic state-machine design but reorganise its analytical responsibilities.

**Participant check-in**

One question at a time · No LLM

**Validated instruments**

PHQ-9 · GAD-7 · ASQ · C-SSRS

**New measurement items**

Psychological constructs and contextual indicators

**Deterministic safety engine**

Hard triggers · Mandatory safety pathways · Missing-response handling · Safety-tier calculation

**Adaptive question engine**

Safety-constrained routing · Validated skip logic · Information optimisation

**Statistical assessment engine**

Validated probability models · Calibration · Uncertainty · Optional text-classifier output

**Final safety-aware output**

Maximum applicable safety tier · Human escalation · Appropriate crisis resources · No diagnostic claims

**Independent research and validation layer**

Reference-standard assessments · De-identified research dataset · Model evaluation · False-negative reviews · Fairness and drift monitoring

The research layer should be separately governed from the participant-facing application. The system can avoid routine server-side storage while a separately consented, appropriately protected research programme evaluates its performance.

# **16. Final statistical verdict**

Here is how I would classify your current proposals.

| Component                             | My verdict                                          |
| ------------------------------------- | --------------------------------------------------- |
| Validated screening instruments       | Retain                                              |
| Deterministic state machine           | Retain and formally verify                          |
| Maximum safety-tier fusion            | Retain                                              |
| PHQ-2/GAD-2 gating                    | Retain only for their respective screening pathways |
| New psychological items               | Validate before clinical interpretation             |
| Wording A/B testing                   | Retain with safety constraints                      |
| Naive Bayes literature LR combination | Redesign                                            |
| Logistic regression calibration       | Retain, with proper development and validation      |
| Gradient boosting                     | Defer until sufficient data exists                  |
| Entropy-based question selection      | Replace with safety-constrained optimisation        |
| IRT                                   | Retain for appropriate coherent item banks          |
| Text classifier at 0.51 accuracy      | Shadow evaluation only                              |
| External validation                   | Mandatory before deployment                         |

**Three things I would insist on before approving clinical deployment:**

1. Independent prospective evidence that the system detects the predefined safety outcomes with adequate sensitivity and confidence-interval precision.
2. Formal proof that no probability estimate, adaptive branch, missing value or classifier output can suppress a mandatory safety trigger.
3. Evidence that the human escalation pathway actually works, rather than merely displaying a message.

One final distinction: the reported 45% reduction in suicidal behaviours following safety planning with follow-up is evidence about an intervention pathway, not evidence that a screening algorithm can achieve a 45% improvement in detection. Keep screening effectiveness and downstream intervention effectiveness as separate research questions.

## **17. Research and reporting references**

These are useful methodological foundations for the protocol.

| Reference    | Why it matters                                 |
| ------------ | ---------------------------------------------- |
| STARD 2015   | Diagnostic accuracy study design and reporting |
| TRIPOD+AI    | Prediction model development and validation    |
| PROBAST+AI   | Risk of bias and applicability                 |
| COSMIN       | Psychometric measurement validation            |
| Buderer 1996 | Sample-size estimation for diagnostic tests    |

Primary methodological resources:

1. [STARD 2015 — Diagnostic Accuracy Reporting](https://pmc.ncbi.nlm.nih.gov/articles/PMC5128957/?utm_source=chatgpt.com)&#x20;

   [image](https://www.google.com/s2/favicons?domain=https://pmc.ncbi.nlm.nih.gov\&sz=32)

   PubMed Central (PMC)

2. [TRIPOD+AI — BMJ, 2024](https://www.bmj.com/content/385/bmj-2023-078378?utm_source=chatgpt.com)&#x20;

   [image](https://www.google.com/s2/favicons?domain=https://www.bmj.com\&sz=32)

   BMJ

3. [PROBAST+AI — BMJ, 2025](https://www.bmj.com/content/388/bmj-2024-082505?utm_source=chatgpt.com)&#x20;

   [image](https://www.google.com/s2/favicons?domain=https://www.bmj.com\&sz=32)

   BMJ

4. [COSMIN methodology](https://www.cosmin.nl/?utm_source=chatgpt.com)&#x20;

   [image](https://www.google.com/s2/favicons?domain=https://cosmin.nl\&sz=32)

   COSMIN+1

5. [Diagnostic test sample-size methodology](https://pmc.ncbi.nlm.nih.gov/articles/PMC6683590/?utm_source=chatgpt.com)&#x20;

   [image](https://www.google.com/s2/favicons?domain=https://pmc.ncbi.nlm.nih.gov\&sz=32)

   PubMed Central (PMC)

6. [FDA Clinical Decision Support guidance](https://www.fda.gov/medical-devices/digital-health-center-excellence/step-6-software-function-intended-provide-clinical-decision-support?utm_source=chatgpt.com)&#x20;

   [image](https://www.google.com/s2/favicons?domain=https://www.fda.gov\&sz=32)

   FDA



**My overall recommendation:** Do not begin by trying to optimise the probability score. First establish that the questions are understood, the safety rules are implemented correctly, and the system can be independently validated. Only then should you attempt to build a predictive model.

That order will produce a much more scientifically defensible system than trying to combine every available risk factor into one impressive-looking score.
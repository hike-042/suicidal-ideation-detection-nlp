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

---

# Round 2 (2026-11-30): Advanced statistical and ML layer

Prompt: research/CHATGPT_PROMPT_ADVANCED.md. Source: ChatGPT (Think mode), copied verbatim.

# **Advanced statistical and machine-learning framework for the suicide-risk screening system**

This is a methods and validation framework for research, not a clinical decision protocol. The statistical models below are subordinate to your deterministic safety engine.

The most important design principle remains:

\\[ \boxed{T\_{\mathrm{final}}=\max(T\_{\mathrm{hard}},T\_{\mathrm{stat}})} \\]

The statistical layer can increase the assigned tier, but must never override, downgrade, or suppress a hard-rule escalation.

I will use the following notation throughout:

| Symbol       | Meaning                                                    |
| ------------ | ---------------------------------------------------------- |
| \\(X\\)      | Observed predictor vector                                  |
| \\(Y_A\\)    | Independent clinician-adjudicated current safety concern   |
| \\(Y_B\\)    | Suicidal behaviour during follow-up                        |
| \\(S(X)\\)   | Model-generated risk score                                 |
| \\(p(X)\\)   | Predicted probability of an outcome                        |
| \\(T\\)      | Assigned safety tier                                       |
| \\(n\\)      | Number of participants                                     |
| \\(n\_+\\)   | Number of outcome-positive participants                    |
| \\(\alpha\\) | Maximum tolerable statistical error rate                   |
| \\(\delta\\) | Probability of violating a specified statistical guarantee |
| \\(G(t)\\)   | Probability of remaining uncensored through time \\(t\\)   |

## **First: three distinctions that govern the entire design**

**1. Detecting current concern is different from forecasting behaviour.**

Outcome A is a diagnostic classification problem. Outcome B is a prognostic problem involving a future event and potentially incomplete follow-up.

They require separate models, separate validation datasets or appropriately separated outcome records, and separate performance claims.

**2. A high sensitivity estimate is not automatically a guarantee.**

A model reporting 98% sensitivity is not necessarily guaranteed to have an FNR below 2%. That requires uncertainty quantification, adequate independent positive cases, a prespecified threshold-selection procedure, and assumptions about the target population.

**3. Prediction uncertainty must not become reassurance.**

An uncertain prediction, missing response, model failure, or out-of-distribution observation should never be interpreted as evidence of low risk.

# **1. Distribution-free guarantees on missed cases**

This is one of the most important parts of your proposed system.

The objective is to find a decision threshold \\(c\\) such that:

\\[ \operatorname{FNR}(c) = P(S(X)\<c\mid Y_A=1) \leq \alpha \\]

For example:

\\[ \operatorname{FNR}(c)\leq 0.02 \\]

with confidence:

\\[ 1-\delta=0.95 \\]

This is fundamentally a *class-conditional risk-control problem*.

## **1.1 Split conformal prediction**

Let the data be divided into:

- Training set \\(D\_{\mathrm{train}}\\).
- Calibration set \\(D\_{\mathrm{cal}}\\).
- Independent validation set \\(D\_{\mathrm{test}}\\).

Train the risk model on \\(D\_{\mathrm{train}}\\).

Define a nonconformity score:

\\[ A(x,y)=1-\widehat P(Y=y\mid X=x) \\]

For each observation in the calibration set:

\\[ a_i=A(X_i,Y_i) \\]

Sort the \\(n\_{\mathrm{cal}}\\) calibration scores:

\\[ a\_{(1)}\leq a\_{(2)}\leq \cdots \leq a\_{(n)} \\]

For miscoverage level \\(\epsilon\\), choose:

\\[ k=\left\lceil(n+1)(1-\epsilon)\right\rceil \\]

and:

\\[ q=a\_{(k)} \\]

The conformal prediction set is:

\\[ \mathcal C(X\_{\mathrm{new}}) = \\{y:A(X\_{\mathrm{new}},y)\leq q\\} \\]

Under exchangeability:

\\[ P(Y\_{\mathrm{new}}\in\mathcal C(X\_{\mathrm{new}})) \geq 1-\epsilon \\]

This is a marginal coverage statement, not yet an FNR guarantee.

### **How to use it for missed-case protection**

For the binary screening outcome, the system should only treat the statistical model as supporting a negative classification when the conformal prediction set excludes the positive class.

If:

\\[ \mathcal C(X)=\\{0,1\\} \\]

the result is ambiguous.

If:

\\[ \mathcal C(X)=\\{1\\} \\]

the model supports escalation.

If:

\\[ \mathcal C(X)=\\{0\\} \\]

the model supports a negative statistical classification.

The important requirement is:

\\[ P(1\notin \mathcal C(X)\mid Y=1)\leq \alpha \\]

That is the class-conditional property you actually care about.

Ordinary split conformal guarantees marginal coverage. It does not, by itself, guarantee this conditional property.

## **1.2 Class-conditional conformal: Mondrian conformal**

For your use case, apply Mondrian conformal prediction.

Partition the calibration data by known groups, potentially:

\\[ G= \\{\text{sex},\text{age band},\text{language}\\} \\]

More importantly, condition calibration on the true outcome class.

For the positive class:

\\[ \mathcal I\_+ = \\{i:Y_i=1\\} \\]

Calculate:

\\[ q\_+= \operatorname{Quantile}\_{1-\alpha} \left( A(X_i,1):i\in\mathcal I\_+ \right) \\]

This provides class-conditional coverage:

\\[ P(1\in\mathcal C(X)\mid Y=1) \geq 1-\alpha \\]

under exchangeability within the positive class.

For subgroup \\(g\\):

\\[ q\_{+,g} = \operatorname{Quantile}\_{1-\alpha} \left( A(X_i,1):Y_i=1,G_i=g \right) \\]

Then:

\\[ P(1\in\mathcal C_g(X)\mid Y=1,G=g) \geq 1-\alpha \\]

The price is sample size. Every additional subgroup requires sufficient positive calibration observations.

Do not divide your data into many tiny cells and then report unstable guarantees.

## **1.3 An especially useful alternative: one-sided tolerance calibration**

There is a particularly transparent way to control FNR that I would implement before introducing sophisticated conformal machinery.

Take the calibrated risk score \\(S\\), where larger values indicate greater risk.

Collect \\(m\\) independent positive calibration observations:

\\[ S_1^+,\ldots,S_m^+ \\]

Sort them:

\\[ S\_{(1)}^+\leq\cdots\leq S\_{(m)}^+ \\]

Choose the threshold:

\\[ c=S\_{(k)}^+ \\]

A positive observation is missed if:

\\[ S\_{\mathrm{new}}^+\<c \\]

Under continuous scores and exchangeability:

\\[ F\_+(S\_{(k)}^+) \sim \operatorname{Beta}(k,m+1-k) \\]

where:

\\[ F\_+(s)=P(S\leq s\mid Y=1) \\]

Therefore, select \\(k\\) to satisfy:

\\[ \boxed{ P\left[ \operatorname{Beta}(k,m+1-k)\leq\alpha \right] \geq 1-\delta } \\]

This gives a distribution-free, one-sided tolerance statement about the false-negative probability.

For the most conservative possible threshold, use the minimum positive calibration score:

\\[ c=S\_{(1)}^+ \\]

Then:

\\[ P(F\_+(S\_{(1)}^+) \leq \alpha) = 1-(1-\alpha)^m \\]

For:

\\[ \alpha=0.02,\qquad \delta=0.05 \\]

you require:

\\[ 1-(0.98)^m\geq0.95 \\]

which gives:

\\[ \boxed{m\geq149} \\]

This is an important planning number: you need at least 149 independent positive calibration observations even for this extremely conservative threshold.

You need additional positive observations to select a higher threshold while retaining the same guarantee.

Ties must be handled conservatively, and the score direction and threshold convention must be fixed before calibration.

## **1.4 Conformal Risk Control (CRC)**

Angelopoulos and colleagues generalised conformal prediction into a framework for controlling bounded, monotone loss functions. Their work explicitly considers false-negative-rate control.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://research.google\&sz=32)

research.google



Let a threshold-indexed prediction rule be:

\\[ h_c(X)=\mathbf 1[S(X)\geq c] \\]

Define the class-conditional loss:

\\[ L_c(X,Y)= \mathbf 1[Y=1,S(X)\<c] \\]

When evaluated over positive observations, its expected value is the FNR.

More formally:

\\[ R(c)=E[L_c(X,Y)\mid Y=1] \\]

CRC selects a threshold using calibration losses and monotonicity.

However, there is an important distinction:

- Standard CRC provides an expected-risk guarantee over the calibration procedure and a future observation, up to its finite-sample correction.
- A high-probability guarantee that the selected threshold itself satisfies \\(R(c)\leq\alpha\\) requires an appropriate high-probability construction or an additional risk-testing procedure.

Do not describe these as interchangeable.

## **1.5 Learn-then-Test (LTT)**

For your system, Learn-then-Test is particularly attractive because you may have several candidate thresholds.

Suppose you have \\(M\\) candidate thresholds:

\\[ c_1,c_2,\ldots,c_M \\]

For each one, define:

\\[ H\_{0,j}: \operatorname{FNR}(c_j)\geq\alpha \\]

against:

\\[ H\_{1,j}: \operatorname{FNR}(c_j)<\alpha \\]

On an independent positive calibration sample, let:

\\[ X_j=\text{number of false negatives at threshold }c_j \\]

with \\(m\\) positive observations.

Under the boundary null:

\\[ X_j\sim\operatorname{Binomial}(m,\alpha) \\]

The one-sided p-value is:

\\[ p_j= P\left[ \operatorname{Binomial}(m,\alpha) \leq X_j \right] \\]

Apply multiplicity correction, such as Bonferroni:

\\[ p_j\leq\frac{\delta}{M} \\]

Only thresholds satisfying this condition are accepted.

Choose the largest accepted threshold to maximise specificity while retaining the statistical constraint.

LTT is useful because it permits candidate models or thresholds to be learned first and then tested against explicit risk requirements.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.gsb.stanford.edu\&sz=32)

Stanford Graduate School of Business



### **Estimation and validation**

Use an independent calibration set, not the training set. Freeze the score model before threshold selection.

Report:

- Observed FNR.
- One-sided confidence bound on FNR.
- Number of positive calibration observations.
- Number of independent validation positives.
- Threshold and specificity.
- Subgroup-specific results.
- Calibration and validation time periods.

Do not claim a guarantee based on a calibration sample that has already been used to tune the predictor, repeatedly inspect thresholds, and select the final model without accounting for that selection.

### **Distribution shift and weighted conformal**

Suppose the calibration distribution is \\(P\_{\mathrm{cal}}\\), while deployment follows \\(P\_{\mathrm{test}}\\).

Under covariate shift:

\\[ P\_{\mathrm{cal}}(Y\mid X) = P\_{\mathrm{test}}(Y\mid X) \\]

but:

\\[ P\_{\mathrm{cal}}(X)\neq P\_{\mathrm{test}}(X) \\]

Use density-ratio weights:

\\[ w(x)= \frac{p\_{\mathrm{test}}(x)} {p\_{\mathrm{cal}}(x)} \\]

For the FNR guarantee, the relevant ratio is actually:

\\[ w\_+(x)= \frac{p\_{\mathrm{test}}(x\mid Y=1)} {p\_{\mathrm{cal}}(x\mid Y=1)} \\]

Weighted conformal methods can adjust for this shift when the density ratios are known and the assumed shift structure is valid.

Estimated weights require additional uncertainty accounting. Large weights can also produce very unstable estimates.

Most importantly, **weighted conformal does not repair arbitrary concept drift**. If the relationship between predictors and suicidal behaviour changes, the original conditional model may no longer apply.

### **Pseudocode**

```
def select_safe_threshold(scores_positive, candidates, alpha, delta):    """    Scores must be frozen-model predictions from    an independent positive calibration sample.    """    m = len(scores_positive)    acceptable = []    for threshold in candidates:        misses = sum(            score < threshold            for score in scores_positive        )        p_value = binomial_cdf(            misses,            n=m,            p=alpha        )        if p_value <= delta / len(candidates):            acceptable.append(threshold)    if not acceptable:        return None  # No threshold statistically certified.    return max(acceptable)
```

**Recommendation:** Start with independent positive-class threshold certification and LTT. Then add Mondrian subgroup calibration. Use CRC as an additional framework, not a substitute for demonstrating the precise high-probability FNR claim.

# **2. Time-to-event prediction for outcome B**

Outcome B is different from A because you need to estimate:

\\[ P(T\leq t,\text{event of interest}\mid X) \\]

where \\(t\\) is 30 or 90 days.

A binary 90-day classification loses information about when an event occurred and how much follow-up was available.

I recommend developing a survival model for each clinically meaningful endpoint definition, with a competing-risk formulation where appropriate.

## **2.1 Cox proportional hazards model**

Let:

- \\(T_i\\): event time for participant \\(i\\).
- \\(X_i\\): baseline predictor vector.
- \\(\lambda_i(t)\\): instantaneous event hazard.
- \\(\lambda_0(t)\\): baseline hazard.
- \\(\beta\\): regression coefficient vector.

The Cox model is:

\\[ \boxed{ \lambda_i(t\mid X_i) = \lambda_0(t)\exp(\beta^\top X_i) } \\]

Its survival function is:

\\[ S_i(t)= \exp\left[ -\Lambda_0(t)\exp(\beta^\top X_i) \right] \\]

where:

\\[ \Lambda_0(t)= \int_0^t\lambda_0(u)\\,du \\]

Thus:

\\[ P(T_i\leq t\mid X_i) = 1-S_i(t) \\]

This is suitable when there is one event type and right censoring.

### **Partial likelihood**

Let:

- \\(\delta_i=1\\) if the event was observed.
- \\(R(t_i)\\) be the risk set immediately before event time \\(t_i\\).

The Cox partial likelihood is:

\\[ L_p(\beta)= \prod\_{i:\delta_i=1} \frac{ \exp(\beta^\top X_i) }{ \sum\_{j\in R(t_i)} \exp(\beta^\top X_j) } \\]

The log partial likelihood is:

\\[ \ell_p(\beta)= \sum\_{i:\delta_i=1} \left[ \beta^\top X_i- \log \sum\_{j\in R(t_i)} e^{\beta^\top X_j} \right] \\]

Estimate:

\\[ \hat\beta= \arg\max\_\beta\ell_p(\beta) \\]

Estimate the baseline cumulative hazard using the Breslow estimator:

\\[ \widehat\Lambda_0(t)= \sum\_{t_j\leq t} \frac{d_j}{ \sum\_{i\in R(t_j)} e^{\hat\beta^\top X_i} } \\]

where \\(d_j\\) is the number of events at time \\(t_j\\).

### **Assumption**

Proportional hazards:

\\[ \frac{\lambda(t\mid X_a)} {\lambda(t\mid X_b)} = \exp\left[ \beta^\top(X_a-X_b) \right] \\]

This ratio is constant over time.

Test this using scaled Schoenfeld residuals and time-by-covariate interactions.

It can fail when the effect of psychological pain, sleep disruption, or another predictor changes substantially between the first 30 days and the subsequent period.

You should also inspect nonlinear predictor effects rather than assuming every one-unit increase has the same log-hazard effect.

## **2.2 Competing-risk models**

Here is an important endpoint distinction.

**Death from another cause can be a competing event** because it prevents subsequent observation of the behaviour endpoint.

**Loss to follow-up is ordinarily censoring, not a competing event.**

A person lost to follow-up might still experience the outcome. Treating that person as having experienced a competing event changes the estimand.

For target event \\(k\\), define cause-specific hazards:

\\[ \lambda_k(t\mid X) = \lim\_{\Delta t\to0} \frac{ P(t\leq T\<t+\Delta t,J=k\mid T\geq t,X) }{ \Delta t } \\]

The cumulative incidence function is:

\\[ \boxed{ F_k(t\mid X)= \int_0^t S(u^-\mid X) \lambda_k(u\mid X)\\,du } \\]

where:

\\[ S(t\mid X) = \exp\left[ -\int_0^t \sum\_{k=1}^{K}\lambda_k(u\mid X)\\,du \right] \\]

This is the actual probability of experiencing the target event by time \\(t\\), accounting for competing events.

## **2.3 Fine–Gray subdistribution hazard**

Fine and Gray proposed a proportional hazards model for the subdistribution hazard of a particular failure type.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.tandfonline.com\&sz=32)

Taylor & Francis Online+1



Define:

\\[ \widetilde\lambda_k(t\mid X) = \frac{ f_k(t\mid X) }{ 1-F_k(t\mid X) } \\]

with:

\\[ f_k(t\mid X)= \frac{dF_k(t\mid X)}{dt} \\]

The proportional subdistribution hazard model is:

\\[ \boxed{ \widetilde\lambda_k(t\mid X) = \widetilde\lambda\_{0k}(t) \exp(\gamma^\top X) } \\]

where \\(\gamma\\) is the coefficient vector.

Its cumulative subdistribution hazard is:

\\[ \widetilde\Lambda_k(t\mid X) = \widetilde\Lambda\_{0k}(t) \exp(\gamma^\top X) \\]

and the cumulative incidence is:

\\[ F_k(t\mid X) = 1- \exp\left[ -\widetilde\Lambda\_{0k}(t) e^{\gamma^\top X} \right] \\]

Estimation uses a modified partial likelihood with a subdistribution risk set that retains participants experiencing competing events, together with appropriate censoring weights.

A schematic version is:

\\[ L\_{\mathrm{FG}}(\gamma)= \prod\_{i:J_i=k,\delta_i=1} \frac{ e^{\gamma^\top X_i} }{ \sum_j w_j(t_i)Y_j^\*(t_i)e^{\gamma^\top X_j} } \\]

Here, \\(Y_j^\*(t)\\) represents the modified subdistribution risk-set membership, and \\(w_j(t)\\) accounts for censoring.

**When to use which?**

| Model              | Appropriate purpose                                                              | Main limitation                                                                |
| ------------------ | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| Cause-specific Cox | Understanding associations with the instantaneous target-event hazard            | Does not directly produce target cumulative incidence without combining causes |
| Fine–Gray          | Estimating target-event cumulative incidence in the presence of competing events | Proportional subdistribution hazard assumption may fail                        |
| Aalen–Johansen     | Nonparametric cumulative incidence estimation                                    | Does not inherently provide a multivariable prediction model                   |

For a 30-/90-day prediction system, report the predicted cumulative incidence, not simply a hazard ratio.

## **2.4 Inverse probability of censoring weighting (IPCW)**

Suppose follow-up ends at censoring time \\(C_i\\).

Define:

\\[ G(t\mid X)=P(C_i\geq t\mid X_i) \\]

The IPCW weight is:

\\[ w_i(t)=\frac{1}{\widehat G(t\mid X_i)} \\]

Participants who remain observed despite having a low probability of remaining under observation receive more weight.

This helps correct evaluation for incomplete follow-up under conditional independent censoring.

The censoring model can be estimated with a Cox model or another suitable survival model.

If censoring is informative after conditioning on observed predictors, IPCW based on the wrong censoring model can be biased.

## **2.5 Time-dependent AUC**

Ordinary AUC ignores event timing.

For target event \\(k\\), define:

\\[ AUC_k(t)= P\left[ S_i>S_j \mid T_i\leq t,J_i=k; \ j\text{ is event-free of }k\text{ at }t \right] \\]

The control definition must be explicit. For a cumulative-incidence prediction target, participants who experienced another competing event before \\(t\\) are generally treated as known not to have experienced target event \\(k\\) by \\(t\\).

Estimate the time-dependent ROC using IPCW to account for censoring.

Report:

\\[ AUC_k(30) \\]

and:

\\[ AUC_k(90) \\]

alongside confidence intervals.

The approach is detailed in the BMJ guidance on prediction-model validation with competing risks.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.bmj.com\&sz=32)

BMJ



## **2.6 Time-dependent Brier score**

The Brier score evaluates both discrimination and calibration.

For predicted cumulative incidence:

\\[ \widehat F_k(t\mid X_i) \\]

define:

\\[ BS_k(t)= \frac{1}{n} \sum\_{i=1}^{n} \omega_i(t) \left[ I(T_i\leq t,J_i=k) -\widehat F_k(t\mid X_i) \right]^2 \\]

where \\(\omega_i(t)\\) is the appropriate IPCW contribution.

More explicitly, with \\(\widehat G\\) estimating the censoring survival:

\\[ \begin{aligned} BS_k(t)=\frac1n\sum_i \Bigg[ & \frac{ I(T_i\leq t,J_i=k) }{ \widehat G(T_i^-\mid X_i) } (1-\widehat F\_{ki}(t))^2\\\ +& \frac{ I(T_i\leq t,J_i\neq k) }{ \widehat G(T_i^-\mid X_i) } \widehat F\_{ki}(t)^2\\\ +& \frac{ I(T_i>t) }{ \widehat G(t\mid X_i) } \widehat F\_{ki}(t)^2 \Bigg] \end{aligned} \\]

Censoring before \\(t\\) contributes no known binary outcome directly.

The score must be averaged using a clearly specified time point or interval and a censoring model appropriate to the endpoint.

### **Validation**

Use temporal validation whenever possible. Assess:

- Discrimination: \\(AUC(30), AUC(90)\\).
- Overall prediction error: \\(BS(30), BS(90)\\).
- Calibration-in-the-large.
- Calibration slope.
- Observed versus predicted cumulative incidence.
- Performance by subgroup and site.
- Sensitivity to censoring-model specification.
- Competing-event frequency.

### **Pseudocode**

```
def fit_survival_model(train):    model = CoxPHFitter()    model.fit(        train,        duration_col="followup_days",        event_col="event_observed"    )    check_proportional_hazards(model)    return modeldef validate_30_90_day_risk(    model,    test,    competing_risk_model=None):    if competing_risk_model is not None:        risk_30 = competing_risk_model.cif(test, 30)        risk_90 = competing_risk_model.cif(test, 90)    else:        risk_30 = model.predict_risk(test, 30)        risk_90 = model.predict_risk(test, 90)    return {        "auc_30": ipcw_auc(test, risk_30, 30),        "auc_90": ipcw_auc(test, risk_90, 90),        "brier_30": ipcw_brier(test, risk_30, 30),        "brier_90": ipcw_brier(test, risk_90, 90)    }
```

**My recommendation:** Model B separately at 30 and 90 days using a competing-risk-aware prediction framework. Treat loss to follow-up using censoring methods, never as an ordinary competing event. Keep outcome A's clinician-adjudicated current-concern model separate.

# **3. Bayesian hierarchical models**

This is where I would introduce Bayesian modelling into the system.

Your subgroup variables include:

- Sex.
- Age band.
- Language.
- Potentially site and recruitment source.

A conventional logistic regression can struggle when some combinations have very few positive observations. Hierarchical models address this through partial pooling.

## **3.1 Multilevel logistic regression**

For outcome A:

\\[ Y_i\sim\operatorname{Bernoulli}(p_i) \\]

\\[ \boxed{ \operatorname{logit}(p_i)= \beta_0+ X_i^\top\beta+ u\_{s[i]}+ v\_{a[i]}+ w\_{l[i]} } \\]

where:

- \\(\beta_0\\): population intercept.
- \\(X_i\\): measured predictors.
- \\(\beta\\): fixed-effect coefficients.
- \\(u\_{s[i]}\\): sex-specific random intercept.
- \\(v\_{a[i]}\\): age-band random intercept.
- \\(w\_{l[i]}\\): language-specific random intercept.

Specify:

\\[ u_s\sim N(0,\sigma_s^2) \\]

\\[ v_a\sim N(0,\sigma_a^2) \\]

\\[ w_l\sim N(0,\sigma_l^2) \\]

This is a cross-classified model: an observation can belong simultaneously to a particular sex, age band and language group.

### **Why partial pooling matters**

Imagine the following hypothetical subgroup counts:

| Subgroup | Participants | Positive cases |
| -------- | ------------ | -------------- |
| Group A  | 2,000        | 160            |
| Group B  | 400          | 24             |
| Group C  | 65           | 3              |

An ordinary subgroup-specific logistic model could produce highly unstable estimates for Group C.

A hierarchical model allows its estimate to move towards the overall population estimate while retaining information from its own observations.

The posterior subgroup estimate is informed by both:

\\[ \text{Subgroup evidence} + \text{Population distribution} \\]

This is partial pooling.

It is not the same as pretending all groups have identical risks.

## **3.2 Regularised horseshoe prior**

You have many candidate predictors:

- PHQ-9.
- GAD-7.
- ASQ responses.
- C-SSRS variables.
- Burdensomeness.
- Belongingness.
- Psychological pain.
- Hopelessness.
- Entrapment.
- Connectedness.
- Sleep disruption.
- Access to means.
- Substance use.

Including all these variables and multiple interactions without regularisation creates substantial overfitting risk.

The horseshoe prior is useful when you expect a relatively small number of predictors to carry most of the signal, while allowing some coefficients to escape strong shrinkage.

The ordinary horseshoe is:

\\[ \beta_j\mid\lambda_j,\tau \sim N(0,\tau^2\lambda_j^2) \\]

\\[ \lambda_j\sim C^+(0,1) \\]

\\[ \tau\sim C^+(0,\tau_0) \\]

where:

- \\(\lambda_j\\): local shrinkage parameter.
- \\(\tau\\): global shrinkage parameter.
- \\(C^+\\): half-Cauchy distribution.

For improved stability, use the regularised horseshoe:

\\[ \widetilde\lambda_j^2 = \frac{c^2\lambda_j^2} {c^2+\tau^2\lambda_j^2} \\]

\\[ \beta_j= z_j\tau\widetilde\lambda_j, \qquad z_j\sim N(0,1) \\]

with a slab prior such as:

\\[ c^2\sim \operatorname{InvGamma} \left(\frac{\nu}{2},\frac{\nu s^2}{2}\right) \\]

This provides shrinkage without allowing extremely large coefficients to emerge unchecked.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://ftp.sun.ac.za\&sz=32)

ftp.sun.ac.za



## **3.3 Posterior inference**

Let \\(\Theta\\) represent all model parameters.

The posterior is:

\\[ p(\Theta\mid D) = \frac{ p(D\mid\Theta)p(\Theta) }{ p(D) } \\]

The likelihood for binary outcomes is:

\\[ p(D\mid\Theta) = \prod\_{i=1}^{n} p_i^{Y_i}(1-p_i)^{1-Y_i} \\]

Estimate the posterior using:

- Hamiltonian Monte Carlo.
- No-U-Turn Sampler (NUTS).
- Variational inference for exploratory work, with appropriate uncertainty checks.

For the final research model, I would favour NUTS in PyMC or NumPyro.

Evaluate:

\\[ \widehat R \\]

for convergence, bulk and tail effective sample sizes, divergent transitions, posterior geometry and sensitivity to prior specification.

A good starting convergence target is:

\\[ \widehat R<1.01 \\]

but this is not evidence of predictive validity.

## **3.4 Turning posterior uncertainty into escalation**

Do not make a decision solely on the posterior mean.

For participant \\(i\\), suppose posterior samples of predicted risk are:

\\[ p_i^{(1)},p_i^{(2)},\ldots,p_i^{(M)} \\]

Define:

\\[ Q_i= P(p_i>t\mid D) \\]

Estimate:

\\[ \widehat Q_i= \frac{1}{M} \sum\_{m=1}^{M} \mathbf 1[p_i^{(m)}>t] \\]

For your proposed conservative rule:

\\[ \boxed{ T\_{\mathrm{stat}}\uparrow \quad\text{when}\quad \widehat Q_i>0.10 } \\]

This is equivalent to considering whether the upper 90% posterior uncertainty boundary exceeds the selected risk threshold \\(t\\).

The 0.10 is an illustrative policy parameter, not a universal statistical optimum. Its false-positive and false-negative implications must be measured.

Importantly, posterior uncertainty is not the same as conformal uncertainty. They address different statistical questions.

## **3.5 Posterior predictive checks**

Generate replicated outcomes:

\\[ Y_i^{\mathrm{rep},(m)} \sim \operatorname{Bernoulli}(p_i^{(m)}) \\]

Compare the replicated data against observed data.

Check:

1. Total positive-case frequency.
2. Positive-case frequency by age, sex and language.
3. Predicted versus observed subgroup risk.
4. Extreme-score distributions.
5. Number of missed cases at the operational threshold.
6. Calibration across clinically important risk ranges.

Do not rely only on overall posterior predictive fit. A model can fit the overall sample well while failing for a particular language subgroup.

### **When it works and when it fails**

| Works well                                   | Can fail when                                                 |
| -------------------------------------------- | ------------------------------------------------------------- |
| Small subgroups need partial pooling         | Subgroups have fundamentally different measurement properties |
| Predictors are numerous and correlated       | Priors overwhelm weak data                                    |
| Uncertainty must be propagated               | MCMC diagnostics indicate poor posterior exploration          |
| Cross-classified population structure exists | Too many unsupported interaction terms are included           |

### **Pseudocode**

```
with pm.Model() as model:    beta0 = pm.Normal("beta0", 0, 2.5)    beta = regularized_horseshoe(        "beta",        n_predictors=p    )    sigma_sex = pm.HalfNormal("sigma_sex", 1)    sigma_age = pm.HalfNormal("sigma_age", 1)    sigma_language = pm.HalfNormal("sigma_language", 1)    u_sex = pm.Normal(        "u_sex", 0, sigma_sex,        shape=n_sex_groups    )    u_age = pm.Normal(        "u_age", 0, sigma_age,        shape=n_age_groups    )    u_language = pm.Normal(        "u_language", 0, sigma_language,        shape=n_languages    )    eta = (        beta0        + X @ beta        + u_sex[sex_index]        + u_age[age_index]        + u_language[language_index]    )
```

# **4. Using published literature correctly: Bayesian meta-analytic priors**

This section needs particular care because transferring diagnostic accuracy numbers directly into a new prediction model is a common statistical mistake.

You mentioned:

- ASQ: sensitivity 0.969, specificity 0.876.
- PHQ-9: sensitivity 0.85, specificity 0.85.

These numbers cannot automatically become priors for your own model's regression coefficients.

The outcome being predicted, study population, reference standard and instrument threshold must correspond.

## **4.1 Start with the bivariate diagnostic accuracy model**

Suppose there are \\(J\\) published diagnostic accuracy studies.

For study \\(j\\), define:

- \\(TP_j\\): true positives.
- \\(FN_j\\): false negatives.
- \\(TN_j\\): true negatives.
- \\(FP_j\\): false positives.

Then:

\\[ TP_j\sim \operatorname{Binomial}(n\_{1j},Se_j) \\]

\\[ TN_j\sim \operatorname{Binomial}(n\_{0j},Sp_j) \\]

where:

\\[ n\_{1j}=TP_j+FN_j \\]

\\[ n\_{0j}=TN_j+FP_j \\]

Use the Reitsma bivariate random-effects formulation:

\\[ \begin{pmatrix} \eta_j\\\ \xi_j \end{pmatrix} \sim N_2 \left[ \begin{pmatrix} \mu\_{Se}\\\ \mu\_{FPR} \end{pmatrix}, \Sigma \right] \\]

where:

\\[ \eta_j=\operatorname{logit}(Se_j) \\]

\\[ \xi_j=\operatorname{logit}(1-Sp_j) \\]

and:

\\[ \Sigma= \begin{pmatrix} \sigma\_{Se}^{2} & \rho\sigma\_{Se}\sigma\_{FPR}\\\ \rho\sigma\_{Se}\sigma\_{FPR} & \sigma\_{FPR}^{2} \end{pmatrix} \\]

This models the correlation between study-level sensitivity and false-positive rate.

It also allows genuine between-study heterogeneity instead of assuming that all published studies estimate one identical sensitivity and specificity.

The Reitsma approach is a foundational method for diagnostic accuracy meta-analysis.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.ncbi.nlm.nih.gov\&sz=32)

ncbi.nlm.nih.gov+1



## **4.2 How to translate this into a prior**

Suppose a published meta-analysis estimates:

\\[ Se\sim p(Se\mid D\_{\mathrm{literature}}) \\]

\\[ Sp\sim p(Sp\mid D\_{\mathrm{literature}}) \\]

First obtain the joint posterior distribution of the study-level and population-level sensitivity and specificity.

For a new study:

\\[ \begin{pmatrix} \operatorname{logit}(Se\_{\mathrm{new}})\\\ \operatorname{logit}(1-Sp\_{\mathrm{new}}) \end{pmatrix} \sim N_2(\mu,\Sigma) \\]

This gives an informative prior for the new study's diagnostic accuracy parameters, provided the populations and target constructs are sufficiently comparable.

### **A useful connection to logistic regression**

Suppose a single binary instrument result \\(Z\\) predicts the same underlying condition \\(D\\).

Let:

\\[ Z=1 \quad\text{denote a positive test} \\]

From sensitivity and specificity:

\\[ LR\_+=\frac{Se}{1-Sp} \\]

\\[ LR\_-=\frac{1-Se}{Sp} \\]

Bayes' theorem gives:

\\[ \operatorname{logit}P(D=1\mid Z=0) = \operatorname{logit}(\pi)+\log(LR\_-) \\]

where \\(\pi\\) is the relevant population prevalence.

For positive test results:

\\[ \operatorname{logit}P(D=1\mid Z=1) = \operatorname{logit}(\pi)+\log(LR\_+) \\]

Therefore, in a model with that binary test as the only predictor:

\\[ \boxed{ \beta_1= \log(LR\_+)-\log(LR\_-) } \\]

and:

\\[ \beta_0= \operatorname{logit}(\pi)+\log(LR\_-) \\]

This provides a mathematically defensible way to translate diagnostic accuracy into a prior for a binary test coefficient in this very specific setting.

It does not provide a valid prior for an arbitrary multivariable model containing correlated instrument scores, demographic variables and newly designed questions.

For that, individual-participant data or a proper joint measurement model is needed.

## **4.3 Important correction regarding the PHQ-9 and ASQ**

The published PHQ-9 estimates of 0.85 sensitivity and 0.85 specificity at a cutoff of 10 concern detection of major depression against a semistructured diagnostic interview.

They do not represent sensitivity and specificity for predicting suicidal behaviour.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://jamanetwork.com\&sz=32)

JAMA Network+1



Likewise, an adult medical inpatient validation of the four-item ASQ reported:

\\[ Se=1.00\quad(95\\%\\,CI:0.90-1.00) \\]

\\[ Sp=0.89\quad(95\\%\\,CI:0.86-0.91) \\]

against the Adult Suicidal Ideation Questionnaire, not a future 30- or 90-day behavioural endpoint.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pubmed.ncbi.nlm.nih.gov\&sz=32)

PubMed+1



Consequently:

| Literature result                    | Suitable use                                                      | Unsuitable use                                    |
| ------------------------------------ | ----------------------------------------------------------------- | ------------------------------------------------- |
| PHQ-9 0.85/0.85 for major depression | Prior information about depression measurement                    | Direct prior for future suicidal behaviour        |
| ASQ adult inpatient accuracy         | Prior information about a comparable ideation-screening construct | Direct guarantee of detecting all future attempts |
| New burdensomeness item              | New measurement and association research                          | Assumed established diagnostic accuracy           |

I would not use the provided ASQ 0.969/0.876 figures without tracing the original population, endpoint, reference standard and confidence intervals.

## **4.4 Robust Bayesian borrowing**

You should account for the possibility that published results do not transport to your target population.

Use a robust mixture prior:

\\[ p(\beta)= w\\,p\_{\mathrm{informative}}(\beta) + (1-w)p\_{\mathrm{weak}}(\beta) \\]

where:

- \\(w\\): weight given to the literature-based prior.
- \\(p\_{\mathrm{informative}}\\): literature-derived prior.
- \\(p\_{\mathrm{weak}}\\): broad prior allowing the new data to dominate.

You can also use a commensurate prior:

\\[ \beta\_{\mathrm{new}} \mid\beta\_{\mathrm{old}},\tau \sim N(\beta\_{\mathrm{old}},\tau^2) \\]

Small \\(\tau\\) implies strong borrowing; large \\(\tau\\) weakens borrowing when the populations disagree.

## **4.5 Prior-data conflict checks**

Perform:

**Prior predictive checks**

\\[ Y^{\mathrm{prior}} \sim p(Y\mid\beta)p(\beta) \\]

Examine whether the prior predicts implausibly extreme outcome frequencies.

**Posterior-prior comparison**

Examine how far posterior distributions move from the literature-based prior.

**Leave-one-study-out analysis**

Refit the meta-analysis after removing each contributing study.

**Transportability sensitivity analysis**

Increase the prior variance and reduce the literature borrowing weight.

### **Pseudocode**

```
for study in diagnostic_studies:    observed_tp = study.tp    observed_tn = study.tn    add_binomial_likelihood(        tp=observed_tp,        n_positive=study.diseased,        probability=sensitivity[study.id]    )    add_binomial_likelihood(        tn=observed_tn,        n_negative=study.non_diseased,        probability=specificity[study.id]    )fit_bivariate_random_effects_model()check_prior_predictive()check_posterior_predictive()check_between_study_heterogeneity()check_leave_one_study_out()construct_robust_prior_for_new_population()
```

**Recommendation:** Use published literature to inform measurement parameters and plausible coefficient ranges. Do not import sensitivity and specificity as if they were regression coefficients for a different endpoint.

# **5. Item response theory and adaptive testing done properly**

This is particularly relevant because your questionnaire is a deterministic adaptive state machine.

I would separate two systems:

1. The psychometric measurement model.
2. The hard-rule safety engine.

An adaptive test can be efficient without being allowed to determine whether mandatory safety questions are omitted.

## **5.1 Graded Response Model (GRM)**

For ordinal questions such as psychological pain or hopelessness, the Graded Response Model is appropriate.

Let:

- \\(\theta_i\\): latent trait level for individual \\(i\\).
- \\(a_j\\): discrimination parameter for item \\(j\\).
- \\(b\_{jk}\\): threshold parameter for category \\(k\\).
- \\(K_j\\): number of response categories.

The cumulative response probability is:

\\[ P(Y\_{ij}\geq k\mid\theta_i) = \frac{1}{ 1+\exp[-a_j(\theta_i-b\_{jk})] } \\]

Define:

\\[ P\_{ijk}^\*(\theta_i) = P(Y\_{ij}\geq k\mid\theta_i) \\]

The probability of answering exactly category \\(k\\) is:

\\[ \boxed{ P(Y\_{ij}=k\mid\theta_i) = P\_{ijk}^\*(\theta_i) - P\_{ij,k+1}^\*(\theta_i) } \\]

Use the boundary conventions:

\\[ P\_{ij,0}^\*=1 \\]

\\[ P\_{ij,K_j+1}^\*=0 \\]

An item with high \\(a_j\\) has stronger discrimination across the latent trait range.

The thresholds \\(b\_{jk}\\) describe where respondents transition between response categories.

The model is suitable for ordinal Likert-type responses.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://shiny.cs.cas.cz\&sz=32)

shiny.cs.cas.cz+1



## **5.2 Multidimensional IRT: bifactor model**

Your instrument collection probably does not measure one single latent trait.

A useful research hypothesis is:

- General psychological distress.
- Specific suicidal ideation or suicide-related concern.

Let:

\\[ \boldsymbol\theta_i= \begin{pmatrix} \theta\_{Gi}\\\ \theta\_{Si} \end{pmatrix} \\]

where:

- \\(\theta_G\\): general distress.
- \\(\theta_S\\): specific suicide-related latent construct.

For an ordinal item:

\\[ P(Y\_{ij}\geq k) = \sigma \left( a\_{jG}\theta\_{Gi} + a\_{jS}\theta\_{Si} -b\_{jk} \right) \\]

where:

\\[ \sigma(z)=\frac{1}{1+e^{-z}} \\]

Items measuring general distress can have:

\\[ a\_{jS}=0 \\]

Suicide-specific items may load on both dimensions.

An orthogonal bifactor specification commonly assumes:

\\[ \operatorname{Cov}(\theta_G,\theta_S)=0 \\]

although alternative correlated-factor structures should be evaluated empirically.

### **Important design decision**

The four ASQ items are binary, so they are better represented by dichotomous 2PL item response functions than by an ordinal GRM.

The acuity question should remain a mandatory safety assessment, not merely another item whose administration can be optimised away.

Similarly, access to means and the substances-today question should retain their prescribed safety-engine interpretation. Their inclusion in a psychometric factor model must not alter their hard-rule function.

## **5.3 EAP and MAP ability estimation**

After receiving responses \\(y_1,\ldots,y_m\\), estimate the latent trait.

The posterior is:

\\[ p(\theta\mid y) \propto p(y\mid\theta)p(\theta) \\]

Under local independence:

\\[ p(y\mid\theta) = \prod\_{j=1}^{m} P(Y_j=y_j\mid\theta) \\]

**Expected a posteriori (EAP):**

\\[ \boxed{ \hat\theta\_{\mathrm{EAP}} = \int \theta p(\theta\mid y)d\theta } \\]

**Maximum a posteriori (MAP):**

\\[ \boxed{ \hat\theta\_{\mathrm{MAP}} = \arg\max\_\theta \left[ \log p(y\mid\theta)+\log p(\theta) \right] } \\]

EAP is a posterior mean. MAP is the posterior mode.

For a two-factor model, integrate over the joint distribution:

\\[ \hat{\boldsymbol\theta}\_{EAP} = \int \boldsymbol\theta p(\boldsymbol\theta\mid y) \\,d\boldsymbol\theta \\]

EAP can be more stable for short response sequences; MAP can be sensitive to the prior, especially near the extremes.

## **5.4 Fisher information item selection**

The simplest adaptive selection method is Maximum Fisher Information (MFI).

For a categorical item:

\\[ \boxed{ I_j(\theta)= \sum_k \frac{ \left[ \frac{\partial P\_{jk}(\theta)} {\partial\theta} \right]^2 }{ P\_{jk}(\theta) } } \\]

At each stage:

\\[ j^\*= \arg\max\_{j\in\mathcal U} I_j(\hat\theta) \\]

where \\(\mathcal U\\) is the set of unadministered eligible items.

For multidimensional IRT, use the information matrix:

\\[ \mathbf I_j(\boldsymbol\theta) = \sum_k \frac{ \nabla P\_{jk}(\boldsymbol\theta) \nabla P\_{jk}(\boldsymbol\theta)^\top }{ P\_{jk}(\boldsymbol\theta) } \\]

A design may maximise an information criterion such as:

\\[ \det\left( \sum_j\mathbf I_j \right) \\]

or minimise the posterior variance along the suicide-specific dimension.

## **5.5 Kullback–Leibler information**

Fisher information is local: it measures information around the current estimate.

Kullback–Leibler information can be better when the current trait estimate is uncertain.

For item \\(j\\):

\\[ \boxed{ D\_{KL,j}(\theta\Vert\theta_0) = \sum_k P\_{jk}(\theta) \log \frac{ P\_{jk}(\theta) }{ P\_{jk}(\theta_0) } } \\]

Here:

- \\(\theta_0\\): current trait estimate.
- \\(\theta\\): alternative possible trait level.
- \\(P\_{jk}\\): probability of category \\(k\\).

Average the information across a plausible trait range:

\\[ K_j(\theta_0) = \int\_{\theta_0-\xi}^{\theta_0+\xi} D\_{KL,j}(\theta\Vert\theta_0) d\theta \\]

Then:

\\[ j^\*=\arg\max_jK_j(\hat\theta) \\]

Fisher is computationally efficient and widely used. KL can be more robust early in a short adaptive assessment, when the current estimate is highly uncertain.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pmc.ncbi.nlm.nih.gov\&sz=32)

PubMed Central (PMC)



## **5.6 Sympson–Hetter exposure control**

An excessively popular high-information item can appear in nearly every assessment.

That creates exposure and security concerns.

The Sympson–Hetter method uses an acceptance probability \\(K_j\\) for each item.

When an item is selected:

\\[ P(\text{administer item }j) = K_j \\]

Generate:

\\[ U\sim U(0,1) \\]

Administer if:

\\[ U\leq K_j \\]

Otherwise select another eligible item.

The \\(K_j\\) parameters are calibrated through simulation so item exposure remains below the specified target.

## **5.7 Safety-constrained shadow-test optimisation**

This is the approach I would favour architecturally.

At each adaptive step, construct an optimal remaining test subject to mandatory content constraints.

Define binary variable:

\\[ x_j\in\\{0,1\\} \\]

where \\(x_j=1\\) means item \\(j\\) is included.

Maximise information:

\\[ \max\_{\mathbf x} \sum_j x_j I_j(\hat{\boldsymbol\theta}) \\]

Subject to:

\\[ \sum_jx_j=L \\]

where \\(L\\) is the test-length constraint.

Content requirements:

\\[ l_h \leq \sum_jq\_{jh}x_j \leq u_h \\]

Mandatory safety items:

\\[ \boxed{x_j=1,\quad j\in\mathcal M} \\]

where \\(\mathcal M\\) is the mandatory safety-item set.

Previously answered items:

\\[ x_j=0,\quad j\in\mathcal A \\]

where \\(\mathcal A\\) denotes already administered items, unless repeat administration is explicitly part of the protocol.

Additional constraints can regulate exposure, item overlap and domain coverage.

This is an integer optimisation problem.

The shadow-test approach is especially valuable for enforcing content and item-exposure constraints simultaneously.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://journals.sagepub.com\&sz=32)

Sage Journals+1



### **When IRT fails**

IRT does not solve every measurement problem.

Common failures include:

- Local dependence between highly similar questions.
- Poorly estimated item discrimination.
- Nonmonotonic responses.
- Multilingual differential item functioning.
- Insufficient respondents in extreme latent-trait ranges.
- Treating multiple distinct constructs as one dimension.

In particular, you cannot declare your new questions validated merely because an IRT model converges.

You need factor-structure testing, item fit, local-dependence testing, DIF analysis, reliability and independent validation.

### **Pseudocode**

```
def adaptive_next_item(    theta,    item_pool,    administered,    mandatory,    exposure_limits):    eligible = [        item for item in item_pool        if item.id not in administered        and item.is_eligible(theta)    ]    # Mandatory safety items are scheduled independently    # and cannot be removed by the information optimiser.    shadow_test = solve_shadow_test(        eligible_items=eligible,        theta=theta,        mandatory_items=mandatory,        information_objective="max_information",        exposure_constraints=exposure_limits    )    return shadow_test.next_optional_item()
```

**Recommendation:** The correct architecture is a safety-constrained adaptive questionnaire, not an unconstrained CAT. Mandatory questions are absolute constraints in the optimisation problem.

# **6. Sequential decisions inside one assessment session**

A sequential procedure asks whether enough information has been collected to stop administering additional optional questions.

You can formalise this with Wald's Sequential Probability Ratio Test (SPRT).

Let:

\\[ H_0:\theta\leq\theta_0 \\]

\\[ H_1:\theta\geq\theta_1 \\]

where:

- \\(\theta_0\\): a prespecified low-concern latent state boundary.
- \\(\theta_1\\): a prespecified elevated-concern latent state boundary.
- \\(\theta_1>\theta_0\\).

The interval between these hypotheses is an indifference region.

## **6.1 Likelihood ratio**

After \\(n\\) responses:

\\[ \boxed{ \Lambda_n = \prod\_{j=1}^{n} \frac{ f_1(y_j\mid i_j,H\_{j-1}) }{ f_0(y_j\mid i_j,H\_{j-1}) } } \\]

Here:

- \\(y_j\\): response to question \\(j\\).
- \\(i_j\\): selected item.
- \\(H\_{j-1}\\): response history before question \\(j\\).
- \\(f_0\\): response likelihood under the lower-concern hypothesis.
- \\(f_1\\): response likelihood under the elevated-concern hypothesis.

Using the log likelihood ratio:

\\[ Z_n= \log\Lambda_n \\]

\\[ Z_n= \sum\_{j=1}^{n} \log \frac{ f_1(y_j\mid i_j,H\_{j-1}) }{ f_0(y_j\mid i_j,H\_{j-1}) } \\]

## **6.2 Wald stopping boundaries**

Set:

\\[ A=\frac{1-\beta}{\alpha} \\]

\\[ B=\frac{\beta}{1-\alpha} \\]

Then:

\\[ \Lambda_n\geq A \implies \text{accept evidence for }H_1 \\]

\\[ \Lambda_n\leq B \implies \text{accept evidence for }H_0 \\]

Otherwise:

\\[ B<\Lambda_n\<A \implies \text{continue sampling} \\]

For example, with:

\\[ \alpha=0.01,\quad\beta=0.02 \\]

the approximate Wald boundaries are:

\\[ A=98 \\]

\\[ B\approx0.0202 \\]

The error probabilities are:

\\[ P(\text{reject }H_0\mid H_0)\lesssim\alpha \\]

\\[ P(\text{reject }H_1\mid H_1)\lesssim\beta \\]

These are classical nominal bounds under the test's specified statistical assumptions. Wald's approximations can be affected by overshoot and composite hypotheses.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pmc.ncbi.nlm.nih.gov\&sz=32)

PubMed Central (PMC)+1



## **6.3 Bayesian sequential alternative**

A Bayesian approach updates posterior odds:

\\[ \frac{P(H_1\mid y\_{1:n})} {P(H_0\mid y\_{1:n})} = \frac{P(H_1)} {P(H_0)} \times BF\_{10} \\]

where:

\\[ BF\_{10}= \frac{ P(y\_{1:n}\mid H_1) }{ P(y\_{1:n}\mid H_0) } \\]

Stop optional questioning when the posterior crosses a prespecified upper or lower boundary.

Unlike the simple-hypothesis SPRT, this formulation can explicitly integrate over distributions of possible latent states.

## **6.4 Critical restriction for your adaptive questionnaire**

Your item selection depends on previous answers.

Therefore, do not blindly multiply unconditional item-response probabilities.

Instead, use the conditional likelihood:

\\[ P(y_j\mid i_j,H\_{j-1}) \\]

The item-selection policy must be fixed and represented correctly in the model.

The classical SPRT guarantees require independent observations under simple hypotheses, or a valid conditional likelihood-ratio process. Composite hypotheses and model misspecification need additional treatment.

## **6.5 How it combines with the hard-rule engine**

There must be two distinct stopping mechanisms.

**Statistical stopping:** enough information has been collected to stop optional psychometric questions.

**Safety stopping:** a hard safety rule has been triggered, requiring the designated safety pathway.

The lower SPRT boundary must never become a mechanism for bypassing mandatory safety questions.

The algorithm is:

```
def sequential_questioning(session):    while session.optional_questions_remaining:        if session.hard_rule_triggered:            return "SAFETY_ESCALATION"        update_conditional_likelihood_ratio(session)        if session.likelihood_ratio >= UPPER_BOUND:            return "STATISTICAL_ESCALATION"        if session.likelihood_ratio <= LOWER_BOUND:            return "STOP_OPTIONAL_QUESTIONS"        session.ask_next_eligible_optional_item()    return "MANDATORY_SAFETY_REVIEW"
```

The final tier remains:

\\[ T\_{\mathrm{final}}= \max(T\_{\mathrm{hard}},T\_{\mathrm{stat}}) \\]

**Recommendation:** Use sequential testing to reduce unnecessary optional questions, not to certify that somebody is safe or to replace the independent clinician evaluation.

# **7. Decision theory: expected utility, net benefit and value of information**

This section determines why one threshold should be preferred over another.

A model with excellent AUC can still be a poor screening model if its false-negative consequences are unacceptable.

## **7.1 Deriving the optimal risk threshold**

Define two actions:

- \\(a_1\\): escalate.
- \\(a_0\\): do not statistically escalate.

Let:

- \\(C\_{FP}\\): cost of a false positive.
- \\(C\_{FN}\\): cost of a false negative.
- \\(p=P(Y=1\mid X)\\).

Expected cost of escalation:

\\[ EC(a_1)=C\_{FP}(1-p) \\]

Expected cost of not escalating:

\\[ EC(a_0)=C\_{FN}p \\]

Escalate when:

\\[ C\_{FP}(1-p)\<C\_{FN}p \\]

Rearranging:

\\[ C\_{FP}\<p(C\_{FP}+C\_{FN}) \\]

Therefore:

\\[ \boxed{ p_t= \frac{C\_{FP}}{C\_{FP}+C\_{FN}} } \\]

This is the theoretical expected-cost threshold under this simplified two-action cost structure.

## **7.2 Encoding your 50–100 times cost assumption**

Set:

\\[ C\_{FP}=1 \\]

and:

\\[ C\_{FN}\in[50,100] \\]

For \\(C\_{FN}=50\\):

\\[ p_t=\frac1{51}=0.01961 \\]

For \\(C\_{FN}=100\\):

\\[ p_t=\frac1{101}=0.00990 \\]

**Illustrative decision thresholds**

# **1.96%**

FN cost 50× FP cost

# **0.99%**

FN cost 100× FP cost

Decision-theory illustrations, not validated operational thresholds.

This gives you a rigorous justification for investigating very low escalation thresholds.

However, the cost ratio is a policy assumption. It must be derived from actual consequences, including burden on the assessment service, false alarms, unnecessary reviews, missed cases and downstream resource allocation.

It should not be mistaken for a clinically established threshold.

## **7.3 A more complete cost matrix**

For a binary screening decision:

| Actual outcome     | No escalation | Escalation |
| ------------------ | ------------- | ---------- |
| No current concern | 0             | \\(-1\\)   |
| Current concern    | \\(-100\\)    | 0          |

You can expand this to four safety tiers.

For example, define:

\\[ C\_{ab} = \text{cost of assigning tier }b \text{ when the reference tier is }a \\]

Then select:

\\[ T^\*= \arg\min_t \sum_a P(Y=a\mid X)C\_{at} \\]

For your actual system, any such optimisation must be constrained by the hard safety rules.

## **7.4 Decision curve analysis and net benefit**

The standard net benefit at threshold \\(p_t\\) is:

\\[ \boxed{ NB(p_t) = \frac{TP}{n} - \frac{FP}{n} \frac{p_t}{1-p_t} } \\]

The second term penalises false positives according to their relative decision cost.

Compare:

1. The statistical model.
2. Escalate everybody.
3. Escalate nobody.
4. An established-rule-based strategy.
5. The proposed hybrid hard-rule plus statistical strategy.

Plot:

\\[ NB(p_t) \\]

against:

\\[ p_t \\]

across the prespecified decision range.

Decision curves are useful because they evaluate clinical or operational consequences rather than discrimination alone. Their interpretation still depends on the validity of the assumed threshold and utility structure.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pmc.ncbi.nlm.nih.gov\&sz=32)

PubMed Central (PMC)+1



## **7.5 Expected Value of Perfect Information (EVPI)**

Suppose the model's coefficients and true predictive performance are uncertain.

Let:

- \\(\theta\\): unknown model parameters or true performance quantities.
- \\(a\\): available decision.
- \\(U(a,\theta)\\): utility.

The EVPI is:

\\[ \boxed{ EVPI= E\_\theta\left[ \max_a U(a,\theta) \right] - \max_a E\_\theta[U(a,\theta)] } \\]

It measures the value of eliminating all uncertainty before making a decision.

A high EVPI means resolving uncertainty could materially improve decisions.

## **7.6 Expected Value of Sample Information (EVSI)**

Perfect information is usually impossible or prohibitively expensive.

Instead, consider a new study producing data \\(Z\\).

\\[ \boxed{ EVSI= E_Z \left[ \max_a E[U(a,\theta)\mid D,Z] \right] - \max_a E[U(a,\theta)\mid D] } \\]

where \\(D\\) represents existing data.

Subtract the cost of collecting new data:

\\[ EVSI\_{\mathrm{net}}=EVSI-C\_{\mathrm{study}} \\]

Collecting further data has positive expected economic value when:

\\[ EVSI>C\_{\mathrm{study}} \\]

For this project, calculate EVSI for studies that would reduce uncertainty about:

- FNR at the intended operational threshold.
- Subgroup-specific FNR.
- 30-/90-day calibration.
- Incremental value of new questionnaire items.
- False escalation burden.

### **Pseudocode**

```
for cost_ratio in [50, 75, 100]:    threshold = 1 / (1 + cost_ratio)    evaluate_model_at_threshold(        probabilities=predictions,        threshold=threshold    )    calculate_net_benefit()    calculate_false_negative_cost()    calculate_false_positive_cost()compare_against_baseline_strategies()
```

**Recommendation:** Use decision curves and explicit cost matrices to choose operational thresholds. Use EVSI when prioritising the next research study, rather than collecting additional predictors simply because they are available.

# **8. Fairness with statistical guarantees**

This is especially important in a multilingual assessment.

Your proposed system could encounter differences in:

- Language comprehension.
- Interpretation of psychological pain questions.
- Willingness to disclose sensitive information.
- Response distributions.
- Subgroup outcome prevalence.
- Access to follow-up and independent clinical assessment.

A single overall sensitivity figure cannot demonstrate fairness.

## **8.1 Multiaccuracy**

Let:

\\[ p(X)=P(Y=1\mid X) \\]

A predictor is approximately multiaccurate with respect to a class of subgroup functions \\(\mathcal G\\) if:

\\[ \boxed{ \left| E[(Y-p(X))g(X)] \right| \leq\epsilon \quad \forall g\in\mathcal G } \\]

Here, \\(g(X)\\) represents an indicator or bounded function identifying a subgroup.

For example:

\\[ g(X)= \mathbf 1[\text{language}=\text{Tamil}] \\]

The requirement is that prediction errors should not systematically accumulate for the selected subgroup.

## **8.2 Multicalibration**

Multicalibration is stronger because it examines calibration within subgroup-specific risk ranges.

Let \\(G\\) denote a subgroup and \\(B\\) a prediction-probability bin.

Require:

\\[ \boxed{ \left| E[Y-p(X) \mid p(X)\in B,G=g] \right| \leq\epsilon } \\]

for every adequately represented subgroup and probability bin.

For example, among participants receiving predicted risk around 10% in a particular language group, the observed event frequency should be approximately 10%, subject to the chosen tolerance.

This is useful for overlapping subgroups rather than only broad demographic categories.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

Proceedings of Machine Learning Research



## **8.3 Equalised false-negative rates**

For a binary decision:

\\[ \operatorname{FNR}\_g = P(\widehat Y=0\mid Y=1,G=g) \\]

Equalised opportunity for the positive class requires:

\\[ \operatorname{FNR}\_{g_1} = \operatorname{FNR}\_{g_2} \\]

For your screening application, however, I would use a stronger requirement:

\\[ \boxed{ UCB\_{1-\delta} (\operatorname{FNR}\_g) \leq\alpha \quad\forall g } \\]

where \\(UCB\\) is a one-sided upper confidence bound.

This avoids the undesirable result of having identical but unacceptably high FNRs across all groups.

### **Illustrative example**

| Language group | Observed FNR | Upper confidence bound | Requirement                    |
| -------------- | ------------ | ---------------------- | ------------------------------ |
| Group A        | 1.5%         | 2.8%                   | Not certified                  |
| Group B        | 1.8%         | 2.1%                   | Not certified                  |
| Group C        | 1.0%         | 1.4%                   | Certified against 2% threshold |

These are hypothetical numbers, not actual system results.

The point is that a low observed FNR alone does not demonstrate that the subgroup satisfies the guarantee.

Use simultaneous confidence intervals or multiplicity-adjusted tests across groups.

## **8.4 The fairness impossibility results**

Kleinberg, Mullainathan and Raghavan, and Chouldechova demonstrated important incompatibilities between fairness definitions.

Under unequal group base rates and imperfect prediction, it is generally impossible to simultaneously achieve:

- Calibration within groups.
- Equal false-positive rates.
- Equal false-negative rates.
- Related predictive parity constraints.

The exact incompatibility depends on which conditions are imposed.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://moralai.cs.duke.edu\&sz=32)

moralai.cs.duke.edu+1



This has direct implications for your threshold selection.

A model may be group-calibrated but still have unequal FNRs.

Alternatively, adjusting thresholds by group to reduce FNR differences can compromise calibration.

## **8.5 Which fairness criterion should your system prioritise?**

My proposed hierarchy is:

| Priority | Criterion                              | Reason                                               |
| -------- | -------------------------------------- | ---------------------------------------------------- |
| 1        | Subgroup-specific upper bound on FNR   | Directly addresses missed cases                      |
| 2        | Multicalibration                       | Tests reliability of risk estimates within subgroups |
| 3        | Equalised opportunity                  | Measures disparities in detecting positive cases     |
| 4        | Specificity and false-positive burden  | Prevents excessive burden on particular groups       |
| 5        | Overall calibration and discrimination | Monitors population-level quality                    |

This is a safety-oriented choice, not a claim that the criteria are mutually compatible.

Also assess whether the reference-standard process itself differs across groups. A clinician-adjudicated label can inherit differential measurement errors.

### **Pseudocode**

```
for group in protected_groups:    data_g = validation_data[        validation_data[group_column] == group    ]    fnr = calculate_fnr(data_g)    upper_bound = one_sided_fnr_bound(        false_negatives=fnr.false_negatives,        positive_cases=fnr.positive_cases,        confidence=0.95    )    record_group_metric(        group=group,        fnr=fnr.value,        upper_bound=upper_bound    )    if upper_bound > alpha:        mark_group_as_not_certified()
```

**Recommendation:** Prioritise a maximum acceptable FNR with uncertainty bounds for each sufficiently represented subgroup. Do not use equal FNR as the only fairness criterion.

# **9. Measurement error and the imperfect reference standard**

A clinician assessment is a valuable independent reference, but it should not automatically be assumed to be perfect.

Diagnostic studies often suffer from imperfect reference standards.

Latent class analysis provides one way to investigate this.

## **9.1 Hui–Walter latent class model**

Let:

\\[ D_i\in\\{0,1\\} \\]

represent an unobserved underlying condition.

Suppose there are two imperfect tests:

\\[ T\_{i1},T\_{i2}\in\\{0,1\\} \\]

and two populations:

\\[ g\in\\{1,2\\} \\]

Each population has its own prevalence:

\\[ P(D_i=1\mid G_i=g)=\pi_g \\]

The tests have sensitivity and specificity:

\\[ Se_j=P(T\_{ij}=1\mid D_i=1) \\]

\\[ Sp_j=P(T\_{ij}=0\mid D_i=0) \\]

Assume conditional independence:

\\[ T\_{i1}\perp T\_{i2}\mid D_i \\]

The joint response probability is:

\\[ \boxed{ \begin{aligned} P(T\_{i1},T\_{i2}\mid G_i=g) ={}& \pi_g P(T\_{i1}\mid D_i=1) P(T\_{i2}\mid D_i=1)\\\ &+ (1-\pi_g) P(T\_{i1}\mid D_i=0) P(T\_{i2}\mid D_i=0) \end{aligned} } \\]

The likelihood is the product of these probabilities across all observations.

With two tests and two populations, different prevalences can provide sufficient information to identify the conventional six model parameters under the Hui–Walter assumptions.

## **9.2 Extending the model to multiple instruments**

Your system has several possible measurement sources:

- ASQ.
- C-SSRS.
- PHQ-9.
- GAD-7.
- Independent clinician assessment.

In principle:

\\[ P(\mathbf T_i\mid G_i) = \sum\_{d=0}^{1} P(D_i=d\mid G_i) \prod\_{j=1}^{J} P(T\_{ij}\mid D_i=d) \\]

This is the local-independence latent class likelihood.

The trouble is that several questionnaire instruments are likely to share underlying constructs.

For example, PHQ-9, GAD-7 and some of your new psychological pain and hopelessness questions may have residual dependence even after conditioning on \\(D\\).

Ignoring this can produce badly biased sensitivity and specificity estimates.

The limitations of conditional independence and population-invariant accuracy are well documented.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pubmed.ncbi.nlm.nih.gov\&sz=32)

PubMed+1



## **9.3 Handling the imperfect clinician reference**

Let:

- \\(T\\): screening test.
- \\(R\\): clinician reference.
- \\(D\\): underlying latent condition.
- \\(Se_T,Sp_T\\): test accuracy against \\(D\\).
- \\(Se_R,Sp_R\\): reference accuracy against \\(D\\).
- \\(\pi\\): underlying prevalence.

If \\(T\\) and \\(R\\) are conditionally independent given \\(D\\):

\\[ P(T=1,R=1) = \pi Se_TSe_R + (1-\pi)(1-Sp_T)(1-Sp_R) \\]

And:

\\[ P(R=1) = \pi Se_R+ (1-\pi)(1-Sp_R) \\]

Therefore:

\\[ \boxed{ P(T=1\mid R=1) = \frac{ \pi Se_TSe_R+ (1-\pi)(1-Sp_T)(1-Sp_R) }{ \pi Se_R+ (1-\pi)(1-Sp_R) } } \\]

This demonstrates why treating an imperfect reference as perfectly accurate can distort estimated sensitivity.

The full model should estimate latent prevalence and both tests' sensitivity and specificity jointly, preferably with informative but appropriately uncertain priors.

## **9.4 Estimation and validation**

Use maximum likelihood with EM or Bayesian estimation.

For EM:

**E-step**

Calculate:

\\[ P(D_i=1\mid\mathbf T_i) \\]

**M-step**

Update prevalence, sensitivities and specificities.

Validate through:

- Identification analysis.
- Parametric bootstrap.
- Prior sensitivity analysis.
- Conditional dependence checks.
- Simulation under alternative reference misclassification rates.
- Comparison with the clinician reference as a separate observed endpoint.

A critical limitation: fitting a complex Bayesian model does not solve nonidentifiability.

When the data cannot distinguish between different combinations of prevalence and test accuracy, the posterior may primarily reflect priors.

### **Pseudocode**

```
latent_model = fit_latent_class_model(    tests=[        "ASQ",        "C-SSRS",        "clinician_reference"    ],    population_groups=["site", "recruitment_group"],    conditional_dependence=True)check_identifiability(latent_model)check_local_independence(latent_model)run_prior_sensitivity(latent_model)run_parametric_bootstrap(latent_model)
```

**Recommendation:** Use latent class analysis as a secondary measurement-validation study. Keep the independently adjudicated clinician outcome as the primary observed reference for the operational validation analysis.

# **10. Within-person dynamics for repeat check-ins**

This is where your system could eventually become substantially more informative than a one-time questionnaire.

The objective is to understand changes relative to an individual's historical measurements.

A population-level model asks:

> How does this person compare with other people?

A within-person model asks:

> How does this person's present measurement differ from their own previous measurements?

These are different statistical questions.

## **10.1 Multilevel vector autoregression**

Let the measurement vector be:

\\[ \mathbf z\_{it} = \begin{pmatrix} \text{psychological pain}\\\ \text{hopelessness}\\\ \text{belongingness}\\\ \text{connectedness}\\\ \text{sleep disruption} \end{pmatrix} \\]

where:

- \\(i\\): individual.
- \\(t\\): check-in occasion.

A multilevel VAR(1) model is:

\\[ \boxed{ \mathbf z\_{it} = \boldsymbol\mu_i+ A_i(\mathbf z\_{i,t-1}-\boldsymbol\mu_i) + \boldsymbol\epsilon\_{it} } \\]

with:

\\[ \boldsymbol\epsilon\_{it} \sim N(\mathbf0,\Sigma_i) \\]

Here:

- \\(\boldsymbol\mu_i\\): person's baseline vector.
- \\(A_i\\): matrix of within-person lagged associations.
- \\(\Sigma_i\\): innovation covariance matrix.

For a population model, decompose the baseline:

\\[ \boldsymbol\mu_i= \boldsymbol\mu+B\mathbf w_i+\mathbf u_i \\]

where \\(\mathbf w_i\\) contains between-person covariates and \\(\mathbf u_i\\) represents individual deviations.

## **10.2 Understanding the autoregressive coefficients**

Suppose:

\\[ A= \begin{pmatrix} 0.7 & 0.2\\\ 0.1 & 0.6 \end{pmatrix} \\]

for two illustrative measurements.

The diagonal entries represent temporal persistence.

The off-diagonal entries represent lagged associations between the measurements.

These coefficients do not automatically represent causal effects.

For example, an association between sleep disruption at one check-in and hopelessness at the next does not establish that sleep disruption caused the subsequent change.

## **10.3 Dynamic structural equation models**

Dynamic SEM offers a hierarchical framework for modelling:

- Between-person variation.
- Within-person variation.
- Temporal dependence.
- Measurement error.
- Random slopes and intercepts.

For irregularly spaced check-ins, a continuous-time formulation may be more appropriate.

A continuous-time linear stochastic process is:

\\[ d\mathbf z_i(t) = A_i (\mathbf z_i(t)-\boldsymbol\mu_i)dt + L_i\\,d\mathbf W_i(t) \\]

For interval \\(\Delta t\\):

\\[ \mathbf z_i(t+\Delta t) = \boldsymbol\mu_i+ e^{A_i\Delta t} (\mathbf z_i(t)-\boldsymbol\mu_i) + \boldsymbol\epsilon_i(\Delta t) \\]

This explicitly accommodates different intervals between observations.

For ordinal or binary item responses, use appropriate generalized state-space or dynamic measurement models rather than blindly treating them as normally distributed continuous measurements.

## **10.4 Bayesian online change-point detection**

A separate approach is Bayesian online change-point detection (BOCPD).

The goal is to estimate whether a person's data-generating process has changed.

Define:

\\[ r_t \\]

as the run length: the time since the most recent change point.

Let:

\\[ H(r_t) \\]

be the prior change-point hazard.

The predictive distribution is:

\\[ P(z_t\mid z\_{1:t-1},r\_{t-1}) \\]

The probability of resetting the run length is:

\\[ \begin{aligned} P(r_t=0,z\_{1:t}) = \sum\_{r\_{t-1}} & P(r\_{t-1},z\_{1:t-1})\\\ &\times H(r\_{t-1}+1)\\\ &\times P(z_t\mid r\_{t-1}) \end{aligned} \\]

The probability of growth is:

\\[ \begin{aligned} P(r_t=r\_{t-1}+1,z\_{1:t}) = & P(r\_{t-1},z\_{1:t-1})\\\ &\times[1-H(r\_{t-1}+1)]\\\ &\times P(z_t\mid r\_{t-1}) \end{aligned} \\]

Normalise the probabilities to obtain the posterior run-length distribution.

The model can identify unusually large changes in an individual's observed patterns.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

DOI+1



## **10.5 How to incorporate this into your system**

Maintain two parallel estimates:

**Population-level risk:**

\\[ p\_{\mathrm{population}}= P(Y=1\mid X) \\]

**Within-person change:**

\\[ \Delta\_{it} = \mathbf z\_{it}- \widehat{\boldsymbol\mu}\_i \\]

Use the change detector to flag meaningful deviations from baseline for additional statistical review.

A change-point flag can contribute to escalation only when incorporated into a validated rule.

It must not subtract risk or cancel an existing hard-rule trigger.

### **Validation**

Use:

- Person-level separation between training and validation.
- Temporal evaluation.
- False alerts per person-month.
- Sensitivity to prespecified changes.
- Detection delay.
- Robustness to missing check-ins.
- Stability under irregular observation intervals.

Repeated check-ins are also statistically dependent. Randomly splitting individual check-ins between training and testing would leak personal information and exaggerate predictive performance.

### **Pseudocode**

```
def update_person_state(person, new_checkin):    state = load_previous_person_state(person)    change_probability = bocpd_update(        observations=new_checkin,        previous_state=state    )    within_person_deviation = calculate_deviation(        current=new_checkin,        baseline=state.personal_baseline    )    if change_probability > CHANGE_THRESHOLD:        statistical_flag = True    else:        statistical_flag = False    update_person_history(        person,        new_checkin,        change_probability,        within_person_deviation    )    return statistical_flag
```

**Recommendation:** Build the personal-baseline store and temporal data structure before implementing complex dynamic SEM. A simple, validated change detector can be more useful than an unstable person-specific model built from very few observations.

# **11. Missing data from adaptive routing**

This is an important statistical issue because your questionnaire does not ask every participant every question.

Some items are absent because the deterministic state machine intentionally did not present them.

That is different from a participant refusing to answer a question.

## **11.1 Define the missingness indicator**

Let:

\\[ R\_{ij}= \begin{cases} 1 & \text{if item }j\text{ was observed}\\\ 0 & \text{if item }j\text{ was not observed} \end{cases} \\]

Let:

- \\(Y\_{ij}\\): potential response.
- \\(Y\_{\mathrm{obs}}\\): observed responses.
- \\(Y\_{\mathrm{mis}}\\): missing responses.
- \\(H\_{i,j-1}\\): observed response history before item \\(j\\).
- \\(X_i\\): observed demographic and other predictors.

For adaptive routing, the intended missingness mechanism is:

\\[ P(R\_{ij}\mid Y\_{\mathrm{obs}},Y\_{\mathrm{mis}},X) = P(R\_{ij}\mid H\_{i,j-1},X,\text{routing rules}) \\]

That is, whether an item is shown depends only on recorded information and the deterministic routing policy.

Under this assumption, the missingness mechanism is MAR (Missing At Random).

## **11.2 Why MAR is ignorable for likelihood estimation**

The full likelihood including the missingness process is:

\\[ P(Y\_{\mathrm{obs}},R\mid\psi,\phi) \\]

where:

- \\(\psi\\): response-model parameters.
- \\(\phi\\): missingness-model parameters.

Under MAR and parameter distinctness:

\\[ P(Y\_{\mathrm{obs}},R\mid\psi,\phi) = P(Y\_{\mathrm{obs}}\mid\psi) P(R\mid Y\_{\mathrm{obs}},\phi) \\]

For inference about \\(\psi\\), the second factor can be ignored in likelihood-based estimation.

This is the basis of Rubin's ignorability framework.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://scc.ms.unimelb.edu.au\&sz=32)

Statistical Consulting Centre+1



### **Important qualification**

Ignorable does not mean that you can pretend the item was answered.

An unadministered item has no observed response and should not be assigned an invented response.

For your IRT model, use the likelihood of the administered items:

\\[ L_i(\theta_i) = \prod\_{j:R\_{ij}=1} P(Y\_{ij}\mid\theta_i) \\]

Do not multiply in artificial responses for unadministered questions.

## **11.3 Multiple imputation by chained equations (MICE)**

MICE is appropriate for sporadically missing responses and covariates, not automatically for deterministic skip patterns.

For variable \\(Y_j\\), specify its conditional imputation model:

\\[ P(Y_j\mid Y\_{-j},X,Y_A,Y_B) \\]

Iterate across incomplete variables.

For example:

- Continuous variables: predictive mean matching.
- Binary variables: logistic regression.
- Ordinal items: proportional odds models.
- Categorical variables: multinomial logistic regression.

Use:

\\[ M\geq20 \\]

as an initial number of imputations, increasing it when missing information is substantial. The appropriate number depends on the fraction of missing information and the precision required.

Crucially, include relevant prior responses, routing variables, outcome indicators and auxiliary predictors in the imputation model.

For repeated check-ins, account for participant clustering.

## **11.4 Pattern-mixture sensitivity analysis**

MAR is not always realistic for unanswered questions or participants who abandon the assessment.

For example, participants experiencing greater distress might be more likely to discontinue.

A pattern-mixture model is:

\\[ P(Y\_{\mathrm{mis}}\mid Y\_{\mathrm{obs}},R) \\]

Define a sensitivity parameter \\(\delta\\).

For a binary missing response:

\\[ \operatorname{logit} P(Y\_{\mathrm{mis}}=1\mid H,R=0) = \operatorname{logit} P\_{\mathrm{MAR}}(Y\_{\mathrm{mis}}=1\mid H) +\delta \\]

Here:

- \\(\delta=0\\): MAR assumption.
- \\(\delta>0\\): missing observations are assumed more likely to be positive.
- \\(\delta<0\\): missing observations are assumed less likely to be positive.

Refit the model across a range of plausible \\(\delta\\) values.

Calculate the point at which your conclusions change.

This is a tipping-point analysis.

Pattern-mixture methods are useful because they expose how dependent your findings are on unverifiable MNAR assumptions.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://casrai.org\&sz=32)

CASRAI



### **Validation**

Compare:

1. Complete-case analysis.
2. Likelihood-based estimation.
3. MICE.
4. Pattern-mixture sensitivity analysis.

Also audit every routing path.

### **Pseudocode**

```
for item in questionnaire_items:    if item.not_presented_by_design:        mark_as_structural_missing()        continue    if item.presented_but_unanswered:        mark_as_nonresponse()imputed_datasets = mice(    data,    m=30,    include=["observed_history", "routing_path",             "predictors", "outcomes"],    preserve_ordinal_structure=True)for delta in sensitivity_parameters:    run_pattern_mixture_analysis(        data,        delta=delta    )compare_model_conclusions()
```

**Recommendation:** Separate structural missingness from unanswered questions in your database schema. This distinction should be established before model development.

# **12. Text classification done properly**

Your current free-text rule classifier has:

\\[ Accuracy=0.51 \\]

That is not sufficient evidence for operational use.

Keep it in shadow mode.

Do not use it to reduce a statistical tier or override a deterministic rule.

For a future version, I would use a calibrated transformer with selective classification and conformal prediction.

## **12.1 Four-class transformer**

Suppose the intended text labels are:

\\[ Y\in \\{ C_1,C_2,C_3,C_4 \\} \\]

For example, four ordered concern categories defined in advance by an independent annotation protocol.

A transformer generates logits:

\\[ \mathbf z= (z_1,z_2,z_3,z_4) \\]

Convert them into probabilities:

\\[ P(Y=k\mid X) = \frac{ e^{z_k} }{ \sum\_{j=1}^{4}e^{z_j} } \\]

Do not assume that these probabilities are calibrated.

## **12.2 Temperature scaling**

Guo et al. introduced temperature scaling as a simple neural-network calibration method.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

Proceedings of Machine Learning Research



The calibrated probabilities are:

\\[ \boxed{ P_T(Y=k\mid X) = \frac{ e^{z_k/T} }{ \sum\_{j=1}^{4}e^{z_j/T} } } \\]

where:

\\[ T>0 \\]

Estimate \\(T\\) on a dedicated calibration dataset by minimising negative log-likelihood:

\\[ \hat T= \arg\min\_{T>0} -\sum\_{i=1}^{n} \log P_T(Y=y_i\mid X_i) \\]

Temperature scaling adjusts confidence without changing the model's predicted class.

It does not automatically solve class-specific calibration problems or language-specific miscalibration.

## **12.3 Selective classification and abstention**

Introduce an abstention mechanism.

Let:

\\[ c(X)=\max_k P_T(Y=k\mid X) \\]

Choose confidence threshold \\(\tau\\).

The classifier predicts a class only when:

\\[ c(X)\geq\tau \\]

Otherwise:

\\[ \widehat Y(X)=\text{ABSTAIN} \\]

Define coverage:

\\[ \operatorname{Coverage}(\tau) = P(c(X)\geq\tau) \\]

Define selective risk:

\\[ \boxed{ R\_{\mathrm{sel}}(\tau) = E[ L(Y,\widehat Y) \mid c(X)\geq\tau ] } \\]

where \\(L\\) is the classification loss.

Plot:

\\[ R\_{\mathrm{sel}}(\tau) \quad\text{against}\quad \operatorname{Coverage}(\tau) \\]

This is the risk-coverage curve.

For this application, use an asymmetric loss matrix rather than relying solely on ordinary classification accuracy.

A wrong low-concern classification should carry a substantially larger penalty than an incorrect high-concern classification.

## **12.4 Multiclass conformal prediction**

Define nonconformity score:

\\[ A(X_i,Y_i) = 1-P_T(Y_i\mid X_i) \\]

Calculate the conformal quantile \\(q\\) from an independent calibration sample.

The prediction set is:

\\[ \boxed{ \mathcal C(X) = \left\\{ k: 1-P_T(Y=k\mid X)\leq q \right\\} } \\]

Example:

**Illustrative prediction-set outputs**

Predicted set: \\(\\{C_1\\}\\)

Single class

Predicted set: \\(\\{C_1,C_2\\}\\)

Uncertain

Predicted set: \\(\\{C_3,C_4\\}\\)

Uncertain

Predicted set: \\(\\{C_4\\}\\)

Single class

Illustrative categories; actual class meanings must be defined in the annotation protocol.

If multiple classes remain plausible, return an uncertain result.

Because your labels are ordinal, use a prespecified mapping to the highest plausible safety tier. Never take a prediction set containing a high-concern category and collapse it into a low-concern output.

Use Mondrian conformal calibration when sufficiently supported subgroup-conditional coverage is required.

Remember that ordinary conformal prediction sets have a marginal coverage guarantee, not a guarantee that every individual's correct class will be included.

## **12.5 Training and validation**

You need:

- At least two independent human annotators for a suitable annotation subset.
- An adjudication procedure for disagreements.
- A prespecified annotation manual.
- Participant-level data separation.
- Language-stratified evaluation.
- A separate probability-calibration dataset.
- An independent conformal calibration dataset.
- An external evaluation dataset.

Report:

- Per-class precision and recall.
- Per-class FNR.
- Macro F1.
- Confusion matrix.
- Negative log-likelihood.
- Brier score.
- Expected calibration error.
- Risk-coverage curve.
- Abstention rate.
- Conformal set size.

Watch for text shortcuts, negation, quotations, irony, spelling variation and language mixing.

### **Pseudocode**

```
# Stage 1: trainmodel = train_transformer(    train_text,    train_labels,    stratify_by_language=True)# Stage 2: calibrate probabilitiestemperature = fit_temperature(    model,    calibration_text,    calibration_labels)# Stage 3: conformal calibrationconformalizer = fit_conformal_classifier(    model,    conformal_text,    conformal_labels,    temperature=temperature)# Stage 4: predictionprediction_set = conformalizer.predict_set(new_text)if len(prediction_set) != 1:    result = "UNCERTAIN"else:    result = prediction_set[0]# Statistical text model can only support escalation.
```

**Recommendation:** Keep your existing 0.51-accuracy classifier entirely in shadow mode. Introduce a transformer only after annotation quality, class-specific performance, calibration, privacy controls and independent validation have been established.

# **13. Advanced validation statistics**

Your validation process needs to measure more than AUC.

I would divide it into:

1. Internal validation.
2. Model-selection validation.
3. Independent temporal validation.
4. External validation.
5. Subgroup validation.
6. Prospective operational validation.

## **13.1 Harrell's optimism-corrected bootstrap**

Suppose the apparent performance is:

\\[ \theta\_{\mathrm{app}} \\]

A model typically performs better on its development data than on new observations.

Generate \\(B\\) bootstrap samples.

For each bootstrap sample \\(b\\):

1. Rebuild the entire model.
2. Evaluate performance on the bootstrap sample.
3. Evaluate the same fitted model on the original dataset.

Define:

\\[ \theta\_{b,\mathrm{boot}} \\]

and:

\\[ \theta\_{b,\mathrm{orig}} \\]

Optimism is:

\\[ \widehat O = \frac1B \sum\_{b=1}^{B} \left( \theta\_{b,\mathrm{boot}} - \theta\_{b,\mathrm{orig}} \right) \\]

Then:

\\[ \boxed{ \theta\_{\mathrm{corrected}} = \theta\_{\mathrm{app}}-\widehat O } \\]

Use this for metrics such as:

- AUC.
- Brier score.
- Calibration slope.
- Explained variation.
- Other prespecified performance statistics.

The entire modelling pipeline must be repeated within each bootstrap sample, including feature selection, imputation, regularisation tuning, probability calibration and threshold selection.

Harrell-style bootstrap correction is a central method for internal validation of prediction models.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.bmj.com\&sz=32)

BMJ+2



For final reporting, 500–1,000 bootstrap repetitions are a reasonable computational starting point, with more repetitions if Monte Carlo uncertainty remains substantial.

## **13.2 Nested cross-validation**

Use nested cross-validation when model hyperparameters or feature choices are being optimised.

```

Full dataset
│
├── Outer training fold
│   │
│   ├── Inner training folds
│   ├── Inner validation folds
│   ├── Hyperparameter selection
│   └── Threshold/model selection
│
└── Outer test fold
    │
    └── Evaluate selected pipeline

```

For outer fold \\(k\\):

\\[ \hat f\_{-k} = \operatorname{Train}(D\_{-k}) \\]

Evaluate:

\\[ M_k= M(\hat f\_{-k},D_k) \\]

Aggregate:

\\[ \overline M= \frac1K\sum\_{k=1}^{K}M_k \\]

Use participant-level folds for repeated check-ins.

For evolving deployment data, also use time-based splits. A random split can create an overly optimistic assessment when recruitment conditions, questionnaire versions or temporal trends are shared.

Nested CV helps with model selection optimism but does not replace an independent external validation cohort.

## **13.3 DeLong test for AUC comparison**

Suppose you want to compare:

\\[ AUC_1 \\]

and:

\\[ AUC_2 \\]

on the same participants.

The test statistic is:

\\[ \boxed{ Z= \frac{AUC_1-AUC_2} { \sqrt{ \operatorname{Var}(AUC_1-AUC_2) } } } \\]

The variance is calculated using the covariance between the two correlated ROC curves.

DeLong's method uses generalized U-statistics to estimate the covariance matrix.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pubmed.ncbi.nlm.nih.gov\&sz=32)

PubMed+1



It is appropriate for comparing ordinary correlated ROC AUCs on the same cases.

It does not tell you whether one model has fewer false negatives at your operational threshold.

It also does not establish clinical usefulness.

For competing-risk survival predictions, use an appropriate paired comparison for time-dependent AUC instead.

## **13.4 Net Reclassification Improvement (NRI)**

NRI evaluates whether participants move in the correct prediction direction when a new model is introduced.

For category-based reclassification:

\\[ \boxed{ \begin{aligned} NRI={}& [P(\mathrm{up}\mid Y=1) -P(\mathrm{down}\mid Y=1)]\\\ &+ [P(\mathrm{down}\mid Y=0) -P(\mathrm{up}\mid Y=0)] \end{aligned} } \\]

Here:

- Up: moved into a higher risk category.
- Down: moved into a lower risk category.

For your screening system, use prespecified, meaningful risk categories rather than selecting cutoffs after inspecting the data.

### **NRI limitations**

NRI can appear favourable even when the improvement is not clinically meaningful.

Continuous NRI is especially easy to overinterpret.

It should not replace sensitivity, calibration or decision curve analysis.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pubmed.ncbi.nlm.nih.gov\&sz=32)

PubMed+1



## **13.5 Integrated Discrimination Improvement (IDI)**

IDI evaluates the change in discrimination slope.

Define:

\\[ DS\_{\mathrm{old}} = E[p\_{\mathrm{old}}\mid Y=1] - E[p\_{\mathrm{old}}\mid Y=0] \\]

\\[ DS\_{\mathrm{new}} = E[p\_{\mathrm{new}}\mid Y=1] - E[p\_{\mathrm{new}}\mid Y=0] \\]

Then:

\\[ \boxed{ IDI=DS\_{\mathrm{new}}-DS\_{\mathrm{old}} } \\]

Like NRI, it is supplementary.

A positive IDI is not proof that the model reduces harmful missed cases.

## **13.6 Riley et al. prediction-model sample size**

This is the most important sample-size framework for developing your regression models.

Riley and colleagues proposed that a suitable development sample should satisfy several criteria:

1. Global shrinkage factor at least 0.90.
2. Difference between apparent and adjusted Nagelkerke \\(R^2\\) no more than approximately 0.05.
3. Sufficient precision in the overall outcome risk or model intercept.

[image](https://www.google.com/s2/favicons?domain=https://onlinelibrary.wiley.com\&sz=32)

binary and time-to-event outcomes+1

Let:

- \\(P\\): number of candidate predictor parameters.
- \\(S\\): target global shrinkage.
- \\(R^2\_{CS}\\): anticipated Cox–Snell \\(R^2\\).

The shrinkage-based sample-size component is:

\\[ \boxed{ N\_{\mathrm{shrink}} = \frac{ P }{ (S-1) \log(1-R^2\_{CS}/S) } } \\]

For example, set:

\\[ S=0.90 \\]

You must specify a defensible anticipated \\(R^2\_{CS}\\). Avoid using an overly optimistic AUC or effect estimate from a small preliminary study.

The full Riley calculation also considers the optimism and outcome-proportion precision criteria; use the maximum sample size required across the criteria rather than this equation alone.

### **Why ordinary events-per-variable rules are insufficient**

Consider two different models:

- Model A has 10 linear predictor parameters.
- Model B has 10 variables, including categorical predictors, nonlinear effects and interactions.

They do not have the same parameter count.

You should calculate:

\\[ EPP=\frac{E}{P} \\]

where:

- \\(E\\): number of positive outcomes.
- \\(P\\): candidate predictor parameters.

Riley's results demonstrate why a universal 10-events-per-variable rule is inadequate. Different prediction settings can require substantially different EPP values.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pubmed.ncbi.nlm.nih.gov\&sz=32)

binary and time-to-event outcomes.+1



## **13.7 What your prevalence implies**

You stated that outcome prevalence is approximately 5–10%.

At that prevalence:

| Positive observations needed | Total sample at 5% | Total sample at 10% |
| ---------------------------- | ------------------ | ------------------- |
| 149                          | 2,980              | 1,490               |
| 300                          | 6,000              | 3,000               |
| 500                          | 10,000             | 5,000               |
| 1,000                        | 20,000             | 10,000              |

These are arithmetic illustrations, not the Riley sample-size estimates.

The 149-positive figure corresponds only to the most conservative order-statistic FNR calibration example in Topic 1, not to a sufficient full model-development or validation sample.

Also, keep the sample sizes distinct:

- Model-development sample.
- Threshold-calibration sample.
- Independent FNR-validation sample.
- External-validation sample.
- Outcome B event count.

They serve different purposes.

For outcome B, base the calculations on actual 30-/90-day event rates, censoring, competing events and the number of model parameters.

### **Pseudocode**

```
for bootstrap_id in range(1000):    sample = bootstrap_resample(participants)    fitted = complete_training_pipeline(        sample,        include_imputation=True,        include_tuning=True,        include_calibration=True    )    apparent = evaluate(fitted, sample)    test_performance = evaluate(fitted, original_data)    optimism[bootstrap_id] = (        apparent - test_performance    )corrected_performance = (    apparent_performance    - optimism.mean())
```

**Recommendation:** Make bootstrap validation, nested model selection and the Riley sample-size calculation mandatory before any model is considered for operational use.

# **14. Post-deployment monitoring**

A system that works in development may deteriorate after implementation.

Possible reasons include:

- Different recruitment populations.
- Language distribution changes.
- Questionnaire wording changes.
- Different disclosure behaviour.
- Shifts in clinical adjudication.
- Different follow-up completion rates.
- Changes in the underlying relationship between symptoms and outcomes.

I recommend combining CUSUM, EWMA, distribution-shift detection and sequential statistical testing.

## **14.1 CUSUM for false-negative-rate monitoring**

Suppose the acceptable baseline false-negative probability is:

\\[ q_0 \\]

You want to detect degradation to:

\\[ q_1>q_0 \\]

For each independently adjudicated positive outcome, define:

\\[ X_t= \begin{cases} 1 & \text{model missed the case}\\\ 0 & \text{model detected the case} \end{cases} \\]

Assume initially:

\\[ X_t\sim\operatorname{Bernoulli}(q) \\]

The sequential log-likelihood increment is:

\\[ Z_t= X_t\log\frac{q_1}{q_0} + (1-X_t) \log\frac{1-q_1}{1-q_0} \\]

CUSUM recursion:

\\[ \boxed{ C_t=\max(0,C\_{t-1}+Z_t) } \\]

Trigger a monitoring alarm when:

\\[ C_t>h \\]

where \\(h\\) is calibrated to the desired false-alarm behaviour.

This detects sustained deterioration rather than relying on a single noisy observation.

For your application, positive reference outcomes may arrive with substantial delay. Store the initial prediction and update the monitoring record when adjudication becomes available.

Do not compute this from unlabelled deployment predictions.

## **14.2 EWMA monitoring**

EWMA provides a smoothed estimate that is sensitive to gradual drift.

Let:

\\[ X_t=Y_t-\hat p_t \\]

where \\(Y_t\\) is the adjudicated binary outcome and \\(\hat p_t\\) is the model prediction.

Define:

\\[ \boxed{ Z_t=\lambda X_t+(1-\lambda)Z\_{t-1} } \\]

where:

\\[ 0<\lambda\leq1 \\]

A lower \\(\lambda\\) gives more weight to historical observations.

For independent observations with variance \\(\sigma^2\\), the EWMA variance at time \\(t\\) is:

\\[ \operatorname{Var}(Z_t) = \sigma^2 \frac{\lambda}{2-\lambda} \left[ 1-(1-\lambda)^{2t} \right] \\]

The control limits are:

\\[ UCL_t= \mu_0+ L\sqrt{\operatorname{Var}(Z_t)} \\]

\\[ LCL_t= \mu_0- L\sqrt{\operatorname{Var}(Z_t)} \\]

where \\(L\\) is a prespecified control-limit multiplier.

For calibration, monitor the residual mean:

\\[ E[Y-\hat p(X)] \\]

For a more detailed assessment, monitor calibration slope and calibration-in-the-large on rolling, sufficiently large labelled cohorts.

Because prediction residuals have different variances depending on predicted risk, use an appropriate risk-adjusted variance model rather than treating all observations as identically distributed.

## **14.3 Population Stability Index (PSI)**

PSI measures shifts in the distribution of a variable.

Divide a variable into \\(K\\) bins.

For reference distribution:

\\[ p_k \\]

For current deployment distribution:

\\[ q_k \\]

Calculate:

\\[ \boxed{ PSI= \sum\_{k=1}^{K} (q_k-p_k) \log\frac{q_k}{p_k} } \\]

Use it for:

- Demographic distributions.
- Language composition.
- Model scores.
- Questionnaire completion patterns.
- Predictor distributions.

PSI is a distribution-shift indicator, not proof that predictive performance has deteriorated.

The frequently used 0.1 and 0.25 warning thresholds are heuristics, not universal statistical guarantees.

Use stable reference bins, smoothing for zero-frequency bins, and adequate sample sizes.

Most importantly, distinguish:

\\[ \text{Covariate drift} \neq \text{Concept drift} \neq \text{Calibration drift} \\]

A model can experience changes in predictor distributions while retaining calibration. Conversely, calibration can deteriorate even when overall predictor distributions look stable.

## **14.4 Sequential testing and false-alarm control**

Repeatedly checking the same model creates a multiple-testing problem.

Suppose you perform a test every week at significance level 0.05.

You cannot claim an overall 5% false-alarm probability simply because every individual test uses 0.05.

One simple alpha-spending construction is:

\\[ \delta_t= \frac{\delta}{t(t+1)} \\]

Since:

\\[ \sum\_{t=1}^{\infty} \frac{1}{t(t+1)} =1 \\]

we have:

\\[ \sum\_{t=1}^{\infty}\delta_t=\delta \\]

Use sequentially valid tests at level \\(\delta_t\\) to bound the total probability of at least one false alarm under the relevant null assumptions.

Alternatively, use an anytime-valid e-process or confidence sequence.

For CUSUM, another approach is to calibrate the threshold \\(h\\) through null simulations to achieve a target average run length between false alarms.

For multiple subgroups, allocate the monitoring error budget across the groups or use a prespecified joint monitoring procedure.

### **Pseudocode**

```
def monitor_deployment(record, state):    if record.reference_outcome_available:        false_negative = (            record.reference_positive            and not record.model_escalated        )        state.cusum = update_cusum(            state.cusum,            false_negative        )        state.ewma = update_ewma(            state.ewma,            record.outcome - record.predicted_probability        )    state.psi = calculate_psi(        reference=state.baseline_distribution,        current=record.current_distribution    )    if state.cusum > state.cusum_limit:        flag("FALSE_NEGATIVE_DEGRADATION")    if state.ewma_outside_limits:        flag("CALIBRATION_DRIFT")    if state.psi > state.psi_warning_level:        flag("POPULATION_SHIFT")    return state
```

**Recommendation:** Keep outcome-based monitoring separate from feature-distribution monitoring. A PSI alert should trigger investigation, not automatically imply that the model is unsafe. Conversely, a serious rise in the observed FNR must be investigated even when PSI is unchanged.

# **15. Integrated architecture**

The statistical components should not be one large model. They should be separate services with clearly defined responsibilities.

I recommend the following architecture.

```

                  PARTICIPANT
                       |
                       v
             ADAPTIVE QUESTIONNAIRE
                       |
             Deterministic State Machine
                       |
              Response/Event Logging
                       |
            +----------+----------+
            |                     |
            v                     v
     HARD-RULE ENGINE       STATISTICAL LAYER
            |                     |
            |          +----------+-----------+
            |          |          |           |
            |          v          v           v
            |       OUTCOME A  OUTCOME B   RESEARCH
            |       MODEL      MODEL       MODELS
            |          |          |           |
            |       Bayesian   Survival    IRT / MIRT
            |       Logistic   Cox /       Within-person
            |       Hierarchy  Fine-Gray   dynamics
            |          |          |       Text research
            |          |          |           |
            |          +----------+-----------+
            |                     |
            |              Risk probability
            |                     |
            |              Uncertainty checks
            |                     |
            |              FNR certification
            |                     |
            |              Fairness checks
            |                     |
            |              Statistical tier
            |                     |
            |                 T_stat
            |                     |
            +----------+----------+
                       |
                       v
                T_final = MAX
                (T_hard, T_stat)
                       |
                       v
             SAFETY OUTPUT / REVIEW
                       |
                       v
             INDEPENDENT CLINICIAN
                  ADJUDICATION
                       |
             +---------+----------+
             |                    |
             v                    v
          OUTCOME A             FOLLOW-UP
                               OUTCOME B
             |                    |
             +---------+----------+
                       |
                       v
             VALIDATION DATASET
                       |
             +---------+----------+
             |                    |
             v                    v
          FAIRNESS             MONITORING
          AUDIT                CUSUM/EWMA
                               PSI
                               CALIBRATION

```

## **Architectural restrictions**

I would enforce the following invariants.

**Invariant 1: Hard rules execute immediately.**

The statistical system cannot delay hard-rule evaluation.

**Invariant 2: Statistical predictions are escalation-only.**

\\[ T\_{\mathrm{final}}\geq T\_{\mathrm{hard}} \\]

**Invariant 3: Uncertainty cannot produce a downgrade.**

When a statistical model fails, returns an ambiguous result, or encounters unsupported input, it must not provide a reassuring negative classification.

**Invariant 4: Research models cannot become operational automatically.**

IRT, transformer models, dynamic models and new questionnaire items need independent validation before inclusion in operational decisions.

**Invariant 5: Auditability is mandatory.**

Every assessment should retain:

- Questionnaire version.
- Items presented.
- Items not presented and the reason.
- Responses and timestamps.
- Routing decisions.
- Hard-rule outputs.
- Model and calibration versions.
- Statistical output.
- Final assigned tier.
- Subsequent adjudicated outcomes, where available.

This information is essential for reproducing a prediction and investigating missed cases.

# **16. The five advanced methods I would build first**

You have 14 methodological areas. A small research and engineering team should not implement all 14 simultaneously.

The following is my ranking by expected practical safety value, implementation burden and dependency structure.

**1. Rigorous validation and sample-size design**

First priority

**Topic 13**

Establish the independent endpoints, participant-level data separation, Riley sample-size calculation, bootstrap optimism correction and temporal validation.

Without this, sophisticated models will create false confidence.

**2. Missing-data and routing analysis**

Second priority

**Topic 11**

Make the distinction between structurally unasked items and unanswered questions.

Establish the observed-item likelihood, missingness audit and MNAR sensitivity analysis.

**3. FNR certification using LTT**

Third priority

**Topic 1**

Implement independent positive-class threshold calibration, one-sided binomial confidence bounds and subgroup certification.

This is the most direct statistical contribution to reducing missed cases.

**4. Subgroup safety guarantees**

Fourth priority

**Topic 8**

Introduce subgroup-specific FNR confidence bounds, language-group validation and calibration audits.

A high overall sensitivity must not hide poor performance in a smaller subgroup.

**5. Post-deployment monitoring**

Fifth priority

**Topic 14**

Establish labelled-outcome CUSUM monitoring, calibration EWMA, PSI and a documented escalation process for model degradation.

Safety cannot end when the model passes initial validation.

### **What about the other nine?**

I would approach them in this order:

| Method                              | Implementation stage                                                      |
| ----------------------------------- | ------------------------------------------------------------------------- |
| 7. Decision theory                  | At initial threshold-policy design; do not postpone its cost analysis     |
| 2. Time-to-event                    | Once adequate 30-/90-day follow-up events are available                   |
| 3. Bayesian hierarchical modelling  | After the basic regression model and subgroup data are established        |
| 4. Bayesian meta-analysis           | Alongside the external measurement-validation programme                   |
| 5. IRT and adaptive testing         | After adequate item-level response data and construct validation          |
| 6. Sequential testing               | After psychometric calibration and sequential assumptions are tested      |
| 9. Latent class analysis            | When the imperfection of the reference standard warrants a separate study |
| 10. Within-person dynamics          | Once repeat check-ins provide meaningful longitudinal data                |
| 12. Transformer text classification | Last; retain shadow mode until independently validated                    |

I would specifically avoid spending the first engineering budget on a transformer, complex CAT or sophisticated neural architecture.

The biggest initial safety improvement is likely to come from ensuring that the system does not miss cases, does not mistake missing information for negative information, and does not fail disproportionately across subgroups.

# **17. Python and R statistical library stack**

Here is the technical stack I recommend.

## **A. Core statistics and prediction**

[GitHub - thevkrant/Login-form-using-python-tkinter](https://images.openai.com/static-rsc-4/urfnHK6zfHhc4B3R1e0oqA7y8Vz4MVLbH4OkbEzp4ebiLf4GTPEzcrMq0g_u9dOKD9WtiCsX1xicbi1zCOCmsU7j0U2CpN8O76md71nd7cu1RcWbDdn6SDRiXMKinT5IfvrkoqB5kmNDq66qlVhyACf4H_8owV3q1znxDE3C7JE?purpose=inline)

**Python**

`numpy`, `pandas`, `scipy`, `scikit-learn`

Data handling, statistical computation, regression and preprocessing.

[Module 11 — Python Libraries For Statistics | by A.I Hub | Medium](https://images.openai.com/static-rsc-4/-orn5R0GbGhlfFRuHEOcOEYlaAZlkx8hO5272CdOEMUlj96_8MTcC9FNMlwYuYVWM0IBATbwcq6RaJCGy4dyxkdb1IZ8u9Hp4wBRP1yvEKc4EkRT-YR_SyIoy5_8r4x7qHgxLwNxPWjkBGq2NJLEn65rgoOigPuqjhe4AQiWnII?purpose=inline)

**statsmodels**

Logistic regression, GLMs, GEE, time-series models and statistical inference.

[Documentation](https://www.statsmodels.org/?utm_source=chatgpt.com)

## **B. Survival analysis**

| Library              | Application                                                         |
| -------------------- | ------------------------------------------------------------------- |
| `lifelines`          | Cox PH, survival curves, Nelson–Aalen and Aalen–Johansen estimation |
| `scikit-survival`    | Cox models, time-dependent AUC and Brier score                      |
| `cmprsk` (R)         | Fine–Gray competing-risk regression                                 |
| `riskRegression` (R) | Competing-risk prediction and validation                            |
| `rpy2`               | Access R survival packages from Python                              |

Links: [lifelines](https://lifelines.readthedocs.io/?utm_source=chatgpt.com) · [scikit-survival](https://scikit-survival.readthedocs.io/?utm_source=chatgpt.com) · [cmprsk](https://cran.r-project.org/package=cmprsk?utm_source=chatgpt.com) · [riskRegression](https://cran.r-project.org/package=riskRegression?utm_source=chatgpt.com)

Important: Do not assume Cox PH support automatically means Fine–Gray support.

## **C. Bayesian modelling**

[PyMC Official Logo | NumFOCUS Official Swag Shop](https://images.openai.com/static-rsc-4/tHkEZYQSMvHw3kecOMOT0q8LBqevlzUlHkU-vV_kxoDx6H9hWkZzWb7ttH6P-kO2HghzMueqAQvrd_qdFHLdBvZsdDv9oovr-p1ahwVjIDjW11JI0mlqr9-5wQuG5Kv7GTBNPqvrvKdqfKCBEJ8OW9dC9gKjrdpRXoFMEJXXkUI?purpose=inline)

**PyMC**

Hierarchical models, regularised priors, Bayesian logistic regression and posterior predictive checks.

[Documentation](https://www.pymc.io/?utm_source=chatgpt.com)

[GitHub - pyro-ppl/numpyro: Probabilistic programming with NumPy powered by JAX for autograd and JIT compilation to GPU/TPU/CPU. · GitHub](https://images.openai.com/static-rsc-4/LA-Q-0fOAPrGi5yn3-kh8-ZS3UVzVps7U9CZpNS-GzW6KB4JY5wnlMGBNaNcLcgetabI9v_OhbdWKXqgoyOIzKej7OpZfQoJmwTvFnS6LWF_LPBU2QfJp61rZCoqBNJfOZ4XryZ1-2iD6sphpTrTrFYG0S7p04jYm8tgaOYBCdM?purpose=inline)

**NumPyro**

Efficient Bayesian computation using JAX.

[Documentation](https://num.pyro.ai/?utm_source=chatgpt.com)

**ArviZ**

Posterior diagnostics, convergence assessment and Bayesian visualisation.

[Documentation](https://python.arviz.org/?utm_source=chatgpt.com)

## **D. Conformal prediction**

| Library                   | Application                                                          |
| ------------------------- | -------------------------------------------------------------------- |
| `MAPIE`                   | Conformal prediction and prediction sets                             |
| `crepes`                  | Conformal predictors and predictive uncertainty                      |
| `scipy.stats`             | Exact binomial and beta calculations                                 |
| Custom LTT implementation | Prespecified false-negative-rate testing and multiplicity correction |

Links: [MAPIE](https://mapie.readthedocs.io/?utm_source=chatgpt.com) · [crepes](https://crepes.readthedocs.io/?utm_source=chatgpt.com)

My preference is to implement the LTT and one-sided binomial certification procedure explicitly, test it against simulations, and use general conformal libraries for the associated prediction-set functionality.

A library's ordinary conformal coverage result should not be mistaken for your specific FNR guarantee.

## **E. Item response theory**

| Library                    | Application                                              |
| -------------------------- | -------------------------------------------------------- |
| `mirt` (R)                 | Unidimensional and multidimensional IRT, bifactor models |
| `girth` (Python)           | IRT estimation                                           |
| `catR` (R)                 | Computerized adaptive testing                            |
| `TAM` (R)                  | Psychometric and item-response models                    |
| Mixed-integer optimisation | Safety-constrained shadow-test construction              |

Links: [mirt](https://cran.r-project.org/package=mirt?utm_source=chatgpt.com) · [catR](https://cran.r-project.org/package=catR?utm_source=chatgpt.com) · [TAM](https://cran.r-project.org/package=TAM?utm_source=chatgpt.com)

I would use `mirt` for the serious bifactor research and integrate it with Python through `rpy2` if the rest of your system remains Python-based.

## **F. Meta-analysis and validation**

| Library            | Application                                                   |
| ------------------ | ------------------------------------------------------------- |
| `mada` (R)         | Bivariate diagnostic accuracy meta-analysis                   |
| `metafor` (R)      | General meta-analysis                                         |
| `pROC` (R)         | ROC analysis and DeLong testing                               |
| `rms` (R)          | Harrell-style modelling, bootstrap validation and calibration |
| `pmsampsize` (R)   | Riley sample-size calculations                                |
| `rmda` / `dcurves` | Decision curve analysis                                       |

Links: [mada](https://cran.r-project.org/package=mada?utm_source=chatgpt.com) · [rms](https://cran.r-project.org/package=rms?utm_source=chatgpt.com) · [pmsampsize](https://cran.r-project.org/package=pmsampsize?utm_source=chatgpt.com) · [dcurves](https://cran.r-project.org/package=dcurves?utm_source=chatgpt.com)

## **G. Missing data and longitudinal modelling**

| Library                       | Application                              |
| ----------------------------- | ---------------------------------------- |
| `mice` (R)                    | Multiple imputation by chained equations |
| `statsmodels.imputation.mice` | Python MICE implementation               |
| `statsmodels`                 | VAR and related time-series models       |
| PyMC / NumPyro                | Bayesian multilevel dynamic models       |
| Custom BOCPD implementation   | Online run-length inference              |

## **H. Natural language processing and monitoring**

| Library        | Application                                 |
| -------------- | ------------------------------------------- |
| `transformers` | Transformer architectures                   |
| `torch`        | Model training                              |
| `netcal`       | Probability calibration                     |
| `fairlearn`    | Group fairness assessment                   |
| `river`        | Online machine learning and drift detection |
| `alibi-detect` | Data and concept drift detection            |
| `evidently`    | Monitoring and drift reports                |

Links: [Transformers](https://huggingface.co/docs/transformers?utm_source=chatgpt.com) · [netcal](https://github.com/EFS-OpenSource/calibration-framework?utm_source=chatgpt.com) · [Fairlearn](https://fairlearn.org/?utm_source=chatgpt.com) · [River](https://riverml.xyz/?utm_source=chatgpt.com) · [Evidently](https://docs.evidentlyai.com/?utm_source=chatgpt.com)

These are implementation tools, not guarantees that a statistical method has been applied correctly. Verify current package capabilities and version-specific documentation before selecting a deployment dependency.

# **18. My final research recommendations**

There are five methodological decisions I would lock before proceeding with implementation.

**First: Make outcome A the primary initial statistical validation target.**

Establish its independent adjudication protocol and precise definition. Do not assume that a PHQ-9 or ASQ validation automatically establishes the performance of your combined system.

**Second: Treat outcome B as a separate time-to-event research programme.**

Use 30-/90-day follow-up, censoring analysis and competing-risk modelling. Do not train a 90-day prediction model before you have enough actual events and reliable outcome ascertainment.

**Third: Make false-negative certification an explicit acceptance criterion.**

Your development process should not finish with a statement that the system achieves 95% or 98% sensitivity.

It should state the threshold, the positive calibration sample size, the independent validation results, the confidence level and the subgroup-specific evidence.

**Fourth: Keep new questionnaire items scientifically separate from established instruments.**

Burdensomeness, belongingness, hopelessness, entrapment, psychological pain and connectedness are candidate measurements. Their contributions need to be demonstrated through construct validity, incremental predictive value, measurement invariance and independent validation.

**Fifth: Treat the model as a continuously audited component, not a finished product.**

Changes in questionnaire wording, routing logic, language coverage, population composition or endpoint ascertainment can affect its performance.

The statistical validation must be repeated whenever a material change occurs.

## **One particularly important sample-size conclusion**

Your proposed 2% FNR target at 95% confidence already imposes a significant data requirement.

Even the extremely conservative minimum-order-statistic procedure requires 149 independent positive calibration cases. A separate independent validation exercise is needed to establish the performance claim.

At 5–10% prevalence, that initial calibration count corresponds to approximately 1,490–2,980 total participants.

That is before allowing for subgroup guarantees, model development, separate external validation, outcome B follow-up and attrition.

**I would therefore make the acquisition of independently adjudicated positive cases—not increasing model complexity—the primary research and data-collection priority.**

That is likely to produce more defensible safety improvements than introducing a larger machine-learning architecture prematurely.

*Selected foundational references*

1. Angelopoulos et al. (2024), *Conformal Risk Control*.
2. Angelopoulos et al. (2022), *Learn-then-Test: Calibrating Predictive Algorithms to Achieve Risk Control*.
3. Reitsma et al., bivariate random-effects meta-analysis of diagnostic accuracy.
4. Fine and Gray (1999), *A Proportional Hazards Model for the Subdistribution of a Competing Risk*.
5. Riley et al. (2019), *Minimum Sample Size for Developing a Multivariable Prediction Model: Part II*.
6. Hebert-Johnson et al. (2018), *Multicalibration: Calibration for the (Computationally-Identifiable) Masses*.
7. DeLong et al. (1988), *Comparing the Areas Under Two or More Correlated ROC Curves*.
8. Guo et al. (2017), *On Calibration of Modern Neural Networks*.

The central research principle is that the system should be able to demonstrate, with independent data and quantified uncertainty, not merely that it predicts risk, but that it has a defensible and continuously monitored limit on missed cases.
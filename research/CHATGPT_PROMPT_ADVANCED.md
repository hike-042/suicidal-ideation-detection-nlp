You reviewed my suicide-risk screening check-in earlier and gave a solid foundation plan: sensitivity at a fixed specificity, calibration, decision curves, Buderer sample size, COSMIN, ridge logistic regression, and safety-constrained adaptive testing. I accept all of it.

Now go one level deeper: give me the ADVANCED statistical and machine-learning layer, with full equations. Assume a PhD-level reader. Use plain-text or LaTeX equations, define every symbol, and say when each method is appropriate and when it fails.

System recap: an adaptive web questionnaire for adults. Validated instruments: PHQ-9, GAD-7, ASQ (4 items + acuity), C-SSRS screener. New items not yet validated: burdensomeness, belongingness, psychological pain 0-10, hopelessness 0-10, entrapment, connectedness, bad-sleep nights 0-7, access to means, substances today. A deterministic hard-rule safety engine sets a tier; the statistical layer may only escalate it: T_final = max(T_hard, T_stat). Outcomes: (A) current safety concern by independent clinician; (B) suicidal behaviour within 30 or 90 days. Prevalence 5 to 10%. Free-text rule classifier has 0.51 accuracy (shadow only).

Give me, for each topic: the model, its equations, its estimation method, its validation, and a short pseudocode.

1. Distribution-free guarantees on missed cases. Conformal prediction and conformal risk control (Angelopoulos et al.) to choose a threshold with a finite-sample guarantee that the false-negative rate is at most alpha (for example 0.02) at confidence 1 - delta. Also Learn-then-Test. Cover exchangeability, Mondrian (group-conditional) conformal for subgroups, and what happens under distribution shift (weighted conformal).
2. Time-to-event prediction for outcome B. Cox proportional hazards, Fine-Gray subdistribution hazards for competing risks (death from other causes, loss to follow-up), time-dependent AUC(t) and Brier(t), and IPCW. Include the likelihood equations.
3. Bayesian hierarchical models. A multilevel logistic model with partial pooling across subgroups (sex, age band, language) so small subgroups borrow strength. Priors (for example regularised horseshoe for many predictors), posterior predictive checks, and how to turn posterior uncertainty into an escalate-only decision (for example escalate if P(risk > t) > 0.1, not just the posterior mean).
4. Using the literature correctly. Bayesian meta-analytic priors: how to turn published sensitivity/specificity (for example the ASQ 0.969/0.876 and the PHQ-9 0.85/0.85) into informative priors for our own model's coefficients, with a bivariate random-effects meta-analysis (Reitsma model) and prior-data conflict checks.
5. Item response theory and adaptive testing done properly. Graded response model, multidimensional IRT (bifactor: general distress + specific suicide factor), EAP/MAP theta estimation, Fisher vs Kullback-Leibler item selection, exposure control (Sympson-Hetter), and a safety-constrained CAT written as a constrained optimisation (shadow-test approach, van der Linden) where mandatory safety items are hard constraints.
6. Sequential decisions inside one session. Sequential probability ratio test (Wald SPRT) or Bayesian sequential testing to decide when to stop asking, with error bounds alpha and beta, and how to combine this with the hard-rule engine.
7. Decision theory. The expected-utility threshold p_t = C_FP / (C_FP + C_FN), net benefit, expected value of perfect and sample information (EVPI, EVSI) to decide whether more research data is worth collecting, and a cost matrix that encodes "a missed case is 50 to 100 times worse than a false alarm".
8. Fairness with guarantees. Multicalibration and multiaccuracy (Hebert-Johnson et al.), equalised false-negative rates across groups, and the impossibility results (Kleinberg; Chouldechova). Which fairness criterion fits a screening tool, and why.
9. Measurement error and the imperfect reference standard. Latent class analysis when there is no gold standard (Hui-Walter), and correcting sensitivity estimates for an imperfect reference.
10. Within-person dynamics for repeat check-ins. EMA-style models: multilevel vector autoregression, dynamic structural equation models, and change-point detection (for example Bayesian online change-point detection) to flag escalation across a person's own check-ins.
11. Missing data from adaptive routing. Missing at random by design: why routing-missingness is ignorable for likelihood-based estimation, multiple imputation by chained equations for the other missingness, and pattern-mixture sensitivity analysis.
12. Text model done right. Calibrated transformer classifier with temperature scaling, selective classification with an abstain option (risk-coverage curves), and conformal prediction sets for the four classes so the model outputs "uncertain" instead of a wrong low-risk label.
13. Validation statistics. Optimism-corrected bootstrap (Harrell), nested cross-validation, the DeLong test for AUC comparison, NRI and IDI (and their criticisms), and the Riley et al. sample-size criteria for prediction models (shrinkage at least 0.9, an events-per-parameter equivalent).
14. Monitoring. CUSUM and EWMA control charts on false-negative rates and calibration, Population Stability Index, and the sequential testing that controls false alarms in post-deployment monitoring.

End with:
(a) one integrated architecture diagram in text showing where each model sits relative to the hard-rule engine;
(b) a ranked list: which 5 of these give the biggest real safety gain for a small team, and in what order to build them;
(c) a Python library list (for example lifelines, scikit-survival, PyMC or NumPyro, mapie or crepes, girth or mirt via rpy2, statsmodels).

Don't give clinical advice about individuals.

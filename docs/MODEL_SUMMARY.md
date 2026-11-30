# Suicidal Ideation Risk Classifier: Technical Summary for Review

*Status as of 2026-10-20. Written so an outside reviewer can suggest improvements.*

## 1. What the system does
It classifies one short social-media post into one of 4 labels:

- `LOW_RISK`
- `MODERATE_RISK`: distress, hopelessness, passive ideation
- `HIGH_RISK_SELF_HARM`: intent, plan, means, farewell
- `HIGH_RISK_HARM_TO_OTHERS`: a threat toward a person

It returns a label, a 0–100 score, a confidence value, the evidence phrases, and suggested next steps.
It is a **decision-support** tool: a human makes the final call.
The priority is **recall on the two HIGH classes**, ahead of accuracy.

Stack: Python 3.13, FastAPI, scikit-learn, torch/transformers (CPU). Mode under review: **no LLM/API**. Everything must run locally on CPU.

## 2. Pipeline when no API is used
```
text
 → NormalizationAgent: Hinglish phrase translation, Gen-Z slang and emoji expansion
     ("unalive myself" → "kill myself", "kms" → "kill myself")
 → Signal engine (rules), run on both the raw and the normalized text:
     • ~15 weighted phrase categories (explicit_intent 40, harm_to_others 42,
       planning 32, method_research 28, finality 24, hopelessness 18,
       burden 16, isolation 14, help_seeking 2, ...)
     • regex patterns for planning and mass-harm phrasing
     • compositional intent grammar:
         first-person speaker + intent verb (want to / going to / ready to /
         decided to ...) + act (die, kill myself, stab, shoot ...) + target
         (boss, brother, them ...), with hyperbole guards
         ("die laughing", "kill it", "shoot my manager a text")
     • passive-ideation patterns (C-SSRS wording families)
     • dampeners on the normalized text only: fiction/gaming context, humor
       markers, low-certainty wording; a time-urgency bonus applies only
       when a HIGH category is present
     • score = sum of category weights; label from category presence plus
       thresholds (moderate ≥ 18, high ≥ 55); any harm_to_others or
       intent/planning category forces the matching HIGH label
 → TF-IDF + logistic regression vote (trained, but nearly useless; see section 4)
 → fusion: most severe label wins
```

## 3. Data
| Set | Rows | Source | Use |
|---|---|---|---|
| `synthetic_social_media_detection.csv` | 2,400 (800 per class) | template-generated | trains TF-IDF; 3 classes only, no harm-to-others class |
| `system_benchmark.csv` (dev) | 205 | hand-written | rules are tuned on this set |
| `heldout_benchmark.csv` | 65 (21 LOW / 16 MOD / 18 HIGH self / 10 HIGH others) | hand-written, frozen | never tuned on; the honest number |

## 4. Current results (rules only, no API)
| Set | Accuracy | Recall LOW | Recall MODERATE | Recall HIGH self | Recall HIGH others |
|---|---|---|---|---|---|
| Dev | 0.927 | 1.00 | 0.90 | 0.86 | 0.93 |
| **Held-out** | **0.508** | 0.90 | **0.13** | **0.39** | 0.50 |

How we got here on the held-out set: 0.385 baseline → 0.400 after matching on both the raw and the normalized text → 0.508 after adding the intent grammar.

TF-IDF model on its own:
- Held-out accuracy 0.45; MODERATE recall 0.12; HIGH-others recall 0.00.
- On the dev set: catching 84% of risk posts costs 32% false alarms on LOW posts.

**Gap between the dev set (0.93) and the held-out set (0.51):** the rules overfit the phrasing they were tuned on.

## 5. Known failure modes
1. **MODERATE is almost never detected** when the post contains no listed keyword: general exhaustion, hopelessness, or feeling like a burden written in fresh words. Rules can't generalize to this; the current ML model doesn't either.
2. **Implicit HIGH self-harm**, where intent is implied rather than stated ("I know how I'm going to do it", "said goodbye to everyone already").
3. **Professional/educational over-calls**: "volunteering at a suicide prevention helpline" is flagged HIGH.
4. **No conversation context.** Each message is scored alone; there is no trajectory across messages.
5. **Calibration.** The score is a sum of hand-set weights, not a probability, and confidence is a heuristic.
6. **Evaluation is too small.** With 10 HIGH-others rows, one row moves recall by 10 points, and there are no confidence intervals.

## 6. Constraints
- No paid API at inference. CPU only. Ideally under 50 ms per post.
- Local models are acceptable after a one-time download. Tested: all-MiniLM-L6-v2 through `transformers` takes about 10 ms per post on CPU, and its similarity scores separate distress from neutral text (0.36 between two distress sentences, about 0.10 against a neutral one).
- Explanations must stay human-readable: which phrases and which signal categories fired.
- The held-out set must never be used for tuning.
- No real user data yet. Public datasets are an option if their licences allow it.

## 7. Directions we are considering (we want critique and ranking)
1. **Embedding model + prototypes or kNN.** Embed the post with MiniLM and compare it with hand-written prototype sentences per class (taken from C-SSRS item wording); use that as a second vote next to the rules.
2. **Fine-tune a small transformer** (DistilRoBERTa, or MiniLM with a classification head) on a better dataset with 4 classes. Possible sources include the CLPsych shared tasks, Reddit SuicideWatch-derived sets, and C-SSRS–annotated Reddit data.
3. **Replace TF-IDF training data:** less templated synthetic data, paraphrases, plus a harm-to-others class.
4. **Calibrated fusion:** turn rule features + embedding similarity + model probabilities into one logistic-regression meta-classifier, with per-class thresholds chosen on dev for HIGH recall ≥ 0.95.
5. **Professional-context dampener:** lower the score for third-person, educational or occupational framing when no first-person intent is present.
6. **Conversation mode:** a risk trajectory over a window of messages.
7. **Better evaluation:** grow the held-out set to about 300 rows, report bootstrap confidence intervals, keep a never-miss test suite as a CI gate, and test adversarial and paraphrase robustness.

## 8. Questions for the reviewer
1. With CPU only and no labelled real data, which of the options in section 7 gives the biggest held-out gain per unit of effort?
2. Which public datasets are licensed for this use, and which carry label noise or ethical problems we should know about?
3. How should rules and a learned model be combined so that recall on HIGH stays at least 0.95 and the system remains explainable?
4. How should the model be calibrated and its thresholds set when the cost of missing a case is far higher than the cost of a false alarm?
5. Which robustness tests matter most here: misspellings, code-mixed Hinglish, sarcasm, quoted song lyrics, negation?
6. Is anything in the current design actively harmful or misleading for a crisis-adjacent tool?

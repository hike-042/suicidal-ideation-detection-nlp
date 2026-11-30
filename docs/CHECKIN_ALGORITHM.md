# Check-in Agent: Algorithm

Code: `app/agents/checkin.py` (state machine), `app/agents/checkin_plan.py` (fusion, plan, reflection).
API: `POST /api/v1/checkin/next {answers}`. Page: `/checkin`. Tests: `tests/test_checkin.py`.

## Design principles

1. **Stateless and private.** The client holds the answers and resends them every turn. The server
   stores nothing and logs nothing; only an aggregate risk-level counter is incremented at the end.
2. **Local and deterministic.** No LLM, no network calls. The same answers always give the same
   questions and result, so every decision can be tested and audited.
3. **Structured screening covers what text misses.** The text engine misses about half of risky posts
   on the held-out set. Validated instruments ask directly: PHQ-9, GAD-7 and the C-SSRS screener.
4. **Safety-max fusion.** Every source votes a tier and the highest wins. A denial can never lower a
   tier that another source raised.
5. **The self-harm question is never skipped.** PHQ-9 item 9 is always asked.
6. **Crisis stops the interview.** Once imminent risk is confirmed, the agent stops asking and shows help.

## 1. Agent turn

```
turn(raw_answers):
    a <- validate(raw_answers)          # unknown ids, out-of-range options, oversize text -> 422
    step <- next_step(a)
    if step: return {done: false, step, progress(a)}
    return {done: true, result: assess(a)}

next_step(a):
    if crisis_confirmed(a): return NONE
    for step in ordered_plan(a):
        if step.id not in a and step.ask_if(a): return step
    return NONE

crisis_confirmed(a):
    asq5 (thoughts of killing yourself right now)
    or ssrs4 (intent) or ssrs5 (plan + intent) or ssrs6_recent (attempt or preparation in the past 3 months)
    or safe_now in {No, Not sure} or harm2 (target, method or intent to hurt someone else)
```

## 2. Adaptive ordering (safety-first preemption)

```
ordered_plan(a):
    if text_label(a) is HIGH or phq9 > 0 or harm1:            # strong signal
        return OPENING, SAFETY, LIFE, MOOD, WORRY, CLOSING
    if any_ideation_signal(a) or harm_gate(a):                # moderate signal: build rapport first
        return OPENING, LIFE, SAFETY, MOOD, WORRY, CLOSING
    return OPENING, LIFE, MOOD, SAFETY, WORRY, CLOSING
```

Answered steps are skipped, so a re-ordered plan always continues from where the person is.

## 3. Branching (`ask_if` gates)

| Block | Gate |
|---|---|
| Life follow-ups (sleep, home safety, work, money, loss, substances, health) | The matching life area was chosen |
| PHQ-9 items 1, 2, 9 | Always |
| PHQ-9 items 3 to 8 | PHQ-2 is 2 or more (Levis 2020; see docs/ADAPTIVE_REPORT.md), or any ideation signal |
| GAD-7 items 3 to 7 | GAD-2 is 3 or more |
| ASQ 1 to 4 (NIMH, exact wording) | **Always, for everyone.** Not gated by PHQ-2, GAD-2 or any score |
| ASQ 5 (acuity: "right now?") | Any ASQ 1 to 4 is yes. Yes means crisis |
| C-SSRS 1 | As C-SSRS 2, but skipped once ASQ 1 is answered (same construct) |
| C-SSRS 2, 6 | `any_ideation_signal` = PHQ-9 item 9 > 0, or any ASQ 1 to 4 is yes, or text is MODERATE or higher, or heavy substance use |
| C-SSRS 3, 4, 5 | C-SSRS 2 is yes (the Columbia skip rule) |
| C-SSRS 6, past 3 months | C-SSRS 6 is yes |
| Safe right now? | C-SSRS 1 or 2 is yes |
| Harm to others 1 | Always (universal; gating on Anger or text missed honest people with a plan in the simulated cohort) |
| Harm to others 2 | Harm 1 is yes |

The C-SSRS gate is deliberately wide, because missing someone at risk is the costlier error.

## 4. Fusion

```
votes <- []
text tier (engine on all free text)                     -> vote
crisis_confirmed (self)                                 -> HIGH_SELF
harm2                                                   -> HIGH_OTHERS ; harm1 -> MODERATE
ssrs1-3 or asq1-3 (current thoughts)                    -> MODERATE
asq4 (past attempt)                                     -> MODERATE (and offers the safety plan)
phq9 > 0                                                -> MODERATE
PHQ-9 complete and 20 or more                           -> MODERATE
level <- max(votes) (LOW if none) ; harm2 forces HIGH_OTHERS
urgency <- now    if level is HIGH
           today  if ssrs2 or ssrs3 or asq3, or PHQ-9 item 9 = "nearly every day" (about 10x one-year attempt risk, Simon 2013)
           soon   if MODERATE, or PHQ-9 15 or more, or GAD-7 15 or more
           routine otherwise
```

Severity bands are the published cut-offs: PHQ-9 at 4, 9, 14 and 19; GAD-7 at 4, 9 and 14.
An incomplete instrument is reported as a short-screen result, not a total.

## 5. Plan ranking

Each card in `CARDS` is `(id, title, relevance(answers, scores, safety), why(answers), steps)`.

```
plan <- sort cards by relevance, descending ; keep relevance > 0 ; take the top 5
crisis_now = 100 when urgency is now   (always first)
safety_plan = 90 when there is any ideation
home_safety = 80 when home is not always safe
everything else is scored from the answers: life areas, item scores and stated preferences
if nothing qualifies: return one "keep doing what's working" card
```

The cards are crisis contact, the Stanley-Brown safety plan, home safety, anger, professional help,
reaching out, sleep (CBT-I basics), behavioural activation, calming and grounding, self-compassion,
grief, pressure, substances, basic needs and being heard.

## 6. Reflection

The result says back what the person told the agent: their life areas, a low-mood or worry pattern,
isolation, ideation (acknowledged without judgement), strengths and what they look forward to. Their
own words are quoted only if the engine rates that text LOW. It always ends with validation and hope.

## 7. Proven invariants

`tests/test_checkin_invariants.py` drives 1,500 random sessions per run (fixed seed). Answers are weighted toward
realistic responses, so crisis, non-crisis ideation and calm paths are all covered. Each session is checked for:

| ID | Invariant |
|---|---|
| I1 | Every session terminates |
| I2 | Unless a crisis ended it, PHQ-9 item 9 and all four ASQ items were asked |
| I3 | Any ideation signal means the safety block (and ASQ acuity) was asked |
| I4 | A confirmed crisis always gives a HIGH tier with urgency "now" |
| I5 | Monotonicity: flipping any safety answer to "yes", or raising item 9, never lowers the tier or urgency |
| I6 | A HIGH free-text signal is never reported as LOW |
| I7 | Every result carries a plan and crisis resources |

## Known limits

- Screening aid, not a diagnosis. Instruments are validated in clinical populations, not for
  anonymous web self-report.
- The free-text signal inherits the rules engine's limits (`docs/KNOWN_RISKS.md` R3).
- Helpline numbers are hard-coded and must be re-verified before each deployment.
- C-SSRS: check the Columbia Lighthouse Project's terms before any commercial use.

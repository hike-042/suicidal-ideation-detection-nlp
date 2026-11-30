# Report design spec (from ChatGPT, 2026-11-30)

Source: ChatGPT (Think) answer to [CHATGPT_PROMPT_REPORT.md](CHATGPT_PROMPT_REPORT.md), conversation
https://chatgpt.com/c/6b0d0af8-13f0-83ee-9451-c430aed66c1b (about 67,000 characters). This file is a faithful
condensed summary of the decisions we build from, not a verbatim copy. Claims marked (verify) were not checked.

## Core principle
A personal understanding-and-action report, not a questionnaire printout. The person should finish able to answer:
what has been happening, what seems to contribute, what is helping, what to do next and who can help, what to tell
a doctor. "The report must make the person feel understood, not evaluated."

Keep four things separate: clinical information (what answers establish), personal interpretation (patterns),
recommendations, and safety decisions (protocol, never a chart or score). Severity and urgency are independent.

## Three views from one data model
1. Personal report (default). 2. One-page summary for a professional (scores, items, item 9 shown separately,
ASQ/C-SSRS status, safe-now, harm screening, urgency + reasons, concerns, strengths, limitations; no diagnosis).
3. Optional "what I want someone to understand" page for a trusted person: never includes suicide answers, attempts,
substance details, verbatim free text. Sharing is the person's explicit choice.

Never first: a big score, a red suicide warning, every answer, a wall of helplines. Exception: immediate danger puts
safety instructions first and the normal report becomes secondary.

## Personal report order
1 note about the check-in, 2 your next step, 3 what you have been experiencing, 4 what feels heaviest,
5 emotional health snapshot, 6 patterns within symptoms, 7 what is helping, 8 what may need attention,
9 action plan (today / this week / this month), 10 what to say to someone, 11 next check-in, 12 support resources.

## Visual vocabulary
- Palette: ink #24313A, paper #F7F7F3, blue #376A91 (symptoms, information), teal #397E75 (strengths, support),
  amber #B77925 (attention), muted red #B64E4E (urgent action only), grey #87939A, pale blue #E8F0F5.
  Never red for scores; never colour alone; WCAG AA.
- Scores: two compact horizontal band scales with marker; no gauges/speedometers. Short screen shown as such,
  never a manufactured total.
- Symptom frequency bars grouped by instrument, human labels; item 9 visible in the professional summary,
  not as a decorative chart.
- Exploratory clusters (not validated subscales): mood and self-view (1, 2, 6), sleep/energy/appetite (3, 4, 5),
  concentration and movement (7, 8); item 9 kept separate.
- Replace the bubble diagram with a ranked "what feels heaviest" list and a pressures vs available-support view.
  Do not subtract pressures from strengths; counts describe selections only.
- Support network by type (someone to listen, professional, emergency); support gap = wanted minus available.
- Weekly plan, printable 7-day small-steps tracker (max 3 personalised steps, "missing a day is not failure"),
  doctor conversation script, wallet-sized support card (Tele-MANAS 14416, emergency 112).
- Progress over time: separate PHQ-9 and GAD-7 lines, never one combined score.

## Text
Grade-6, second person, short, grounded; reuse the person's own words selectively. No toxic positivity
("you are stronger than you think"). Severity templates per PHQ-9 band (minimal to severe) and urgency templates
(routine, soon, today, now) are in the conversation; used nearly verbatim in app/agents/report_model.py.
Explain scores: "A score summarises your answers... It does not confirm a diagnosis... A lower score does not mean
your problems are not real."

## Action layer
One priority action. Today: 1-2 steps; this week: 2-3; this month: continuity. Each step tagged on your own / with
someone / with a professional. Separate "what you can do" from "what this service can do" (summary, safety-plan
builder, crisis resources, re-check date, download), and never promise monitoring or contact the service cannot do.
Never recommend what the person said is unavailable or unsafe (family talk when home is unsafe; a trusted person
when they have no one). Safety bypasses ranking.

## Safety presentation
Do not label the person low/medium/high risk (NICE NG225 advises against risk categories). A positive ASQ needs a
brief safety assessment by a trained professional (NIMH); a web screen cannot replace it and must say it is a
screening and support tool. Omit method details, harm narratives and verbatim disclosures from shared copies.

## Metrics
Show: PHQ-9/GAD-7 totals (Kroenke 2001; Spitzer 2006), count of symptoms on more than half the days, highest
symptoms, life-area count, support types, unmet support needs. Experimental: clusters. Never show: depression %,
resilience %, suicide probability, recovery %. Change: PHQ-9 MCID about 5 (Lowe 2004); MDC95 about 6 points
(BMJ 2026 IPD meta-analysis, verify). Do not apply the PHQ-9 threshold to GAD-7.

## Re-check
Minimal/routine 2-4 weeks; mild/moderate about 2 weeks with professional support; moderately severe/severe: prompt
professional assessment, do not rely on a re-check; positive safety screen: safety pathway; immediate: no waiting.

## PDF layout (A4, 15 mm margins)
P1 My experience (next step, what you shared, what feels heaviest, something worth remembering).
P2 Health snapshot (scales, frequency, patterns). P3 Life and support (pressures, supports, gaps, what I want others
to understand). P4 Action plan (priority, today/week/month, 7-day tracker). P5 Next chapter (doctor script, next
check-in, what to notice, resources, cut-out card). P6 optional clinical appendix (professional copy only).

## Build phases
Phase 1: personal vs professional report, priority action, redesigned scales and frequency, pressures/support map,
doctor card, safety presentation, five-page PDF. Phase 2: weekly plan, tracker, gap map, difficult-day card,
functioning questions, sharing options, previous-PDF import. Phase 3: progress charts, reliable change, multilingual.

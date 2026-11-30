# Prompt: design the best possible personal report for a mental-health check-in

You are a team of four experts working together: a clinical psychologist experienced in measurement-based care and safety planning, a data-visualisation designer (in the tradition of Tufte, Few and the Financial Times visual vocabulary), a health-literacy and plain-language writer, and a UX researcher who has tested patient-facing reports.

## Context

We built a free, private, web-based guided check-in for adults in distress, mainly in India but usable anywhere. One question at a time it asks:

- an opening free-text question ("What's been weighing on you lately?")
- life areas that feel heavy (sleep, energy, loneliness, relationships, family, work or study, money, loss or grief, health, alcohol or drugs, anger), with short follow-ups (sleep quality, someone to talk to, home safety, basic needs, when a loss happened)
- PHQ-9 (mood; item 9 is always asked) and GAD-7 (worry), adaptively: PHQ-2 and GAD-2 first, full scales when positive
- universal ASQ suicide-risk screening, the C-SSRS screener when there is any signal, a "are you safe right now" question, and harm-to-others questions
- strengths that helped before, something they look forward to, and what support they want

Nothing is stored. At the end the person gets a results page and can download a PDF. A deterministic safety layer decides urgency (routine, soon, today, now); crisis answers end the interview and show crisis lines immediately (Tele-MANAS 14416, emergency 112).

The current report contains: a reflection in second person built from their answers, 3-5 highlight bullets, two band gauges (PHQ-9 0-27 and GAD-7 0-21 with a marker), a horizontal frequency bar per item ("not at all" to "nearly every day"), a simple diagram of "what weighs on you" vs "what helps you" around a central "You", 5 ranked plan cards (title, why, numbered steps), and crisis resources. Feedback: it is "not up to the mark". It feels like a form printout, not something that helps a person in pain understand themselves and know exactly what to do next.

## What we need from you

Design the best possible report: both the on-screen results page and a 3-6 page A4 PDF the person keeps or brings to a doctor. Be concrete enough that an engineer can build it with HTML/CSS/SVG and reportlab, with no external chart libraries.

1. **Report architecture.** The exact section order and why, for three readers: (a) the person, possibly in distress and with low energy, (b) a clinician or counsellor who receives it, (c) a family member the person chooses to show it to. Should there be a one-page "summary for my doctor" page? A separate "for me" page? What goes first, and what must never be first?
2. **Visual vocabulary.** For each piece of data (total scores, bands, item frequencies, life areas, strengths, safety level, urgency, support), the best chart or diagram type, what to avoid, and precise design rules (colour use for severity without alarm, accessible palettes, labelling, white space, typography sizes for print). Suggest at least 8 distinct visuals, including some out-of-the-box ones (for example symptom clusters such as sleep/energy/appetite vs mood/self-worth vs concentration, a "pressure vs protection" balance, a personal weekly plan calendar, a 7-day small-steps tracker the person fills in on paper, a "what to say to the doctor" script card, a wallet-sized crisis card to cut out).
3. **Text.** Plain-language templates for every section at around a grade-6 reading level, warm but not saccharine, in second person, with variants by severity (minimal, mild, moderate, moderately severe, severe; and urgency routine/soon/today/now). Give exact template sentences with placeholders. Include what to say about scores so they are not mistaken for a diagnosis.
4. **Action layer: "what you can do" vs "what we can do".** Structure the plan so the person sees clearly: things to do today, this week and this month; things to do alone vs with someone; and what the service itself offers (for example re-check in 2 weeks, safety plan builder, helplines, a summary to share). How should steps be chosen and ordered from the answers (life areas, scores, support, strengths, wants)? Give a decision table.
5. **Safety presentation.** How to present suicide-risk and harm-to-others findings in a report the person may print or show to others: what to include, what wording, where to place crisis resources, what to omit for privacy, and how urgency changes the whole layout.
6. **Personal metrics.** Beyond PHQ-9/GAD-7 totals, which derived metrics are meaningful and safe to show (for example the share of symptoms on more than half the days, cluster scores, a "protective factors" count, a support-gap indicator, a functioning estimate). For each: formula, how to visualise it, and when not to show it. Cite the evidence behind any metric (PHQ-9 and GAD-7 severity bands, minimal clinically important difference, etc.).
7. **Re-check and progress.** How the report should set up the next check-in (the date, what change would be meaningful, using the PHQ-9 reliable change index), and a design for a "progress over time" chart if the person brings back earlier PDFs.
8. **Out-of-the-box ideas.** At least 10 creative but responsible ideas that would make a person say "this actually understood me and I know what to do next". Rank them by impact and effort.
9. **Anti-patterns.** What makes reports like this harmful or useless (for example red alarm colours everywhere, leading with the suicide item, jargon, fake precision, too many charts, toxic positivity).
10. **Final spec.** End with a compact build spec: page-by-page layout for the PDF (with the approximate size of each element), section-by-section layout for the web page, a colour and type system, and a JSON data schema the backend should send to render everything.

Be specific, practical and evidence-aware. Where you are unsure, say so instead of guessing.

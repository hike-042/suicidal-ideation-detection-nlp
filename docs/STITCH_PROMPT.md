# Stitch Prompt — Risk Signal Console

Paste **Part A** into Stitch as the design system (DESIGN.md), then generate each screen in **Part B** one at a time.
Every field named in Part B exists in the real `/api` responses, so generated screens can be wired to the backend without renaming.

---

## Part A — Design System

# Design System: Risk Signal Console

## 1. Visual Theme & Atmosphere
A calm, clinical-but-humane decision-support console for moderators and counsellors who read distressing text all day. The interface must lower the reader's heart rate, not raise it. Think a quiet hospital records room with good daylight: neutral surfaces, generous line-height, one steady accent, and risk shown with precision rather than alarm.

- Density 6 — "Daily App Balanced", leaning toward working-console density on the review screens.
- Variance 4 — offset two-column layouts, never chaotic. Content is serious; layout should feel deliberate, not artsy.
- Motion 3 — "Static Restrained". Motion only confirms state changes (result arrives, row is reviewed). No perpetual loops, no pulsing on high-risk items: pulsing red on a self-harm post reads as panic and is banned.

The product is decision support, not diagnosis. Every result screen carries a quiet, always-visible line: "Automated screening. A trained person makes the final call."

## 2. Color Palette & Roles
Neutral base (Zinc), one accent, and four muted semantic risk tones. Risk tones are used only for risk, never for decoration.

- **Paper** (#FAFAF9) — app background
- **Surface** (#FFFFFF) — panels, result sheet
- **Ink** (#18181B) — primary text
- **Graphite** (#52525B) — secondary text, labels
- **Mist** (#A1A1AA) — metadata, timestamps, disabled
- **Hairline** (#E4E4E7) — 1px dividers and panel borders
- **Teal Accent** (#0F766E) — the only accent: primary button, focus ring, active nav, links
- **Risk Low** (#4D7C0F on #F7FEE7) — LOW_RISK chip text on tint
- **Risk Moderate** (#B45309 on #FFFBEB) — MODERATE_RISK
- **Risk High Self** (#B91C1C on #FEF2F2) — HIGH_RISK_SELF_HARM
- **Risk High Others** (#9F1239 on #FFF1F2) — HIGH_RISK_HARM_TO_OTHERS
- Dark mode: background #18181B, surface #27272A, ink #F4F4F5, hairline #3F3F46; risk tints become 12% opacity of the text color.

Never pure black. No gradients. No purple. No glows. Risk is always conveyed by text label + color together, never color alone.

## 3. Typography Rules
- **Display / headings:** Geist, 600 weight, tracking -0.01em. H1 clamp(1.5rem, 2.5vw, 2rem). Hierarchy by weight and color, not size.
- **Body:** Geist 400, 1rem, line-height 1.6, max 65ch. The analysed post text is shown at 1.0625rem with 1.7 line-height so it is easy to read carefully.
- **Mono:** Geist Mono — scores, confidence, timestamps, analysis IDs, counts. All numbers in tables are mono and right-aligned.
- Banned: Inter, any serif, all-caps body text, text over images.

## 4. Component Stylings
- **Buttons:** 8px radius, 44px min height. Primary = Teal fill, white text. Secondary = 1px Hairline outline. Active state translates 1px down. No glow, no gradient.
- **Risk chip:** pill, tint background + semantic text color, label in words ("High risk · self-harm"), never just an icon.
- **Score meter:** a thin horizontal 0–100 bar on Hairline track, filled in the risk tone, with the number in mono beside it. Confidence shown as a second, lighter bar labelled "Confidence".
- **Panels:** Surface fill, 1px Hairline border, 12px radius, no shadow. Elevation is not used to signal importance; order and position are.
- **Inputs:** label above, helper below, error in Risk High Self text below the field. Textarea min 6 rows, character counter in mono bottom-right.
- **Highlighted evidence:** matched phrases inside the post are underlined with a 2px risk-tone underline (not a background highlight) and are keyboard-focusable to reveal which signal category matched.
- **Loaders:** skeleton blocks matching the result layout. No spinners.
- **Empty states:** one sentence of guidance + one example the user can click to load.
- **Crisis resource card:** always first in the help column for HIGH results; shows name, number in mono large enough to dial from, and hours.

## 5. Layout Principles
- Max width 1280px, 24px gutters (16px on mobile).
- Analyse screen: asymmetric 7/5 grid. Left = input then the post with evidence highlights. Right = verdict, signals, actions.
- Below 768px everything is one column, verdict first, then evidence, then input collapsed.
- `min-height: 100dvh`, never `100vh`.
- No three-equal-card rows. Use lists with dividers.

## 6. Motion & Interaction
- Result reveal: verdict fades in and rises 8px over 200ms; sections follow with 40ms stagger. Nothing else animates.
- Respect `prefers-reduced-motion`: no movement at all.
- Only `transform` and `opacity` animate.

## 7. Accessibility
WCAG 2.2 AA. Contrast ≥ 4.5:1 for all text including chips. Full keyboard path: textarea → Analyse → verdict → evidence phrases → feedback buttons. Verdict region is an `aria-live="polite"` region. Focus ring 2px Teal with 2px offset.

## 8. Anti-Patterns (Banned)
No emojis. No Inter. No pure black. No neon or glow. No gradients or gradient text. No pulsing or shaking on high-risk results. No stock photos of sad people, no hands-on-face imagery, no rain on windows. No hero marketing section — this is a tool; the first screen is the tool. No "Elevate", "Seamless", "Unleash", "AI-powered". No fake stats. No generic names ("John Doe", "Acme"). No color-only meaning.

---

## Part B — Screens

Generate each as its own Stitch screen using Part A.

### Screen 1 — Analyse (home, `/`)
A single-page working console titled "Risk Signal Console" with a slim top bar: product name left; nav right: Analyse (active), Review queue, Insights; a mode toggle "Rules only / Rules + LLM".

Left column (7/12):
- Textarea labelled "Post or message text", helper "Paste one post. Nothing is stored unless you submit feedback.", mono counter "0 / 5000".
- Row: primary button "Analyse", secondary "Batch (up to 10)", and three clickable example chips: "Venting after a bad exam", "Saying goodbye to friends", "Threat toward a coworker".
- After analysis: "What we read" panel showing the original text with matched phrases underlined in risk tone. Under it a collapsible "Normalised as" line showing slang fixes (e.g. "unalive → dead"), each fix as a small mono pair.

Right column (5/12):
- Verdict panel: risk chip (e.g. "Moderate risk"), risk score meter 0–100 with mono value, confidence bar, one-line reasoning, and footer line "Automated screening. A trained person makes the final call."
- "Signals" list: each row = category name ("Burden / worthlessness"), severity word, weight in mono, matched phrase in quotes. Dividers, no cards.
- "Pattern checks" as a compact two-column list of yes/no items: hopelessness, social isolation, self-blame, finality language, help-seeking, emotional dysregulation.
- "Suggested response" panel: immediate action, response tone, follow-up window.
- "Support resources" list. For HIGH results the first item is a crisis line card: "Tele-MANAS · 14416 · 24×7" and "KIRAN · 1800-599-0019 · 24×7".
- Feedback row: "Is this right?" with buttons "Correct" and "Wrong label…" which opens a select of the four labels plus optional comment.
- Meta strip in mono, Mist color: tier used, processing ms, analysis ID (truncated, copyable).

Show the screen in its filled state with a MODERATE result, plus a skeleton-loading variant and an empty variant.

### Screen 2 — High-risk result state
Same layout as Screen 1, with a HIGH_RISK_SELF_HARM result. Differences: the crisis resource card moves to the top of the right column above the verdict; verdict chip reads "High risk · self-harm"; a calm full-width notice under the top bar in Risk High Self tint: "This post shows signs of immediate risk. Follow your escalation protocol." with one button "Send to review queue". No red backgrounds on large areas, no animation.

### Screen 3 — Review queue (`/dashboard`, reviewer)
Table-first screen for a human reviewer. Filters bar: risk level, status (Pending / Reviewed / Escalated / Dismissed), date range. Table columns: time (mono), risk chip, score (mono, right-aligned), first 80 chars of the post (plain text), tier, status. Selecting a row opens a right-side drawer with the full post, evidence highlights, signals, and three actions: "Mark reviewed", "Escalate", "Dismiss", plus a note field. A header strip shows counts by status in mono. Requires a reviewer key — show the locked state too: "Reviewer access required" with an API key field.

### Screen 4 — Insights (`/dashboard`, admin)
Model quality page. Top row (asymmetric, not three equal cards): left large panel "Recall by class" as a horizontal bar chart for the four labels on the held-out set; right narrow column of mono stats: total analyses, feedback count, corrections pending retrain, last retrain time. Below: 4×4 confusion matrix (predicted vs actual) with counts in mono and cell shading in the neutral scale only. Below that: "Most corrected labels" list (from → to, count). Note in Graphite: "Held-out numbers are the honest ones. Dev-set numbers are tuned and will look better."

### Screen 5 — Mobile Analyse (390px)
Single column: top bar collapses to name + menu. Order: textarea, Analyse button, verdict panel, crisis card (if HIGH), evidence, signals, suggested response, resources, feedback. All tap targets ≥ 44px.

---

## API contract (for wiring the generated HTML)

`POST /api/analyze` body `{ "text": str, "use_ml_fallback": bool }` → key fields:

| UI element | Response field |
|---|---|
| Risk chip | `classification.risk_level` (`LOW_RISK` · `MODERATE_RISK` · `HIGH_RISK_SELF_HARM` · `HIGH_RISK_HARM_TO_OTHERS`) |
| Score meter | `classification.risk_score` (0–100) |
| Confidence bar | `classification.confidence` (0–1) |
| Reasoning | `classification.reasoning` |
| Evidence underline | `explanation.key_phrases`, `system_signals.signals_detected[].matches` |
| Signals list | `system_signals.signals_detected[]` → `category`, `severity`, `weight`, `matches` |
| Pattern checks | `explanation.linguistic_patterns` |
| Normalised as | `normalization.fixes[]` → `original`, `replacement` |
| Suggested response | `recommendations.immediate_action`, `.recommended_response_tone`, `.follow_up` |
| Resources | `recommendations.resources[]` → `name`, `contact`, `description` |
| Meta strip | `tier_used`, `processing_time_ms`, `analysis_id` |

`POST /api/analyze/batch` `{ "texts": [str ≤10], "use_ml_fallback": bool }` → `results[]` of the above.
`POST /api/feedback` `{ analysis_id, correct_label, predicted_label, text, user_comment }`.
`GET /api/stats`, `GET /api/feedback/stats`, `GET /api/retrain/status` for Insights.

All user-supplied text must be rendered with `textContent`, never `innerHTML`.

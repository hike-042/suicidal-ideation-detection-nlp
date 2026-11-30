"""
Clinician-facing screening summary in standard terminology, for the "summary for a professional"
PDF. Pure function of the answers; nothing here changes the safety decision (that stays in
checkin_plan.safety()).

Sources for categories and wording:
  - PHQ-9 scoring and diagnostic algorithm: Kroenke, Spitzer & Williams 2001; PHQ instruction manual
    (major depressive syndrome: >= 5 items >= "more than half the days", one of items 1-2, item 9
    counts if present at all; other depressive syndrome: 2-4 items incl. item 1 or 2)
  - GAD-7: Spitzer et al. 2006 (>= 10 as the screening cut-point)
  - ASQ result categories and next steps: NIMH ASQ toolkit (negative / non-acute positive / acute positive;
    brief suicide safety assessment after a non-acute positive)
  - C-SSRS screener ideation levels 1-5 and behaviour item (Posner et al. 2011, screen version)
"""

from __future__ import annotations

from app.agents.checkin import GAD, PHQ, Answers, _areas, crisis_confirmed, text_label

PHQ_DOMAINS = ("Anhedonia", "Depressed mood / hopelessness", "Sleep disturbance", "Fatigue / loss of energy",
               "Appetite change", "Worthlessness / guilt", "Impaired concentration", "Psychomotor change",
               "Thoughts of death or self-harm")
GAD_DOMAINS = ("Nervousness / anxiety", "Uncontrollable worry", "Excessive worry", "Difficulty relaxing",
               "Restlessness", "Irritability", "Apprehension / dread")
FREQ = ("Not at all (0)", "Several days (1)", "More than half the days (2)", "Nearly every day (3)")
STRESSORS = {
    "Sleep": ("Sleep disturbance", "sleep"), "Work or study": ("Occupational / academic stress", "pressure"),
    "Money": ("Financial strain", "needs"), "Family": ("Family conflict or strain", "home_safe"),
    "Relationships": ("Interpersonal / relationship difficulty", "home_safe"), "Loss or grief": ("Bereavement", "loss_when"),
    "Alcohol or drugs": ("Change in substance use", "substance"), "Health": ("Physical or mental health condition", "health"),
    "Loneliness": ("Social isolation / loneliness", None), "Anger": ("Anger / irritability", None),
    "Energy": ("Low energy", None), "Self-worth": ("Low self-esteem", None),
}
FOLLOW_LABEL = {"sleep": "sleep", "pressure": "main stressor", "needs": "basic needs met", "home_safe": "home feels safe",
                "loss_when": "loss", "substance": "use increased", "health": "condition"}
DISPOSITION = {
    "now": "Emergency: immediate in-person evaluation. The check-in's crisis response was triggered.",
    "today": "Same-day mental-health evaluation recommended.",
    "soon": "Prompt outpatient assessment (within days).",
    "routine": "Routine follow-up; rescreen in 2-4 weeks or sooner if symptoms worsen.",
}


def _yes(a: Answers, k: str) -> bool:
    return a.get(k) == 1


def _yn(a: Answers, k: str) -> str:
    return "not asked" if k not in a else ("Yes" if a[k] == 1 else "No")


def phq_algorithm(a: Answers) -> str:
    if not all(k in a for k in PHQ):
        return "Not applicable: PHQ-2 negative, full PHQ-9 not administered."
    count = sum(1 for k in PHQ[:8] if a[k] >= 2) + (1 if a["phq9"] >= 1 else 0)
    cardinal = a["phq1"] >= 2 or a["phq2"] >= 2
    if cardinal and count >= 5:
        return f"Criteria met for major depressive syndrome ({count}/9 symptoms at threshold, cardinal symptom present)."
    if cardinal and count >= 2:
        return f"Criteria met for other depressive syndrome ({count}/9 symptoms at threshold)."
    return f"Algorithm criteria not met ({count}/9 symptoms at threshold" + ("" if cardinal else ", no cardinal symptom") + ")."


def asq_result(a: Answers) -> str:
    if not all(k in a for k in ("asq1", "asq2", "asq3", "asq4")):
        return "Incomplete (interview ended by crisis response before all items)."
    if not any(_yes(a, k) for k in ("asq1", "asq2", "asq3", "asq4")):
        return "Negative screen (no to items 1-4)."
    if _yes(a, "asq5"):
        return "Acute positive screen (yes to item 5, current thoughts of suicide)."
    if "asq5" in a:
        return "Non-acute positive screen (yes to at least one of items 1-4, no to item 5)."
    return "Positive screen; acuity item not answered."


def cssrs_ideation(a: Answers) -> str:
    if _yes(a, "ssrs5"):
        return "Level 5: active ideation with specific plan and intent."
    if _yes(a, "ssrs4"):
        return "Level 4: active ideation with some intent to act, without specific plan."
    if _yes(a, "ssrs3"):
        return "Level 3: active ideation with any method (not plan), without intent."
    if _yes(a, "ssrs2"):
        return "Level 2: non-specific active suicidal thoughts."
    if _yes(a, "ssrs1") or _yes(a, "asq1"):
        return "Level 1: wish to be dead (passive ideation)."
    if "ssrs2" in a:
        return "No suicidal ideation endorsed (past month)."
    return "Screener not administered (no ideation signal on ASQ, PHQ-9 item 9 or free text)."


def cssrs_behaviour(a: Answers) -> str:
    if _yes(a, "ssrs6_recent"):
        return "Suicidal behaviour (attempt, interrupted/aborted or preparatory) within the past 3 months."
    if _yes(a, "ssrs6"):
        return "Lifetime suicidal behaviour endorsed; not within the past 3 months."
    if "ssrs6" in a:
        return "No suicidal behaviour endorsed."
    return "Not administered."


def cssrs_triage(a: Answers) -> str:
    if _yes(a, "ssrs4") or _yes(a, "ssrs5") or _yes(a, "ssrs6_recent"):
        return "High (Columbia screener triage): items 4, 5 or recent behaviour endorsed."
    if _yes(a, "ssrs3") or _yes(a, "ssrs6"):
        return "Moderate (Columbia screener triage): method or lifetime behaviour endorsed."
    if _yes(a, "ssrs1") or _yes(a, "ssrs2") or _yes(a, "asq1"):  # C-SSRS item 1 is skipped when ASQ item 1 answers it
        return "Low (Columbia screener triage): ideation without method, intent or plan."
    return "Not applicable."


def stressors(a: Answers) -> list[str]:
    out = []
    for area in _areas(a):
        term, follow = STRESSORS.get(area, (area, None))
        detail = f" ({FOLLOW_LABEL[follow]}: {a[follow].lower()})" if follow and follow in a else ""
        out.append(term + detail)
    return out


def protective(a: Answers) -> list[str]:
    out = []
    if a.get("support"):
        out.append(f"Perceived social support: {a['support'].lower()}")
    strengths = [s for s in (a.get("strengths") or []) if s != "I'm not sure"]
    if strengths:
        out.append("Coping resources: " + ", ".join(s.lower() for s in strengths))
    fwd = (a.get("forward") or "").strip()
    out.append("Future orientation: " + ("reports something to look forward to" if fwd else "none reported"))
    if a.get("wants"):
        out.append("Help-seeking preference: " + ", ".join(w[0].lower() + w[1:] for w in a["wants"]))
    return out


def discrepancies(a: Answers) -> list[str]:
    """Inconsistent answers across instruments: often the most useful thing for a clinician to follow up."""
    out = []
    asq_neg = all(a.get(k) == 0 for k in ("asq1", "asq2", "asq3", "asq4"))
    if a.get("phq9", 0) >= 1 and asq_neg and not _yes(a, "ssrs2"):
        out.append("PHQ-9 item 9 endorsed, but ASQ items 1-4 and C-SSRS item 2 denied: clarify passive thoughts of "
                   "death versus self-harm versus suicidal ideation.")
    if text_label(a) != "LOW_RISK" and asq_neg:
        out.append("Risk language in free text, but ASQ items 1-4 denied.")
    if (_yes(a, "ssrs6") or _yes(a, "ssrs6_recent")) and a.get("asq4") == 0:
        out.append("C-SSRS behaviour item endorsed, but ASQ item 4 (past attempt) denied.")
    if a.get("safe_now") in ("No", "I'm not sure") and not any(_yes(a, k) for k in ("asq3", "asq5", "ssrs2")):
        out.append("Reports not feeling safe now without endorsing current suicidal thoughts.")
    return out


def recommended_actions(a: Answers, sc: dict, sf: dict) -> list[str]:
    acts = []
    if discrepancies(a):
        acts.append("Ask directly about the inconsistent answers listed under risk screening.")
    asq = asq_result(a)
    if sf["urgency"] == "now" or asq.startswith("Acute"):
        acts.append("Full mental-health evaluation; the person should not be left alone (NIMH ASQ pathway).")
    elif asq.startswith("Non-acute") or asq.startswith("Positive"):
        acts.append("Brief suicide safety assessment (NIMH BSSA) to determine whether a full evaluation is needed.")
    if _yes(a, "asq4") or _yes(a, "ssrs6"):
        acts.append("Explore history and lethality of past suicidal behaviour.")
    if sc["phq9"]["complete"] and sc["phq9"]["score"] >= 10:
        acts.append("Clinical interview for a depressive disorder; consider measurement-based follow-up with PHQ-9.")
    if sc["gad7"]["complete"] and sc["gad7"]["score"] >= 10:
        acts.append("Assess for an anxiety disorder (GAD-7 at or above 10).")
    if a.get("substance") in ("A little", "A lot"):
        acts.append("Screen alcohol and drug use (e.g. AUDIT, ASSIST).")
    if a.get("home_safe") in ("Not always", "No"):
        acts.append("Assess safety at home, including intimate-partner or family violence.")
    if _yes(a, "harm1"):
        acts.append("Violence risk assessment (thoughts of harming others endorsed).")
    if a.get("needs") == "No":
        acts.append("Social-work referral for unmet basic needs.")
    if not acts:
        acts.append("No specific clinical action indicated by the screen; offer routine follow-up.")
    return acts


def build(a: Answers, sc: dict, sf: dict) -> dict:
    def items(keys, domains):
        return [{"item": i + 1, "domain": d, "response": None if k not in a else FREQ[a[k]]}
                for i, (k, d) in enumerate(zip(keys, domains))]
    tl = text_label(a)
    return {
        "presenting": stressors(a),
        "phq9": {"total": sc["phq9"]["score"] if sc["phq9"]["complete"] else None, "band": sc["phq9"]["band"],
                 "items": items(PHQ, PHQ_DOMAINS), "algorithm": phq_algorithm(a),
                 "item9": "not asked" if "phq9" not in a else FREQ[a["phq9"]]},
        "gad7": {"total": sc["gad7"]["score"] if sc["gad7"]["complete"] else None, "band": sc["gad7"]["band"],
                 "items": items(GAD, GAD_DOMAINS),
                 "cutoff": None if not sc["gad7"]["complete"] else
                 ("At or above screening cut-point of 10." if sc["gad7"]["score"] >= 10 else "Below screening cut-point of 10.")},
        "risk": [
            ("ASQ (NIMH)", asq_result(a)),
            ("Lifetime suicide attempt (ASQ 4)", _yn(a, "asq4")),
            ("C-SSRS screener: ideation", cssrs_ideation(a)),
            ("C-SSRS screener: behaviour", cssrs_behaviour(a)),
            ("C-SSRS screener: triage", cssrs_triage(a)),
            ("PHQ-9 item 9", "not asked" if "phq9" not in a else FREQ[a["phq9"]]),
            ("Current safety (self-report)", a.get("safe_now") or "not asked"),
            ("Violent ideation, past month", _yn(a, "harm1")),
            ("Violent ideation with target, plan or intent", _yn(a, "harm2")),
            ("Risk language in free text", {"LOW_RISK": "None detected", "MODERATE_RISK": "Moderate-risk language",
                                            "HIGH_RISK_SELF_HARM": "High-risk self-harm language",
                                            "HIGH_RISK_HARM_TO_OTHERS": "High-risk language about harming others"}[tl]),
            ("Interview ended by crisis response", "Yes" if crisis_confirmed(a) else "No"),
        ],
        "discrepancies": discrepancies(a),
        "protective": protective(a),
        "disposition": DISPOSITION[sf["urgency"]],
        "disposition_reasons": sf["reasons"],
        "actions": recommended_actions(a, sc, sf),
        "limitations": ("Self-report screening completed online without a clinician. Instruments are screens, not "
                        "diagnostic interviews; results do not establish a diagnosis or constitute a completed "
                        "suicide-risk assessment. Free-text classification is rule-based and escalate-only."),
    }

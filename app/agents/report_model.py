"""
Canonical report model: one verified data structure rendered by both the web results page and the
PDF. Design spec: research/REPORT_DESIGN_SPEC.md (ChatGPT round, 2026-11-30).

Rules carried from the spec:
  - severity (PHQ/GAD bands) and urgency (safety disposition) are computed and worded independently
  - one priority action; today 1-2 steps, this week 2-3, this month continuity; each tagged by who
  - never recommend what the person said is unavailable or unsafe
  - no risk labels shown to the person; no manufactured totals from incomplete scales
  - the professional summary is a separate view, generated only when the person asks for it
"""

from __future__ import annotations

from datetime import date, timedelta

from app.agents.checkin import PHQ, GAD, Answers, _areas, _label_for, LOW
from app.agents.checkin_plan import FREQ_WORDS, _GAD_SHORT, _PHQ_SHORT

ALONE, WITH, PRO = "On your own", "With someone", "With a professional"

# card id -> (today step, this-week step, this-month step, who for today)
HORIZONS: dict[str, tuple[str, str, str, str]] = {
    "crisis_now": ("Call Tele-MANAS on 14416 or emergency 112 now, or go to the nearest emergency department.",
                   "Keep a person you trust close, and keep a crisis line saved in your phone.",
                   "Stay in contact with a mental-health professional about what happened.", PRO),
    "safety_plan": ("Write down three warning signs that tell you a hard moment is starting.",
                    "Fill in the rest of your safety plan and share it with one person you trust.",
                    "Review your safety plan with a counsellor or doctor.", ALONE),
    "home_safety": ("Think of one safe person or place you could go to, and keep your phone charged.",
                    "Talk confidentially with a counsellor, or call 181 (Women Helpline, India).",
                    "Make a longer-term plan for safety with a support service.", ALONE),
    "anger": ("When anger rises, step away for twenty minutes and breathe out slowly.",
              "Notice what usually comes just before the anger, and write it down.",
              "Talk to a counsellor about what sits underneath the anger.", ALONE),
    "professional": ("Call Tele-MANAS (14416, free, 24/7) or book a visit with a doctor or counsellor.",
                     "Book a conversation with a doctor or counsellor, and take this report with you.",
                     "Go back for a follow-up and say what has and hasn't helped.", PRO),
    "reach_out": ("Send one short message to someone: \"I've been having a rough time. Could we talk this week?\"",
                  "Spend some time with someone, even if you don't talk about how you feel.",
                  "Look for a peer support group, online or near you.", WITH),
    "sleep": ("Pick one wake-up time and keep it tomorrow, even after a bad night.",
              "No caffeine after early afternoon, and keep screens out of bed.",
              "If sleep is still poor after a few weeks, ask a doctor about it.", ALONE),
    "activation": ("Choose one tiny thing for tomorrow, five to ten minutes: a short walk, a shower, a song.",
                   "Add one more small activity every few days, whether or not you feel like it.",
                   "Look back at which small things lifted your mood, even a little.", ALONE),
    "calm": ("Try slow breathing: in for 4, hold for 4, out for 6. Five rounds.",
             "Set a 15-minute worry time each day and save worries for it.",
             "If worry keeps getting in the way, ask a counsellor about anxiety support.", ALONE),
    "self_worth": ("Write down one thing you did today that took effort, however small.",
                   "When a harsh thought comes, ask what you would say to a friend.",
                   "Notice how often 'always' and 'never' show up in your thoughts.", ALONE),
    "grief": ("Give the grief a little time today: a photo, a memory, a letter.",
              "Keep basic routines like meals and sleep, even loosely.",
              "If it feels just as heavy months from now, a grief counsellor can help.", ALONE),
    "pressure": ("Write every task down, then circle only the next one.",
                 "Tell one person (a manager, teacher or mentor) that you're struggling.",
                 "Look at what can be dropped, delayed or shared.", WITH),
    "substances": ("Have an alcohol-free day today, and keep none at home if you can.",
                   "Notice which days you drink or use more, and what happens just before.",
                   "Talk to Tele-MANAS (14416) or a de-addiction service about cutting down.", ALONE),
    "needs": ("Write down the most urgent practical need: food, rent or a bill.",
              "Contact a welfare office, NGO or community kitchen near you.",
              "Ask a social worker or counsellor what support you can get.", WITH),
    "heard": ("Write a few lines tonight about how today felt.",
              "Check in with yourself again in a week.",
              "Notice what has changed, and what hasn't.", ALONE),
}

SEVERITY_TEXT = {
    "minimal": "Your answers suggest few {what} during the past two weeks. That does not make what you're going through unimportant. The things you shared still deserve attention.",
    "mild": "Your answers suggest some {what} during the past two weeks. It may help to notice when they come and what makes hard days easier or harder.",
    "moderate": "Your answers suggest a noticeable level of {what}. These may be making everyday life harder. It would be worth talking about them with a qualified professional.",
    "moderately severe": "Your answers suggest many {what}. Please arrange a professional assessment soon. You don't need to manage this alone.",
    "severe": "Your answers suggest a high level of {what}. It's important to get professional support soon. If you ever feel unable to keep yourself safe, get emergency help straight away.",
}
URGENCY_TEXT = {
    "routine": "You can start with the small steps below. If things stay hard or get worse, reach out to a professional and check in again.",
    "soon": "Please arrange a conversation with a qualified mental-health professional soon. You can share this report with them.",
    "today": "Please talk to a mental-health professional today. Ask someone you trust to help you arrange it. Don't wait for another check-in.",
    "now": "Your answers tell us you need support right now. Please call emergency services (112) or Tele-MANAS (14416), or go to the nearest emergency department. If you can, stay with someone you trust.",
}
SCORE_EXPLAINER = ("These questions describe how often you've had certain experiences in the past two weeks. A score sums up "
                   "your answers: higher means more frequent or more symptoms. It is not a diagnosis. A qualified "
                   "professional looks at your answers, your health and your life together. A lower score does not mean "
                   "your problems aren't real.")
CLUSTERS = [("Mood and how you see yourself", ["phq1", "phq2", "phq6"]),
            ("Sleep, energy and appetite", ["phq3", "phq4", "phq5"]),
            ("Concentration and movement", ["phq7", "phq8"])]
SERVICE_OFFERS = ["This personal summary, to keep or share", "A safety plan you can fill in on your own device",
                  "A summary for a doctor or counsellor, if you want one", "Crisis lines, available any time",
                  "A suggested date to check in again"]
WANT_TO_SUPPORT = {"Talk to someone right now": "someone to talk to now", "Find a therapist or counsellor": "a counsellor or therapist",
                   "Things I can do on my own": "things to do on my own",
                   "Help opening up to family or friends": "help opening up to people close to me",
                   "I just wanted to be heard": "to be heard"}


def _items(a: Answers, keys: list[str], labels: tuple[str, ...]) -> list[dict]:
    return [{"id": k, "label": lab, "value": a.get(k)} for k, lab in zip(keys, labels)]


def _join(xs: list[str]) -> str:
    xs = [x for x in xs if x]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1] if xs else ""


def _follow_up(sc: dict, sf: dict, today: date) -> dict:
    band = sc["phq9"]["band"] if sc["phq9"]["complete"] else "minimal"
    if sf["urgency"] in ("now", "today"):
        return {"date": None, "text": "Get support first. Don't wait for another check-in."}
    if band in ("moderately severe", "severe") or sf["urgency"] == "soon":
        return {"date": (today + timedelta(days=14)).isoformat(),
                "text": "See a professional first. Then check in again in about two weeks to notice what has changed."}
    days = 28 if band == "minimal" and sc["gad7"]["score"] < 5 else 14
    return {"date": (today + timedelta(days=days)).isoformat(),
            "text": f"Check in again in about {days // 7} weeks, or sooner if things get harder."}


def _plan(a: Answers, cards: list[dict], sf: dict) -> dict:
    unsafe_home = a.get("home_safe") in ("Not always", "No")
    no_one = a.get("support") in ("Not really", "No one")
    ids = [c["id"] for c in cards if c["id"] in HORIZONS]
    if no_one:  # never suggest a trusted person the person said they don't have, without a fallback
        ids = [i for i in ids if i != "reach_out"] + (["reach_out"] if "reach_out" in ids else [])
    first = ids[0] if ids else "activation"
    today_step, _, _, who = HORIZONS[first]
    if first == "reach_out" and no_one:
        today_step, who = "Save Tele-MANAS (14416) in your phone. A counsellor there can be your first person to talk to.", PRO
    priority = {"card": first, "title": next((c["title"] for c in cards if c["id"] == first), "One small step"),
                "step": today_step, "who": who,
                "why": next((c["why"] for c in cards if c["id"] == first), "")}
    rest = [i for i in ids if i != first][:3]
    today = [{"text": HORIZONS[i][0], "who": HORIZONS[i][3]} for i in rest[:1]]
    week = [{"text": HORIZONS[i][1], "who": WITH if i in ("reach_out", "pressure", "needs") else
             (PRO if i in ("professional", "home_safety") else ALONE)} for i in [first] + rest[:2]]
    pro_words = ("counsellor", "doctor", "professional", "follow-up", "tele-manas", "service")
    month = [{"text": HORIZONS[i][2], "who": PRO if any(w in HORIZONS[i][2].lower() for w in pro_words) else ALONE}
             for i in [first] + rest[:1]]
    if unsafe_home:
        week = [w for w in week if "family" not in w["text"].lower()]
    return {"priority": priority, "today": today, "this_week": week, "this_month": month,
            "service_offers": SERVICE_OFFERS, "cards": cards}


def _clinical(a: Answers, sc: dict, sf: dict) -> dict:
    def yn(k):
        return None if k not in a else ("Yes" if a[k] == 1 else "No")
    return {
        "phq9": {**sc["phq9"], "items": [{"item": i + 1, "response": a.get(k)} for i, k in enumerate(PHQ)],
                 "item9": a.get("phq9")},
        "gad7": {**sc["gad7"], "items": [{"item": i + 1, "response": a.get(k)} for i, k in enumerate(GAD)]},
        "asq": {k: yn(k) for k in ("asq1", "asq2", "asq3", "asq4", "asq5")},
        "cssrs": {k: yn(k) for k in ("ssrs1", "ssrs2", "ssrs3", "ssrs4", "ssrs5", "ssrs6", "ssrs6_recent")},
        "safe_now": a.get("safe_now"), "harm": {"harm1": yn("harm1"), "harm2": yn("harm2")},
        "disposition": {"urgency": sf["urgency"], "reasons": sf["reasons"]},
        "concerns": _areas(a), "strengths": [s for s in (a.get("strengths") or []) if s != "I'm not sure"],
        "support": a.get("support"), "limitations": (
            "Self-reported screening completed online without a clinician. Not a diagnosis and not a completed "
            "suicide-risk assessment; a positive ASQ requires a brief safety assessment by a trained professional."),
    }


def build_report(a: Answers, sc: dict, sf: dict, cards: list[dict], reflection: list[str], today: date | None = None) -> dict:
    today = today or date.today()
    mood, worry = _items(a, PHQ, _PHQ_SHORT), _items(a, GAD, _GAD_SHORT)
    asked_mood = [x for x in mood if x["value"] is not None]
    frequent = [x for x in asked_mood + [x for x in worry if x["value"] is not None] if x["value"] >= 2]
    top = sorted(frequent, key=lambda x: -x["value"])[:3]
    clusters = []
    for name, keys in CLUSTERS:
        vals = [a[k] for k in keys if k in a]
        if len(vals) == len(keys):
            clusters.append({"name": name, "mean": round(sum(vals) / len(vals), 2), "max": 3})
    strengths = [s for s in (a.get("strengths") or []) if s != "I'm not sure"]
    available = (["Someone to listen"] if a.get("support") in ("Yes, a few people", "One person") else []) + \
        (["Professional support"] if "Therapy or a support group" in strengths else []) + ["Crisis lines, any time"]
    wanted = [WANT_TO_SUPPORT[w] for w in (a.get("wants") or []) if w in WANT_TO_SUPPORT]
    gaps = []
    if "someone to talk to now" in wanted or a.get("support") in ("Not really", "No one"):
        if "Someone to listen" not in available:
            gaps.append("Someone to listen")
    if "a counsellor or therapist" in wanted and "Professional support" not in available:
        gaps.append("Professional support")
    words = (a.get("opening") or "").strip()
    own_words = words[:180] if words and _label_for(words) == LOW else None  # never echo crisis text back
    severity = {k: (SEVERITY_TEXT[sc[k]["band"]].format(what="mood-related symptoms" if k == "phq9" else
                                                        "worry and anxiety-related symptoms") if sc[k]["complete"] else None)
                for k in ("phq9", "gad7")}
    areas = _areas(a)
    understand = []
    if areas:
        understand.append(f"Lately, {_join([x.lower() for x in areas])} {'has' if len(areas) == 1 else 'have'} been hard for me.")
    if any(x["value"] and x["value"] >= 2 for x in mood if x["id"] in ("phq4",)):
        understand.append("I have less energy than usual, so everyday things take more out of me.")
    if wanted:
        understand.append(f"What would help most is {_join(wanted)}.")
    understand.append("Please listen without trying to fix everything, and ask me what kind of support I want.")
    doctor_script = (f"I've been finding things difficult recently. "
                     + (f"The main things affecting me are {_join([x.lower() for x in areas])}. " if areas else "")
                     + (f"Over the past two weeks I've noticed {_join([t['label'].lower() for t in top])}. " if top else "")
                     + "I filled in a check-in and brought the summary. I'd like help understanding what is happening and what support might help.")
    return {
        "date": today.isoformat(),
        "urgency": sf["urgency"], "urgency_text": URGENCY_TEXT[sf["urgency"]],
        "show_safety_first": sf["urgency"] == "now",
        "reflection": reflection, "own_words": own_words,
        "heaviest": areas,
        "snapshot": {"mood": mood, "worry": worry, "severity_text": severity, "explainer": SCORE_EXPLAINER,
                     "frequent_count": sum(1 for x in asked_mood if x["value"] >= 2), "mood_asked": len(asked_mood),
                     "top": [{"label": t["label"], "when": FREQ_WORDS[t["value"]]} for t in top],
                     "clusters": clusters},
        "support": {"strengths": strengths, "available": available, "wanted": wanted, "gaps": gaps,
                    "remember": (f"You said {strengths[0].lower()} has helped you before." if strengths else
                                 "You took time today to look at how you're doing. That counts.")},
        "safety_note": ("We asked some questions about your safety, as we ask everyone. "
                        + ("Some of your answers suggest it would help to talk about your safety with a professional soon. "
                           if sf["level"] != "LOW_RISK" else "")
                        + "If things get harder, reach out rather than waiting for another check-in."),
        "plan": _plan(a, cards, sf),
        "understand": understand, "doctor_script": doctor_script,
        "follow_up": _follow_up(sc, sf, today),
        "clinical": _clinical(a, sc, sf),
    }

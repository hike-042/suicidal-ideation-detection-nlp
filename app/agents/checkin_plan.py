"""
Check-in assessment: evidence fusion, wellbeing profile, ranked practical plan
and a reflection built from the person's own answers.

Fusion rule (safety-max): every source votes a safety tier and the highest wins.
No answer, score or text can lower a tier another source raised.
"""

from __future__ import annotations

from typing import Callable

from app.agents.checkin import (
    GAD, HIGH_OTHERS, HIGH_SELF, LOW, MODERATE, PHQ, Answers, _RANK, _areas, _label_for,
    _sum, _yes, crisis_confirmed, text_label,
)

NOTICE = ("This check-in is an automated screening aid, not a diagnosis or a replacement for a "
          "professional. If you might act on thoughts of harming yourself or someone else, contact "
          "emergency services or a crisis line now.")

RESOURCES = [
    {"name": "Tele-MANAS (India, 24/7, free)", "contact": "14416 or 1-800-891-4416", "href": "tel:14416"},
    {"name": "Emergency (India)", "contact": "112", "href": "tel:112"},
    {"name": "988 Suicide & Crisis Lifeline (US)", "contact": "Call or text 988", "href": "tel:988"},
    {"name": "Samaritans (UK & Ireland)", "contact": "116 123", "href": "tel:116123"},
    {"name": "Find a helpline in your country", "contact": "findahelpline.com", "href": "https://findahelpline.com"},
]


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

def _band(score: int, cuts: list[tuple[int, str]]) -> str:
    return next(name for limit, name in cuts if score <= limit)


_PHQ_BANDS = [(4, "minimal"), (9, "mild"), (14, "moderate"), (19, "moderately severe"), (27, "severe")]
_GAD_BANDS = [(4, "minimal"), (9, "mild"), (14, "moderate"), (21, "severe")]


def scores(a: Answers) -> dict:
    phq_done = all(k in a for k in PHQ)
    gad_done = all(k in a for k in GAD)
    phq, gad = _sum(a, PHQ), _sum(a, GAD)
    return {
        "phq9": {"score": phq, "complete": phq_done,
                 "band": _band(phq, _PHQ_BANDS) if phq_done else ("screen positive" if _sum(a, ["phq1", "phq2"]) >= 3 else "screen negative")},
        "gad7": {"score": gad, "complete": gad_done,
                 "band": _band(gad, _GAD_BANDS) if gad_done else ("screen positive" if _sum(a, ["gad1", "gad2"]) >= 3 else "screen negative")},
    }


# ---------------------------------------------------------------------------
# Safety fusion
# ---------------------------------------------------------------------------

def safety(a: Answers, sc: dict) -> dict:
    votes: list[tuple[str, str]] = []  # (tier, reason)
    tl = text_label(a)
    if tl != LOW:
        votes.append((tl, "what you wrote"))
    if crisis_confirmed(a) and not _yes(a, "harm2"):
        votes.append((HIGH_SELF, "your answers about intent, a plan, a recent attempt, or not feeling safe now"))
    if _yes(a, "harm2"):
        votes.append((HIGH_OTHERS, "your answers about hurting someone else"))
    elif _yes(a, "harm1"):
        votes.append((MODERATE, "thoughts of hurting someone else"))
    if any(_yes(a, k) for k in ("ssrs1", "ssrs2", "ssrs3", "asq1", "asq2", "asq3")):
        votes.append((MODERATE, "thoughts of not wanting to be alive"))
    if _yes(a, "asq4"):
        votes.append((MODERATE, "a past suicide attempt"))
    if int(a.get("phq9", 0) or 0) > 0:
        votes.append((MODERATE, "thoughts of being better off dead or of self-harm"))
    if sc["phq9"]["complete"] and sc["phq9"]["score"] >= 20:
        votes.append((MODERATE, "a severe level of low mood"))

    level = max((t for t, _ in votes), key=lambda t: _RANK[t], default=LOW)
    if _yes(a, "harm2"):
        level = HIGH_OTHERS  # violence risk routes to its own pathway even when self-risk is also high
    if _RANK[level] >= 2:
        urgency = "now"
    elif _yes(a, "ssrs2") or _yes(a, "ssrs3") or _yes(a, "asq3") or int(a.get("phq9", 0) or 0) == 3:
        urgency = "today"  # item 9 "nearly every day": ~10x one-year attempt risk (Simon 2013)
    elif level == MODERATE or (sc["phq9"]["complete"] and sc["phq9"]["score"] >= 15) or sc["gad7"]["score"] >= 15:
        urgency = "soon"
    else:
        urgency = "routine"
    return {"level": level, "urgency": urgency, "reasons": list(dict.fromkeys(r for _, r in votes))}


def has_ideation(a: Answers) -> bool:
    """Current thoughts (not history alone)."""
    keys = ("ssrs1", "ssrs2", "ssrs3", "ssrs4", "ssrs5", "asq1", "asq2", "asq3", "asq5")
    return any(_yes(a, k) for k in keys) or int(a.get("phq9", 0) or 0) > 0


def needs_safety_plan(a: Answers) -> bool:
    return has_ideation(a) or _yes(a, "asq4") or _yes(a, "ssrs6")


# ---------------------------------------------------------------------------
# Plan library: each card scores its own relevance from the answers
# ---------------------------------------------------------------------------

Card = tuple[str, str, Callable[[Answers, dict, dict], float], Callable[[Answers], str], list[str]]


def _has(a: Answers, key: str, *values: str) -> bool:
    return a.get(key) in values


def _strength_line(a: Answers) -> str:
    s = [x for x in (a.get("strengths") or []) if x != "I'm not sure"]
    return f"You said {s[0].lower()} has helped before, so start there." if s else "Pick whatever has helped even a little in the past."


CARDS: list[Card] = [
    ("crisis_now", "Reach a real person right now",
     lambda a, sc, sf: 100 if sf["urgency"] == "now" else 0,
     lambda a: "Some of what you told me means your safety needs attention now, not later. You deserve support from a person today.",
     ["Call Tele-MANAS on 14416 (India, free, 24/7) or your local emergency number. Outside India, use findahelpline.com.",
      "If you can, tell someone nearby how you're feeling and ask them to stay with you.",
      "Put distance between yourself and anything you could use to hurt yourself or anyone else, or ask someone to hold onto it for now.",
      "If you are in immediate danger, call 112 (India) or go to the nearest emergency department."]),
    ("safety_plan", "Build your personal safety plan",
     lambda a, sc, sf: 90 if needs_safety_plan(a) else 0,
     lambda a: "Thoughts about not being alive often come in waves. A plan written while you're calmer helps you get through the hardest moments.",
     ["Write down your warning signs: thoughts, feelings or situations that come before a crisis.",
      "List things you can do on your own to get through a wave, like a walk, music or a cold shower.",
      "Name people and places that help take your mind off things.",
      "Name people you can ask for help, and save a crisis line in your phone.",
      "Make your surroundings safer while the feelings pass.",
      "Write the one reason for living that matters most to you right now."]),
    ("home_safety", "Your safety at home",
     lambda a, sc, sf: 80 if _has(a, "home_safe", "Not always", "No") else 0,
     lambda a: "You said home doesn't always feel safe. That matters, and it is not your fault.",
     ["If you are in danger right now, call 112.",
      "In India, the Women Helpline is 181 and the National Commission for Women WhatsApp helpline is 7827170170.",
      "Think of one person or place you could go to if things get worse, and keep your phone charged.",
      "A counsellor can help you plan next steps in confidence."]),
    ("anger", "When anger feels too big",
     lambda a, sc, sf: 70 if _yes(a, "harm1") else (30 if "Anger" in _areas(a) else 0),
     lambda a: "Anger is often a sign of hurt or pressure underneath. Having these thoughts doesn't make you a bad person, but it's important to get support before anyone gets hurt.",
     ["When the anger rises, leave the situation for twenty minutes. Walk, breathe out slowly, and splash cold water on your face.",
      "Avoid alcohol and drugs while you're angry, because they make it much harder to stop.",
      "Talk to a counsellor about what's behind it. Tele-MANAS (14416) can connect you with one."]),
    ("professional", "Talk to a professional",
     lambda a, sc, sf: (60 if sf["level"] != LOW else 0) + (40 if sc["phq9"]["score"] >= 10 or sc["gad7"]["score"] >= 10 else 0)
     + (30 if "Find a therapist or counsellor" in (a.get("wants") or []) else 0),
     lambda a: "What you're carrying is real, and it responds well to proper support. Therapy for low mood and anxiety works for most people who try it.",
     ["Tele-MANAS (14416) offers free counselling in several languages and can refer you onward.",
      "A general doctor can check for physical causes and refer you to a psychologist or psychiatrist.",
      "At the first appointment you can simply say: \"I've been struggling and I filled in a check-in. Can we start there?\"",
      "If the first person isn't a good fit, try another. That's normal."]),
    ("reach_out", "Let one person in",
     lambda a, sc, sf: (50 if _has(a, "support", "Not really", "No one") else 0) + (20 if "Loneliness" in _areas(a) else 0)
     + (30 if "Help opening up to family or friends" in (a.get("wants") or []) else 0),
     lambda a: "Carrying things alone makes them heavier. You don't need to tell anyone everything. One honest message is enough to start.",
     ["Pick one person, even someone you haven't talked to in a while.",
      "Send something simple: \"Hey, I've been having a rough time lately. Could we talk this week?\"",
      "If no one comes to mind, a peer support group or a helpline counts as reaching out."]),
    ("sleep", "Steady your sleep",
     lambda a, sc, sf: (40 if "Sleep" in _areas(a) and not _has(a, "sleep", "Mostly fine") else 0) + (20 if int(a.get("phq3", 0) or 0) >= 2 else 0),
     lambda a: "Poor sleep makes every feeling louder. Small, consistent changes usually help within a couple of weeks.",
     ["Get up at the same time every day, even after a bad night.",
      "If you can't fall asleep within about twenty minutes, get up and do something calm in dim light, then try again.",
      "No caffeine after early afternoon, and keep screens out of bed.",
      "Get outdoor light within an hour of waking."]),
    ("activation", "One small thing a day",
     lambda a, sc, sf: (40 if int(a.get("phq1", 0) or 0) >= 2 else 0) + (20 if "Energy" in _areas(a) else 0),
     lambda a: "When everything feels flat, waiting until you feel like it doesn't work. Doing small things first is what slowly brings the feeling back. " + _strength_line(a),
     ["Choose one tiny activity for tomorrow, five to ten minutes: a short walk, a shower, a song, messaging a friend.",
      "Do it whether or not you feel like it, then notice how you feel afterwards, even slightly.",
      "Add one more small thing each few days. Progress, not perfection."]),
    ("calm", "Calm a racing mind",
     lambda a, sc, sf: 45 if sc["gad7"]["score"] >= 5 or _sum(a, ["gad1", "gad2"]) >= 3 else 0,
     lambda a: "Worry pulls your mind into the future. These skills bring your body back to now.",
     ["Breathe in for 4 seconds, hold for 4, breathe out for 6. Repeat five times.",
      "Grounding: name 5 things you can see, 4 you can touch, 3 you can hear, 2 you can smell and 1 you can taste.",
      "Set a 15-minute worry time each day. When a worry comes outside it, jot it down and save it for then."]),
    ("self_worth", "Speak to yourself like a friend",
     lambda a, sc, sf: (40 if "Self-worth" in _areas(a) else 0) + (25 if int(a.get("phq6", 0) or 0) >= 2 else 0),
     lambda a: "Low mood is a harsh critic and rarely a fair one. You're judging yourself by standards you'd never use on someone you care about.",
     ["When a harsh thought comes, ask yourself: \"What would I say to a friend who thought this about themselves?\"",
      "Each night, write down one thing you did that took effort, however small.",
      "Notice the word \"always\" or \"never\" in your thoughts. It's usually the mood talking, not the facts."]),
    ("grief", "Make room for grief",
     lambda a, sc, sf: 45 if "Loss or grief" in _areas(a) else 0,
     lambda a: "Grief isn't a problem to fix. It's love with nowhere to go. " + ("It's still very new, so be gentle with yourself." if _has(a, "loss_when", "In the last month") else "It can return in waves, and that's normal."),
     ["Give the grief some time each day: look at a photo, write a letter, or visit a place connected to them.",
      "Keep basic routines like meals and sleep, even loosely.",
      "Grief support groups and counsellors can help, especially if months later it feels just as heavy."]),
    ("pressure", "Ease the pressure",
     lambda a, sc, sf: 40 if "pressure" in a else 0,
     lambda a: "Pressure shrinks your view until one result feels like everything. It isn't everything, and your worth isn't a grade or a job title.",
     ["Write every task down, then circle only the next one. Do just that.",
      "Work for 25 minutes, then take a real 5-minute break away from screens.",
      "Tell one person (a manager, teacher or mentor) that you're struggling. Most can adjust more than you expect."]),
    ("substances", "Go easy on alcohol and drugs",
     lambda a, sc, sf: {"A little": 30, "A lot": 60}.get(a.get("substance", ""), 0),
     lambda a: "Alcohol and drugs can numb things for a night, but they deepen low mood and make dark thoughts harder to resist.",
     ["Set alcohol-free days, and keep none at home for now if you can.",
      "Be extra careful on low days: that's when they're most risky.",
      "Tele-MANAS (14416) and local de-addiction services can help you cut down, without judgment."]),
    ("needs", "Get basic needs covered",
     lambda a, sc, sf: {"Just about": 30, "No": 70}.get(a.get("needs", ""), 0),
     lambda a: "It's very hard to feel okay when food or housing isn't secure. Getting help with this is not a failure.",
     ["Contact local government welfare offices, NGOs or community kitchens in your area.",
      "If you're a student or employee, ask about hardship or emergency funds.",
      "A social worker or counsellor can help you find what's available."]),
    ("heard", "You were heard",
     lambda a, sc, sf: 35 if "I just wanted to be heard" in (a.get("wants") or []) else 0,
     lambda a: "Sometimes the most important step is putting it into words. You just did that.",
     ["Keep writing. A few lines each evening helps untangle what you're feeling.",
      "Come back and check in again in a week, and notice what's changed."]),
]


def plan(a: Answers, sc: dict, sf: dict, limit: int = 5) -> list[dict]:
    ranked = sorted(((score(a, sc, sf), cid, title, why(a), steps) for cid, title, score, why, steps in CARDS),
                    key=lambda r: -r[0])
    picked = [{"id": cid, "title": title, "why": why, "steps": steps}
              for s, cid, title, why, steps in ranked if s > 0][:limit]
    if not picked:  # always leave something practical
        picked = [{"id": "activation", "title": "Keep doing what's working",
                   "why": "You're managing a lot. Protect the routines and people that keep you steady. " + _strength_line(a),
                   "steps": ["Keep sleep, meals and movement regular.", "Check in with yourself again in two weeks."]}]
    return picked


# ---------------------------------------------------------------------------
# Reflection: say back what the person told us, warmly and accurately
# ---------------------------------------------------------------------------

def reflection(a: Answers, sc: dict, sf: dict) -> list[str]:
    lines: list[str] = []
    areas = [x.lower() for x in _areas(a)]
    if areas:
        joined = areas[0] if len(areas) == 1 else ", ".join(areas[:-1]) + " and " + areas[-1]
        lines.append(f"You told me that {joined} {'has' if len(areas) == 1 else 'have'} been weighing on you.")
    if _sum(a, ["phq1", "phq2"]) >= 3:
        lines.append("You've been feeling down and finding less joy in things on a lot of days. That is exhausting to carry.")
    if sc["gad7"]["score"] >= 10 or _sum(a, ["gad1", "gad2"]) >= 4:
        lines.append("Your mind has been working overtime with worry, which makes it hard to rest.")
    if _has(a, "support", "Not really", "No one"):
        lines.append("And it sounds like you've been carrying most of this on your own.")
    if has_ideation(a):
        lines.append("You were honest about having thoughts of not wanting to be alive. Thank you for trusting me with that. "
                     "It took courage, and it tells me how much pain you're in.")
    strengths = [x.lower() for x in (a.get("strengths") or []) if x != "I'm not sure"]
    if strengths:
        lines.append(f"You also told me that {strengths[0]} {'and ' + strengths[1] + ' have' if len(strengths) > 1 else 'has'} "
                     "helped you before. That's something real to lean on.")
    fwd = (a.get("forward") or "").strip()
    if fwd and _label_for(fwd) == LOW:
        lines.append(f"You're looking forward to: “{fwd[:160]}”. Hold onto that.")
    if not lines:
        lines.append("Thank you for taking the time to check in with yourself.")
    lines.append("What you're feeling makes sense given what you're going through, and with the right support it can get better.")
    return lines


# ---------------------------------------------------------------------------
# Insights: chart-ready data for the results page and the PDF report
# ---------------------------------------------------------------------------

_PHQ_SHORT = ("Little interest or pleasure", "Feeling down or hopeless", "Sleep trouble", "Tired or low energy",
              "Appetite changes", "Feeling bad about yourself", "Trouble concentrating", "Moving slowly or restless",
              "Thoughts of death or self-harm")
_GAD_SHORT = ("Nervous or on edge", "Can't stop worrying", "Worrying too much", "Trouble relaxing", "Restless",
              "Easily irritated", "Afraid something awful may happen")
_CUTS = {"phq9": [[0, 4, "Minimal"], [5, 9, "Mild"], [10, 14, "Moderate"], [15, 19, "Moderately severe"], [20, 27, "Severe"]],
         "gad7": [[0, 4, "Minimal"], [5, 9, "Mild"], [10, 14, "Moderate"], [15, 21, "Severe"]]}


def insights(a: Answers, sc: dict, sf: dict) -> dict:
    def items(keys, labels):
        return [{"label": lab, "value": a[k] if k in a else None} for k, lab in zip(keys, labels)]

    mood, worry = items(PHQ, _PHQ_SHORT), items(GAD, _GAD_SHORT)
    gauges = [{"key": k, "name": name, "score": sc[k]["score"], "max": cuts[-1][1], "complete": sc[k]["complete"],
               "band": sc[k]["band"], "cuts": cuts}
              for k, name, cuts in (("phq9", "Mood (PHQ-9)", _CUTS["phq9"]), ("gad7", "Worry (GAD-7)", _CUTS["gad7"]))]
    answered = [x for x in mood + worry if x["value"] is not None]
    peak = max((x["value"] for x in answered), default=0)
    highlights = []
    if peak >= 2:
        top = [x["label"].lower() for x in answered if x["value"] == peak][:3]
        highlights.append(f"Hardest right now: {', '.join(top)} ({FREQ_WORDS[peak]}).")
    heavy = sum(1 for x in mood if x["value"] is not None and x["value"] >= 2)
    asked = sum(1 for x in mood if x["value"] is not None)
    if asked:
        highlights.append(f"{heavy} of the {asked} mood questions you answered happen on more than half the days.")
    if a.get("sleep") and a["sleep"] != "Mostly fine":
        highlights.append(f"Sleep: {a['sleep'].lower()}.")
    if a.get("support"):
        highlights.append(f"Someone to talk to honestly: {a['support'].lower()}.")
    if sf["level"] != LOW:
        highlights.append("Safety: " + "; ".join(sf["reasons"]) + ".")
    strengths = [x for x in (a.get("strengths") or []) if x != "I'm not sure"]
    if _has(a, "support", "Yes, a few people", "One person"):
        strengths.append("Someone to talk to")
    return {"mood": mood, "worry": worry, "gauges": gauges, "highlights": highlights,
            "connections": {"pressures": _areas(a), "supports": strengths}}


FREQ_WORDS = ("not at all", "several days", "more than half the days", "nearly every day")


def _report(a: Answers, sc: dict, sf: dict) -> dict:
    from app.agents.report_model import build_report  # local import: report_model imports from this module
    return build_report(a, sc, sf, plan(a, sc, sf), reflection(a, sc, sf))


def assess(a: Answers) -> dict:
    sc = scores(a)
    sf = safety(a, sc)
    return {
        "safety": sf,
        "scores": sc,
        "reflection": reflection(a, sc, sf),
        "plan": plan(a, sc, sf),
        "insights": insights(a, sc, sf),
        "report": _report(a, sc, sf),
        "offer_safety_plan": needs_safety_plan(a) or sf["urgency"] == "now",
        "resources": RESOURCES,
        "answered": len(a),
        "notice": NOTICE,
    }

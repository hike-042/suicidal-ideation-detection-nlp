"""
Deeper, honest insights computed from the person's own answers (no population data, no prediction):

  score_range   PHQ-9 total +/- 1.96 * SEM. SEM ~ 2.1 points is back-calculated from the reported PHQ-9
                minimal detectable change (MDC95 ~ 5.7 = 1.96 * sqrt(2) * SEM; BMJ 2026 IPD meta-analysis,
                see research/REPORT_DESIGN_SPEC.md). Shown as "likely range", never as precision.
  drivers       share of the PHQ-9 total from each symptom group (pure arithmetic on the answers)
  links         where the life areas a person picked line up with, or differ from, their symptom answers
                (a picked area with a matching frequent symptom; a frequent symptom in an area they didn't pick)
  plan_reasons  the relevance score behind each suggestion, normalised to the top one (same scoring as the plan)
  coverage      which instruments were completed, so the reader knows how much the report rests on
"""

from __future__ import annotations

from app.agents.checkin import GAD, PHQ, Answers, _areas

PHQ9_SEM = 2.1
FREQ_WORDS = ("not at all", "several days", "more than half the days", "nearly every day")
GROUPS = [("Mood and self-view", ["phq1", "phq2", "phq6"]), ("Body: sleep, energy, appetite", ["phq3", "phq4", "phq5"]),
          ("Focus and movement", ["phq7", "phq8"]), ("Thoughts of death or self-harm", ["phq9"])]
# (life area, item, label of the symptom)
LINKS = [("Sleep", "phq3", "sleep trouble"), ("Energy", "phq4", "tiredness"), ("Self-worth", "phq6", "feeling bad about yourself"),
         ("Work or study", "phq7", "trouble concentrating"), ("Anger", "gad6", "irritability")]


def score_range(score: int, complete: bool, maximum: int = 27) -> dict | None:
    if not complete:
        return None
    half = round(1.96 * PHQ9_SEM)
    return {"low": max(0, score - half), "high": min(maximum, score + half), "plus_minus": half}


def drivers(a: Answers) -> list[dict]:
    if not all(k in a for k in PHQ):
        return []
    total = sum(a[k] for k in PHQ)
    if total == 0:
        return []
    out = [{"group": g, "points": sum(a[k] for k in keys), "max": 3 * len(keys),
            "share": round(100 * sum(a[k] for k in keys) / total)} for g, keys in GROUPS]
    return sorted(out, key=lambda x: -x["points"])


def links(a: Answers) -> list[dict]:
    areas = set(_areas(a))
    out = []
    for area, item, label in LINKS:
        v = a.get(item)
        if v is None:
            continue
        if area in areas and v >= 2:
            out.append({"kind": "match", "text": f"You picked {area.lower()}, and {label} came up {FREQ_WORDS[v]}."})
        elif area not in areas and v >= 2:
            out.append({"kind": "hidden", "text": f"{label.capitalize()} came up {FREQ_WORDS[v]}, though you didn't pick "
                                                  f"{area.lower()}."})
        elif area in areas and v == 0:
            out.append({"kind": "context", "text": f"You picked {area.lower()}, but {label} itself wasn't frequent. "
                                                   "The pressure may be more about circumstances than symptoms."})
    if "Loneliness" in areas and a.get("support") in ("Not really", "No one"):
        out.append({"kind": "match", "text": "You picked loneliness, and you don't have someone to talk to honestly right now."})
    if a.get("support") in ("Not really", "No one") and "Loneliness" not in areas:
        out.append({"kind": "hidden", "text": "You don't have someone to talk to honestly right now, even though you "
                                              "didn't pick loneliness."})
    return out


def plan_reasons(a: Answers, sc: dict, sf: dict) -> list[dict]:
    from app.agents.checkin_plan import CARDS
    scored = sorted(((score(a, sc, sf), title) for _, title, score, _, _ in CARDS), key=lambda x: -x[0])
    scored = [(s, t) for s, t in scored if s > 0][:5]
    if not scored:
        return []
    top = scored[0][0]
    return [{"title": t, "relevance": round(100 * s / top)} for s, t in scored]


def coverage(a: Answers) -> dict:
    return {"answered": len(a), "phq9": all(k in a for k in PHQ), "gad7": all(k in a for k in GAD),
            "asq": all(k in a for k in ("asq1", "asq2", "asq3", "asq4")), "cssrs": "ssrs2" in a}


def build(a: Answers, sc: dict, sf: dict) -> dict:
    return {"phq_range": score_range(sc["phq9"]["score"], sc["phq9"]["complete"]),
            "drivers": drivers(a), "links": links(a), "plan_reasons": plan_reasons(a, sc, sf), "coverage": coverage(a)}

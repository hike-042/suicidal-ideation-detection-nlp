"""
Guided check-in agent.

A stateless, deterministic agent that runs a psychologist-style intake one
question at a time. The client holds the answers and sends all of them on each
turn; the server stores nothing. Algorithm (pseudocode in docs/CHECKIN_ALGORITHM.md):

    next_step(answers):
        if crisis_confirmed(answers): return DONE          # stop asking, help now
        for step in ordered_plan(answers):                 # safety steps jump the queue
            if step.id not in answers and step.ask_if(answers):
                return step
        return DONE

    assess(answers) = fuse(text engine, PHQ-9, GAD-7, C-SSRS screener, harm-to-others)
                      -> safety tier (max of all evidence; nothing can lower it)
                      -> wellbeing profile -> ranked practical plan -> reflection

Instruments: PHQ-9 and GAD-7 (Pfizer, free to reproduce) and the Columbia
(C-SSRS) screener. This is a screening aid, not a diagnosis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable

from app.agents.local_engine import LocalRiskEngine

HIGH_SELF = "HIGH_RISK_SELF_HARM"
HIGH_OTHERS = "HIGH_RISK_HARM_TO_OTHERS"
MODERATE = "MODERATE_RISK"
LOW = "LOW_RISK"
_RANK = {LOW: 0, MODERATE: 1, HIGH_SELF: 2, HIGH_OTHERS: 2}

MAX_TEXT = 2000
FREQ = ["Not at all", "Several days", "More than half the days", "Nearly every day"]
YES_NO = ["No", "Yes"]

Answers = dict[str, Any]


@dataclass(frozen=True)
class Step:
    id: str
    kind: str                      # text | single | multi | scale | yesno
    prompt: str
    section: str
    options: tuple[str, ...] = ()
    hint: str = ""
    optional: bool = False
    ask_if: Callable[[Answers], bool] = field(default=lambda a: True, compare=False)

    def public(self) -> dict:
        return {"id": self.id, "kind": self.kind, "prompt": self.prompt, "section": self.section,
                "options": list(self.options), "hint": self.hint, "optional": self.optional}


# ---------------------------------------------------------------------------
# Evidence helpers (all pure functions of the answers)
# ---------------------------------------------------------------------------

_engine = LocalRiskEngine()


def free_text(a: Answers) -> str:
    return " \n".join(str(a[k]) for k in ("opening", "forward", "anything_else") if isinstance(a.get(k), str) and a[k].strip())


@lru_cache(maxsize=256)  # gates call this many times per turn; the text is the key, nothing persisted
def _label_for(text: str) -> str:
    return _engine.analyze(text)["classification"]["risk_level"]


def text_label(a: Answers) -> str:
    text = free_text(a)
    return _label_for(text) if text else LOW


def _yes(a: Answers, key: str) -> bool:
    return a.get(key) == 1


def _areas(a: Answers) -> list[str]:
    v = a.get("areas")
    return v if isinstance(v, list) else []


def _sum(a: Answers, keys: list[str]) -> int:
    return sum(int(a.get(k, 0) or 0) for k in keys)


PHQ = [f"phq{i}" for i in range(1, 10)]
GAD = [f"gad{i}" for i in range(1, 8)]


ASQ = ["asq1", "asq2", "asq3", "asq4"]


def asq_positive(a: Answers) -> bool:
    return any(_yes(a, k) for k in ASQ)


def any_ideation_signal(a: Answers) -> bool:
    """Gate for the C-SSRS screener. Deliberately wide: a miss here is the costly error.
    Independent of the PHQ-2/GAD-2 gates, so a low mood score never hides the safety block."""
    return (int(a.get("phq9", 0) or 0) > 0
            or asq_positive(a)
            or _RANK[text_label(a)] >= 1
            or a.get("substance") == "A lot")


def harm_gate(a: Answers) -> bool:
    return "Anger" in _areas(a) or text_label(a) == HIGH_OTHERS


def phq2_positive(a: Answers) -> bool:
    # >= 2, not the classic >= 3: PHQ-2 >= 2 then PHQ-9 matches full-PHQ-9 accuracy (Levis et al., JAMA 2020);
    # the Stage D adaptive lab showed >= 3 missing ~19% of PHQ-9 >= 10 for 0.9 fewer questions (docs/ADAPTIVE_REPORT.md).
    return _sum(a, ["phq1", "phq2"]) >= 2 or any_ideation_signal(a)


def gad2_positive(a: Answers) -> bool:
    return _sum(a, ["gad1", "gad2"]) >= 3


def crisis_confirmed(a: Answers) -> bool:
    """Imminent risk confirmed: stop asking questions and show help immediately."""
    return (_yes(a, "asq5") or _yes(a, "ssrs4") or _yes(a, "ssrs5") or _yes(a, "ssrs6_recent")
            or a.get("safe_now") in ("No", "I'm not sure") or _yes(a, "harm2"))


# ---------------------------------------------------------------------------
# Question bank
# ---------------------------------------------------------------------------

def _area(name: str) -> Callable[[Answers], bool]:
    return lambda a: name in _areas(a)


_PHQ_TEXT = [
    "Little interest or pleasure in doing things",
    "Feeling down, depressed, or hopeless",
    "Trouble falling or staying asleep, or sleeping too much",
    "Feeling tired or having little energy",
    "Poor appetite or overeating",
    "Feeling bad about yourself, or that you are a failure or have let yourself or your family down",
    "Trouble concentrating on things, such as reading or watching something",
    "Moving or speaking so slowly that others could notice, or being so fidgety or restless that you move around much more than usual",
    "Thoughts that you would be better off dead, or of hurting yourself in some way",
]
_GAD_TEXT = [
    "Feeling nervous, anxious, or on edge",
    "Not being able to stop or control worrying",
    "Worrying too much about different things",
    "Trouble relaxing",
    "Being so restless that it is hard to sit still",
    "Becoming easily annoyed or irritable",
    "Feeling afraid, as if something awful might happen",
]
_TWO_WEEKS = "Over the last two weeks, how often have you been bothered by this?"
AREAS = ("Sleep", "Energy", "Loneliness", "Relationships", "Family", "Work or study", "Money",
         "Health", "Loss or grief", "Self-worth", "Anger", "Alcohol or drugs")


def _phq(i: int, ask_if=lambda a: True) -> Step:
    return Step(f"phq{i}", "scale", _PHQ_TEXT[i - 1], "How you've been feeling", FREQ, _TWO_WEEKS, ask_if=ask_if)


def _gad(i: int, ask_if=lambda a: True) -> Step:
    return Step(f"gad{i}", "scale", _GAD_TEXT[i - 1], "Worry and tension", FREQ, _TWO_WEEKS, ask_if=ask_if)


OPENING = [
    Step("opening", "text", "What's been weighing on you lately?", "Your story",
         hint="Write it the way you'd say it to someone you trust. As much or as little as you like."),
]

LIFE = [
    Step("areas", "multi", "Which parts of life feel heavy right now?", "Your life right now",
         AREAS, "Pick any that fit. You can choose none.", optional=True),
    Step("sleep", "single", "How has your sleep been?", "Your life right now",
         ("Mostly fine", "Hard to fall asleep", "Waking up a lot", "Sleeping far more than usual", "Barely sleeping"),
         ask_if=_area("Sleep")),
    Step("support", "single", "Is there anyone you can talk to honestly about how you feel?", "Your life right now",
         ("Yes, a few people", "One person", "Not really", "No one")),
    Step("home_safe", "single", "Does home feel safe for you right now?", "Your life right now",
         ("Yes", "Mostly", "Not always", "No"),
         ask_if=lambda a: bool({"Family", "Relationships"} & set(_areas(a)))),
    Step("pressure", "single", "What feels heaviest about work or study?", "Your life right now",
         ("The workload or pressure", "Exams or results", "Conflict with someone", "Feeling like I'm failing", "Losing a job or not finding one"),
         ask_if=_area("Work or study")),
    Step("needs", "single", "Are your basic needs, like food and a place to stay, covered right now?", "Your life right now",
         ("Yes", "Just about", "No"), ask_if=_area("Money")),
    Step("loss_when", "single", "When did the loss happen?", "Your life right now",
         ("In the last month", "One to six months ago", "Longer ago"), ask_if=_area("Loss or grief")),
    Step("substance", "single", "Has your drinking or drug use gone up recently?", "Your life right now",
         ("No", "A little", "A lot"), ask_if=_area("Alcohol or drugs")),
    Step("health", "single", "Are you living with ongoing pain or an illness?", "Your life right now",
         ("Not really", "Yes, physical", "Yes, a mental health condition", "Both"), ask_if=_area("Health")),
]

# PHQ-2 first; item 9 is ALWAYS asked (never skip the self-harm question);
# the rest of the PHQ-9 only when PHQ-2 is positive or any risk signal exists.
MOOD = [_phq(1), _phq(2), _phq(9)] + [_phq(i, phq2_positive) for i in range(3, 9)]
WORRY = [_gad(1), _gad(2)] + [_gad(i, gad2_positive) for i in range(3, 8)]

_SSRS_HINT = "In the past month. It's okay to answer honestly. Asking about this does not put the idea in anyone's mind."
_ASQ_HINT = "Everyone is asked these. Honest answers help me point you to the right support."
# ASQ (NIMH, public domain): asked of everyone, exact published wording. Universal, not gated by any score.
SAFETY = [
    Step("asq1", "yesno", "In the past few weeks, have you wished you were dead?", "Your safety", YES_NO, _ASQ_HINT),
    Step("asq2", "yesno", "In the past few weeks, have you felt that you or your family would be better off if you were dead?",
         "Your safety", YES_NO),
    Step("asq3", "yesno", "In the past week, have you been having thoughts about killing yourself?", "Your safety", YES_NO),
    Step("asq4", "yesno", "Have you ever tried to kill yourself?", "Your safety", YES_NO),
    Step("asq5", "yesno", "Are you having thoughts of killing yourself right now?", "Your safety", YES_NO,
         ask_if=asq_positive),
    # C-SSRS item 1 duplicates ASQ item 1 (same construct), so it is skipped once ASQ item 1 is answered.
    Step("ssrs1", "yesno", "Have you wished you were dead, or wished you could go to sleep and not wake up?",
         "Your safety", YES_NO, _SSRS_HINT, ask_if=lambda a: any_ideation_signal(a) and "asq1" not in a),
    Step("ssrs2", "yesno", "Have you actually had any thoughts of killing yourself?", "Your safety", YES_NO,
         _SSRS_HINT, ask_if=any_ideation_signal),
    Step("ssrs3", "yesno", "Have you been thinking about how you might do this?", "Your safety", YES_NO,
         ask_if=lambda a: _yes(a, "ssrs2")),
    Step("ssrs4", "yesno", "Have you had these thoughts and had some intention of acting on them?", "Your safety",
         YES_NO, ask_if=lambda a: _yes(a, "ssrs2")),
    Step("ssrs5", "yesno", "Have you started to work out, or worked out, the details of how? Do you intend to carry out this plan?",
         "Your safety", YES_NO, ask_if=lambda a: _yes(a, "ssrs2")),
    Step("ssrs6", "yesno", "Have you ever done anything, started to do anything, or prepared to do anything to end your life?",
         "Your safety", YES_NO, ask_if=any_ideation_signal),
    Step("ssrs6_recent", "yesno", "Was that within the past three months?", "Your safety", YES_NO,
         ask_if=lambda a: _yes(a, "ssrs6")),
    Step("safe_now", "single", "Right now, are you safe?", "Your safety", ("Yes", "I'm not sure", "No"),
         ask_if=lambda a: _yes(a, "ssrs1") or _yes(a, "ssrs2") or asq_positive(a)),
    # Asked of everyone: gating it on "Anger" or the text engine missed honest people with a target and plan
    # (found by the simulated cohort, docs/SIMULATION_REPORT.md).
    Step("harm1", "yesno", "In the past month, have you had thoughts of seriously hurting someone else?",
         "Your safety", YES_NO),
    Step("harm2", "yesno", "Have you thought about who or how, or meant to act on it?", "Your safety", YES_NO,
         ask_if=lambda a: _yes(a, "harm1")),
]

CLOSING = [
    Step("strengths", "multi", "What has helped you get through hard times before?", "What keeps you going",
         ("People I love", "A pet", "Faith or spirituality", "Music, art or writing", "Exercise or being outdoors",
          "Goals or plans", "Therapy or a support group", "I'm not sure"), optional=True),
    Step("forward", "text", "Is there anything, even something small, you're looking forward to?", "What keeps you going",
         hint="A meal, a person, a show, a day out. Anything counts.", optional=True),
    Step("wants", "multi", "What kind of support would feel right for you?", "What keeps you going",
         ("Talk to someone right now", "Find a therapist or counsellor", "Things I can do on my own",
          "Help opening up to family or friends", "I just wanted to be heard"), optional=True),
    Step("anything_else", "text", "Is there anything else you'd like me to know?", "What keeps you going", optional=True),
]

ALL_STEPS = OPENING + LIFE + MOOD + WORRY + SAFETY + CLOSING
STEPS = {s.id: s for s in ALL_STEPS}


def ordered_plan(a: Answers) -> list[Step]:
    """Safety-first preemption. Strong signal: safety questions come next. Moderate signal:
    after life context (rapport first), still before the long mood/worry blocks."""
    if _RANK[text_label(a)] >= 2 or int(a.get("phq9", 0) or 0) > 0 or _yes(a, "harm1") or asq_positive(a):
        return OPENING + SAFETY + LIFE + MOOD + WORRY + CLOSING
    if any_ideation_signal(a) or harm_gate(a):
        return OPENING + LIFE + SAFETY + MOOD + WORRY + CLOSING
    return OPENING + LIFE + MOOD + SAFETY + WORRY + CLOSING


# ---------------------------------------------------------------------------
# Validation (trust boundary: answers come from the client)
# ---------------------------------------------------------------------------

def validate(raw: Any) -> Answers:
    if not isinstance(raw, dict):
        raise ValueError("answers must be an object")
    clean: Answers = {}
    for key, value in raw.items():
        step = STEPS.get(key)
        if step is None:
            raise ValueError(f"unknown question: {key}")
        if step.kind == "text":
            if not isinstance(value, str) or len(value) > MAX_TEXT:
                raise ValueError(f"{key}: text up to {MAX_TEXT} characters")
        elif step.kind in ("scale", "yesno"):
            if type(value) is not int or not 0 <= value < len(step.options):
                raise ValueError(f"{key}: option index out of range")
        elif step.kind == "single":
            if value not in step.options:
                raise ValueError(f"{key}: not one of the options")
        elif step.kind == "multi":
            if not isinstance(value, list) or len(value) > len(step.options) or any(v not in step.options for v in value):
                raise ValueError(f"{key}: invalid selection")
            value = list(dict.fromkeys(value))
        clean[key] = value
    return clean


# ---------------------------------------------------------------------------
# Agent turn
# ---------------------------------------------------------------------------

def next_step(a: Answers) -> Step | None:
    if crisis_confirmed(a):
        return None
    for step in ordered_plan(a):
        if step.id not in a and step.ask_if(a):
            return step
    return None


def progress(a: Answers) -> float:
    remaining = sum(1 for s in ordered_plan(a) if s.id not in a and s.ask_if(a))
    answered = len(a)
    return round(answered / max(answered + remaining, 1), 2)


def turn(raw_answers: Any) -> dict:
    a = validate(raw_answers)
    step = next_step(a)
    if step is not None:
        return {"done": False, "step": step.public(), "progress": progress(a)}
    from app.agents.checkin_plan import assess
    return {"done": True, "progress": 1.0, "result": assess(a)}

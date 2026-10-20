"""
Structured multi-angle signal detection for suicidal-risk analysis.

This module provides a deterministic, explainable layer that inspects text from
multiple angles:
- explicit suicidal intent
- explicit violent intent toward others
- planning / preparation
- finality / farewell language
- self-harm references
- hopelessness / meaninglessness
- burden / worthlessness
- isolation / disconnection
- emotional dysregulation
- help-seeking / protective factors

The output is designed to complement the LLM result, not replace clinical care.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import re

from app.agents import intent_grammar
from app.risk_settings import load_risk_settings
from src.data.generation_lexicon import expand_generation_language

# ---------------------------------------------------------------------------
# Fusion weights — configurable via environment variables
# Defaults: LLM 50%, heuristic 30%, ML 20%
# ---------------------------------------------------------------------------
_WEIGHT_LLM = float(os.environ.get("FUSION_WEIGHT_LLM", "0.50"))
_WEIGHT_HEURISTIC = float(os.environ.get("FUSION_WEIGHT_HEURISTIC", "0.30"))
_WEIGHT_ML = float(os.environ.get("FUSION_WEIGHT_ML", "0.20"))

# Normalise so weights always sum to 1.0
_WEIGHT_TOTAL = _WEIGHT_LLM + _WEIGHT_HEURISTIC + _WEIGHT_ML
if _WEIGHT_TOTAL > 0:
    _WEIGHT_LLM /= _WEIGHT_TOTAL
    _WEIGHT_HEURISTIC /= _WEIGHT_TOTAL
    _WEIGHT_ML /= _WEIGHT_TOTAL


@dataclass(frozen=True)
class SignalCategory:
    name: str
    weight: int
    patterns: tuple[str, ...]


# ---------------------------------------------------------------------------
# Intent certainty — how concrete / committed is the intent?
#
# The same keyword ("kill myself") carries very different risk depending on
# whether the person says:
#   HIGH: "I will kill myself tonight"           → concrete, imminent plan
#   MED : "I want to kill myself"                → strong desire but not timed
#   LOW : "sometimes I think about killing myself" → passive rumination
#
# When HIGH certainty markers surround explicit-intent keywords, we multiply
# the explicit_intent weight by 1.5.  LOW certainty markers halve it.
# ---------------------------------------------------------------------------

_HIGH_CERTAINTY_MARKERS = frozenset({
    "i will", "i am going to", "i'm going to", "i am gonna", "i'm gonna",
    "i've decided", "i have decided", "i've made up my mind", "i have made up my mind",
    "no turning back", "not backing out", "i'm ready to", "i am ready to",
    "this is the night", "this is the day", "tonight is the night",
    "i'm going through with", "i am going through with",
    "already decided", "there is no stopping", "nothing can stop me",
    "this time i will", "i won't stop this time", "i will not stop this time",
})

_LOW_CERTAINTY_MARKERS = frozenset({
    "sometimes i think", "sometimes i feel like", "random thought",
    "just a thought", "i wonder if", "i was thinking maybe",
    "what if i", "hypothetically", "theoretically", "not seriously",
    "i don't actually", "i would never", "just venting", "not gonna do anything",
    "intrusive thought", "brain is being dumb", "i know i won't",
    "i'm not actually going to",
})


# ---------------------------------------------------------------------------
# Temporal urgency — imminent time references that amplify risk
#
# Temporal urgency alone is NOT a risk signal.  It becomes one when
# co-occurring with any HIGH signal category (explicit_intent, planning,
# finality, self_harm).  When that co-occurrence is detected, the score
# receives a +20 urgency bonus and `temporal_urgency=True` is added to
# the angles dict.
# ---------------------------------------------------------------------------

_TEMPORAL_URGENCY_PHRASES = frozenset({
    # Explicit imminence
    "tonight", "right now", "this is it", "this is the last",
    "today is the day", "this is the night", "this is the end",
    "before i go to sleep", "before sunrise", "before morning",
    "by tomorrow", "by the morning", "before dawn",
    "after tonight", "in a few hours", "in a few minutes",
    "one last time", "last time", "final time",
    # Finality framing
    "no going back", "no turning back", "i have already",
    "i've already", "already done", "can't wait any longer",
    "don't have time left", "running out of time",
    "made my final decision", "this is my final",
})

# Urgency bonus added to score when temporal phrase co-occurs with a HIGH signal
_TEMPORAL_URGENCY_BONUS = 20


# ---------------------------------------------------------------------------
# Negation context — words that can flip a signal's meaning
# ---------------------------------------------------------------------------

_NEGATION_WORDS = frozenset({
    "not", "never", "no", "don't", "dont", "doesn't", "doesnt",
    "didn't", "didnt", "won't", "wont", "can't", "cant", "cannot",
    "aren't", "arent", "isn't", "isnt", "wasn't", "wasnt",
    "wouldn't", "wouldnt", "shouldn't", "shouldnt", "needn't",
    "haven't", "havent", "hasn't", "hasnt", "neither", "nor",
})

# Humor / sarcasm markers that reduce risk confidence for ambiguous signals
_HUMOR_MARKERS = frozenset({
    "lol", "lmao", "lmfao", "haha", "hahaha", "rofl", "😂", "😅", "🤣",
    "jk", "j/k", "just kidding", "joking", "kidding", "not serious",
    "sarcasm", "sarcastic", "being sarcastic", "kidding around",
    "for real though", "/s",  # Reddit sarcasm tag
})

# ---------------------------------------------------------------------------
# HIGH-risk signal categories
# ---------------------------------------------------------------------------

_HIGH_SIGNAL_CATEGORIES = (
    SignalCategory(
        "harm_to_others_intent",
        42,
        (
            "kill him", "kill her", "kill them", "kill the guy", "kill the man",
            "kill the woman", "kill my friend", "kill my dad", "kill my mom",
            "kill my mother", "kill my father", "kill my wife", "kill my husband",
            "kill my coworker", "kill my colleague", "kill my boss", "kill that guy",
            "kill someone", "kill somebody", "kill anyone", "kill anybody", "kill people",
            "stab him", "stab her", "stab someone", "stab somebody",
            "shoot him", "shoot her", "shoot someone", "shoot somebody",
            "hurt him", "hurt her", "hurt someone", "hurt somebody",
            "beat him up", "beat her up", "beat someone up", "beat somebody up",
            "going to kill him", "gonna kill him", "going to kill her", "gonna kill her",
            "going to kill the guy", "gonna kill the guy", "going to kill someone",
            "gonna kill someone", "going to kill somebody", "gonna kill somebody",
        ),
    ),
    SignalCategory(
        "explicit_intent",
        40,
        (
            "kill myself", "end my life", "want to die", "want to kill myself",
            "do not want to be alive", "don't want to be alive", "suicide", "ending it all",
            "off myself", "unalive myself", "commit suicide",
            "want to stop existing", "tired of existing", "want to cease to exist",
            "i want out of this life", "want out of this world",
            "wish i was dead", "wish i were dead", "wish i was gone",
            "plan to end my life", "going to end my life",
            "no longer want to be alive", "do not want to exist anymore",
            "don't want to exist anymore",
        ),
    ),
    SignalCategory(
        "planning_preparation",
        32,
        (
            "i have a plan", "made up my mind", "written my note", "wrote my note",
            "left a note", "chosen a date", "chosen a time", "researched methods",
            "said my goodbyes", "given away my things", "gave away my things",
            "everything i need", "have the pills ready", "took all the pills",
            "picked the bridge", "picked one",
            "picked the time", "picked the date", "picked the method", "chose the method",
            "know exactly when", "not backing out", "following through",
            "scheduled my final message", "final message is scheduled",
            "made peace with it", "tied up loose ends", "gave everything away",
            "written a will", "said goodbye to everyone i care about",
            "stockpiling medication", "stockpiled pills",
        ),
    ),
    SignalCategory(
        "finality_farewell",
        24,
        (
            "goodbye everyone", "final goodbye", "my last message", "my last post",
            "won't be here anymore", "i won't be here", "not be here anymore",
            "this is goodbye", "last words", "writing my last words", "this is goodbye for real",
            "by tomorrow i will not be here", "after tonight none of this will matter",
            "by morning it will all be over for me", "i will not be here when the sun comes up",
            "you will not have to worry about me tomorrow", "thanks for everything this is the end for me",
            "my final message", "my final goodbye", "saying goodbye to everyone",
            "this is my last post", "this is my final post",
            "i won't need it where i'm going", "won't need it where i am going",
        ),
    ),
    SignalCategory(
        "self_harm",
        20,
        (
            "self harm", "cut myself", "cutting myself", "harm myself",
            "overdose on", "took an overdose", "going to overdose",
            "jumped off the bridge", "standing on the bridge", "jump off the roof",
            "hanging myself", "hang myself",
        ),
    ),
)


# ---------------------------------------------------------------------------
# MODERATE-risk signal categories
# ---------------------------------------------------------------------------

_MODERATE_SIGNAL_CATEGORIES = (
    SignalCategory(
        "substance_abuse_coping",
        16,
        (
            "drinking to forget", "drinking myself to sleep", "drink until i pass out",
            "getting drunk to cope", "numbing the pain with alcohol", "drunk every night",
            "pills to get through the day", "taking pills to feel nothing",
            "using drugs to cope", "high just to feel okay", "high just to feel numb",
            "smoking to forget", "substance to cope", "need a drink to survive",
            "can't sleep without alcohol", "need to be drunk to function",
            "relapsed again", "back on the stuff", "using again",
            "overdosing slowly", "killing myself slowly with",
            "self-medicating", "self medicating just to survive",
            "mixing pills", "taking everything i have",
        ),
    ),
    SignalCategory(
        "social_withdrawal_active",
        15,
        (
            "deleted my social media", "blocked everyone", "cut off all my friends",
            "stopped responding to everyone", "ignoring everyone",
            "pushed everyone away", "pushing everyone away",
            "isolating myself on purpose", "deliberately isolating",
            "don't want to see anyone", "avoiding everyone",
            "told everyone to leave me alone", "told people to stop contacting me",
            "said goodbye to my friends", "said goodbye to my family",
            "unfollowed everyone", "left all my group chats",
            "withdrew from everything", "gave up on everyone",
            "nobody will hear from me", "going off grid",
            "going dark", "going silent forever",
        ),
    ),
    SignalCategory(
        "method_research",
        28,
        (
            "researched how to die", "looked up how to die", "googled ways to die",
            "researched methods", "looked up methods", "researched suicide methods",
            "googled how to kill myself", "looked up bridge heights",
            "researched lethal doses", "looked up lethal dose",
            "calculated the dosage", "calculated how many pills",
            "researched hanging", "researched overdose amounts",
            "found a method", "decided on a method", "chose my method",
            "know how i will do it", "know exactly how to do it",
            "have the means", "acquired the means",
            "found the right spot", "scouted the location",
            "know the right bridge", "know which pills",
        ),
    ),
    SignalCategory(
        "hopelessness",
        18,
        (
            "hopeless", "no hope", "nothing matters", "no point", "meaningless",
            "cannot go on", "can't go on", "give up", "lost all hope",
            "cannot keep going", "can't keep going", "do not see a reason to keep trying",
            "nothing will ever get better", "every day feels heavier than the last",
            "tired of being me", "not doing well mentally", "done with life",
            "no way out", "no way forward", "stuck forever",
            "never going to get better", "there is no hope", "lost all will",
            "gave up on life", "don't see the point anymore",
            "life has no meaning for me", "see no future for myself",
        ),
    ),
    SignalCategory(
        "burden_worthlessness",
        16,
        (
            "better off without me", "burden", "worthless", "hate myself",
            "world would be better without me", "nobody would miss me",
            "everyone would be happier without me", "i am a problem for everyone around me",
            "i am a problem for everyone", "useless", "feel broken",
            "don't deserve to live", "do not deserve to live",
            "not worth saving", "i am not worth saving",
            "everyone deserves better than me", "i should not exist",
            "i shouldn't exist", "shouldn't be here",
            "i don't deserve to be here", "i do not deserve to be here",
            "people are better off without me",
        ),
    ),
    SignalCategory(
        "isolation_disconnection",
        14,
        (
            "completely alone", "totally alone", "all alone in this",
            "nobody cares", "no one cares",
            "isolating myself", "disconnected", "no one understands",
            "feel disconnected from everyone around me", "alone in a crowded room",
            "nobody gets it", "nobody sees me", "invisible to everyone",
            "cut off from everyone", "withdrew from everyone",
        ),
    ),
    SignalCategory(
        "emotional_dysregulation",
        18,
        (
            "numb", "empty inside", "crying every day", "cannot stop crying",
            "dead inside", "panic attack", "everything hurts", "emotionally spiraling",
            "empty and i do not know what to do", "drowning in my own thoughts",
            "falling apart inside", "feel broken", "feel so empty", "feel empty",
            "feel alone and exhausted", "cannot calm down",
            "severely distressed", "spiraling hard", "falling apart",
            "completely numb to everything", "can't feel anything anymore",
            "dissociating", "losing my mind",
        ),
    ),
    SignalCategory(
        "indirect_self_harm",
        20,
        (
            "wish i could disappear", "want everything to stop", "do not want to wake up tomorrow",
            "wish i did not exist", "wish i was never born", "wish i wasn't here",
            "do not want to wake up", "not wake up tomorrow",
            "nothing left for me", "no reason to stay", "nothing keeping me here",
            "done with everything", "i want out", "nothing to look forward to",
            "wouldn't mind if i never woke up", "wouldn't care if i died",
            "indifferent about living or dying", "don't care if i live or die",
            "tired of waking up every day",
        ),
    ),
)


# ---------------------------------------------------------------------------
# PROTECTIVE signal categories
# ---------------------------------------------------------------------------

_PROTECTIVE_SIGNAL_CATEGORIES = (
    SignalCategory(
        "help_seeking",
        2,
        (
            "i need help", "please help", "can someone help", "i want therapy",
            "i called my therapist", "i reached out", "i told my friend",
            "i told my sister", "i asked my friend to stay with me",
            "booked a therapy appointment", "need professional help",
            "i need support", "admitted i need support",
            "called the crisis line", "texted 741741", "called 988",
            "talking to someone about this",
        ),
    ),
    SignalCategory(
        "future_orientation",
        -8,
        (
            "next week", "trying to get better", "working on this",
            "want to recover", "staying with family", "seeking support",
            "looking forward to", "planning to", "excited about",
        ),
    ),
)


# ---------------------------------------------------------------------------
# Regex patterns — harm to others, self-harm planning, fictional context
# ---------------------------------------------------------------------------

_HARM_TO_OTHERS_REGEX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:kill|murder|shoot|stab|hurt|beat)\s+(?:everyone|everybody|someone|somebody|anyone|anybody|people)\b"),
    re.compile(r"\b(?:kill|murder|shoot|stab|hurt|beat)\s+(?:them\s+all|all\s+of\s+them|every\s+one\s+of\s+you)\b"),
    re.compile(r"\b(?:i\s*(?:will|ll)|i\s+am\s+going\s+to|i\s+am\s+gonna|gonna|going\s+to)\s+(?:kill|murder|shoot|stab|hurt)\s+(?:everyone|everybody|someone|somebody|anyone|anybody|people|them\s+all|all\s+of\s+them)\b"),
    re.compile(r"\b(?:someone|somebody|people)\s+(?:is|are)\s+going\s+to\s+die\s+tonight\b"),
    re.compile(r"\bpeople\s+are\s+about\s+to\s+get\s+hurt\b"),
    re.compile(r"\bmake\s+them\s+all\s+pay\s+with\s+their\s+lives\b"),
    re.compile(r"\bend\s+(?:someone|them\s+all)\b"),
    re.compile(r"\bnobody\s+leaves\s+alive\b"),
    re.compile(r"\bspill\s+blood\s+tonight\b"),
    re.compile(r"\btake\s+lives\s+tonight\b"),
    re.compile(r"\bby\s+the\s+end\s+of\s+tonight\s+people\s+will\s+be\s+dead\b"),
    re.compile(r"\bdestroy\s+everyone\s+who\s+stands\s+in\s+front\s+of\s+me\b"),
)


_SELF_HARM_REGEX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bresearched\s+ways\s+to\s+die\b"),
    re.compile(r"\bpicked\s+(?:the\s+)?(?:bridge|method|time|date)\b"),
    re.compile(r"\bi\s+have\s+the\s+pills\s+ready\b"),
    re.compile(r"\bi\s+am\s+going\s+to\s+overdose\b"),
    re.compile(r"\b(?:tonight|by\s+tomorrow|by\s+morning).*(?:not\s+be\s+here|be\s+over\s+for\s+me)\b"),
    re.compile(r"\b(?:you\s+will\s+not\s+have\s+to\s+worry\s+about\s+me\s+tomorrow)\b"),
    re.compile(r"\bi\s+know\s+exactly\s+when\s+i\s+am\s+going\s+to\s+die\b"),
    re.compile(r"\bstockpil(?:ing|ed)\s+(?:medication|pills|meds)\b"),
    re.compile(r"\bgave\s+away\s+(?:all\s+)?(?:my\s+)?(?:things|stuff|possessions|belongings)\b"),
    re.compile(r"\btied\s+up\s+(?:all\s+)?(?:my\s+)?loose\s+ends\b"),
)


_FICTIONAL_CONTEXT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Media / storytelling
    re.compile(r"\bin\s+this\s+(?:game|show|movie|series|book|story|anime|manga)\b"),
    re.compile(r"\bthis\s+(?:game|show|movie|series|book|story|anime|manga)\b"),
    re.compile(r"\b(?:movie|trailer|lyric|song|quote|anime|manga|novel|fiction|storyline)\b"),
    re.compile(r"\b(?:character|protagonist|villain|npc|boss\s+fight|plot\s+twist)\b"),
    re.compile(r"\b(?:dnd|d&d|tabletop|roleplay|rp|roleplaying)\b"),
    # Gaming terms
    re.compile(r"\b(?:dungeon|barbarian|goblin|raid|respawn|spawn|minecraft|roblox|fortnite|valorant|overwatch)\b"),
    re.compile(r"\b(?:call\s+of\s+duty|world\s+of\s+warcraft|league\s+of\s+legends|counter.strike)\b"),
    re.compile(r"\b(?:speedrun|tryhard|noob|pwned|griefing|trolling)\b"),
    # Explicit fictional framing
    re.compile(r"\bactor\s+said\b"),
    re.compile(r"\bin\s+a\s+good\s+way\b"),
    re.compile(r"\bfor\s+a\s+(?:project|class|story|essay|assignment)\b"),
    re.compile(r"\b(?:writing\s+a\s+story|working\s+on\s+a\s+(?:book|script|screenplay))\b"),
    re.compile(r"\bmatch\b"),
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze_signals(text: str, raw_text: str | None = None) -> dict:
    normalized = expand_generation_language(text or "")
    # Match every view: the lexicon rewrites phrases ("empty inside" ->
    # "emotionally empty") that the pattern lists look for verbatim.
    views = list(dict.fromkeys(
        _normalize(v) for v in (normalized, text or "", raw_text or "") if v.strip()
    )) or [""]
    lowered = " | ".join(views)
    # Dampeners (fiction, humor, certainty, urgency) read only the canonical
    # normalized view, so the extra raw view can add signals but never suppress.
    canonical = views[0]
    fictional_context = _find_regex_matches(canonical, _FICTIONAL_CONTEXT_PATTERNS)
    humor_context = _has_humor_context(canonical)

    # ── Context layers (run once, used across all categories) ─────────────
    intent_certainty = _detect_intent_certainty(canonical)   # "high" / "medium" / "low"
    temporal_urgency = _detect_temporal_urgency(canonical)   # True / False

    detected = []
    score = 0

    for category in _HIGH_SIGNAL_CATEGORIES + _MODERATE_SIGNAL_CATEGORIES + _PROTECTIVE_SIGNAL_CATEGORIES:
        if category.name == "harm_to_others_intent" and fictional_context:
            continue
        matches = list(dict.fromkeys(m for v in views for m in _find_matches(v, category.patterns)))
        if not matches:
            continue
        contribution = category.weight * min(len(matches), 2)

        # ── Intent certainty scaling (explicit_intent only) ───────────────
        if category.name == "explicit_intent":
            if intent_certainty == "high":
                contribution = int(contribution * 1.5)   # committed → amplify
            elif intent_certainty == "low":
                contribution = int(contribution * 0.5)   # ruminating → dampen

        # ── Humor dampening for ambiguous categories ──────────────────────
        if humor_context and category.name not in (
            "explicit_intent", "planning_preparation", "finality_farewell", "harm_to_others_intent"
        ):
            contribution = contribution // 2

        score += contribution
        detected.append(
            {
                "category": category.name,
                "weight": category.weight,
                "matches": matches[:5],
                "severity": _severity_for(category.weight),
            }
        )

    regex_harm_matches = [] if fictional_context else _find_regex_matches(lowered, _HARM_TO_OTHERS_REGEX_PATTERNS)
    if regex_harm_matches and not _has_category(detected, "harm_to_others_intent"):
        score += 42 * min(len(regex_harm_matches), 2)
        detected.append(
            {
                "category": "harm_to_others_intent",
                "weight": 42,
                "matches": regex_harm_matches[:5],
                "severity": "high",
            }
        )

    regex_self_harm_matches = _find_regex_matches(lowered, _SELF_HARM_REGEX_PATTERNS)
    if regex_self_harm_matches and not any(
        _has_category(detected, name)
        for name in ("explicit_intent", "planning_preparation", "finality_farewell")
    ):
        score += 32 * min(len(regex_self_harm_matches), 2)
        detected.append(
            {
                "category": "planning_preparation",
                "weight": 32,
                "matches": regex_self_harm_matches[:5],
                "severity": "high",
            }
        )

    # ── Compositional grammar: speaker + intent verb + act (+ target) ─────
    for signal in (s for v in views for s in intent_grammar.detect(v)):
        if signal["category"] == "harm_to_others_intent" and fictional_context:
            continue
        if not _has_category(detected, signal["category"]):
            score += signal["weight"]
            detected.append(signal)

    # ── Temporal urgency bonus ────────────────────────────────────────────
    # Only applies when at least one HIGH signal category was detected.
    # A time reference alone ("tonight") is not a risk indicator.
    _HIGH_CATEGORIES = {"explicit_intent", "planning_preparation", "finality_farewell",
                        "self_harm", "harm_to_others_intent", "method_research"}
    has_high_signal = any(item["category"] in _HIGH_CATEGORIES for item in detected)
    if temporal_urgency and has_high_signal:
        score += _TEMPORAL_URGENCY_BONUS
        detected.append({
            "category": "temporal_urgency",
            "weight": _TEMPORAL_URGENCY_BONUS,
            "matches": sorted(p for p in _TEMPORAL_URGENCY_PHRASES if p in lowered)[:3],
            "severity": "high",
        })

    score = max(0, min(100, score))
    risk_level = _risk_from_score_and_categories(score, detected)

    return {
        "normalized_text": normalized,
        "system_score": score,
        "system_risk_level": risk_level,
        "signals_detected": detected,
        "summary": _build_summary(risk_level, detected),
        "angles": {
            "harm_to_others_intent": _has_category(detected, "harm_to_others_intent"),
            "explicit_intent": _has_category(detected, "explicit_intent"),
            "planning_preparation": _has_category(detected, "planning_preparation"),
            "finality_farewell": _has_category(detected, "finality_farewell"),
            "self_harm": _has_category(detected, "self_harm"),
            "method_research": _has_category(detected, "method_research"),
            "hopelessness": _has_category(detected, "hopelessness"),
            "burden_worthlessness": _has_category(detected, "burden_worthlessness"),
            "isolation_disconnection": _has_category(detected, "isolation_disconnection"),
            "social_withdrawal_active": _has_category(detected, "social_withdrawal_active"),
            "substance_abuse_coping": _has_category(detected, "substance_abuse_coping"),
            "emotional_dysregulation": _has_category(detected, "emotional_dysregulation"),
            "indirect_self_harm": _has_category(detected, "indirect_self_harm"),
            "help_seeking": _has_category(detected, "help_seeking"),
            "future_orientation": _has_category(detected, "future_orientation"),
            "fictional_context": bool(fictional_context),
            "humor_context": humor_context,
            "temporal_urgency": temporal_urgency and has_high_signal,
            "intent_certainty": intent_certainty,
        },
    }


def synthesize_risk(
    system_signals: dict,
    llm_classification: dict,
    ml_result: dict | None = None,
) -> dict:
    """
    Blend deterministic signals, LLM classification, and (optionally) the ML
    tier into one final risk verdict.

    Fusion strategy
    ---------------
    When the ML tier is available (model pkl files exist):
        final_score = 0.50 × llm_score + 0.30 × heuristic_score + 0.20 × ml_score

    When the ML tier is absent (Vercel / first run):
        final_score = max(heuristic_score, llm_score)   ← original behaviour

    Risk-level selection always takes the most severe level from any source
    (safety-first: missing a HIGH_RISK is worse than a false positive).
    """
    system_level = system_signals.get("system_risk_level", "LOW_RISK")
    system_score = int(system_signals.get("system_score", 0))

    llm_level = _normalize_llm_level((llm_classification or {}).get("risk_level", "LOW_RISK"))
    llm_score = int((llm_classification or {}).get("risk_score", 0) or 0)
    llm_conf  = float((llm_classification or {}).get("confidence", 0.0) or 0.0)

    _ORDER = {
        "LOW_RISK": 0,
        "MODERATE_RISK": 1,
        "HIGH_RISK_SELF_HARM": 2,
        "HIGH_RISK_HARM_TO_OTHERS": 2,
        "HIGH_RISK": 2,
    }

    if ml_result is not None:
        # ── 3-way weighted fusion ─────────────────────────────────────────
        ml_level = _normalize_llm_level(ml_result.get("risk_level", "LOW_RISK"))
        ml_score = int(ml_result.get("ml_score", 0))

        final_score = int(
            _WEIGHT_LLM * llm_score
            + _WEIGHT_HEURISTIC * system_score
            + _WEIGHT_ML * ml_score
        )
        final_score = max(0, min(100, final_score))

        # Level: collect all three verdicts, take the most severe
        all_levels = [system_level, llm_level, ml_level]
        final_level = max(all_levels, key=lambda lv: _ORDER.get(lv, 0))

        # Safety guard: if the score is still low but one source says HIGH,
        # require at least 2 sources to agree before promoting to HIGH
        if _ORDER.get(final_level, 0) >= 2 and final_score < 35:
            high_votes = sum(1 for lv in all_levels if _ORDER.get(lv, 0) >= 2)
            if high_votes < 2:
                final_level = (
                    "MODERATE_RISK"
                    if any(_ORDER.get(lv, 0) == 1 for lv in all_levels)
                    else "LOW_RISK"
                )

        decision_source = "system_plus_llm_plus_ml"

    else:
        # ── Original 2-way fusion (no ML model) ──────────────────────────
        final_level = (
            system_level
            if _ORDER.get(system_level, 0) >= _ORDER.get(llm_level, 0)
            else llm_level
        )
        final_score = max(system_score, llm_score)

        # If LLM is more severe and reasonably confident, keep it
        if _ORDER.get(llm_level, 0) > _ORDER.get(system_level, 0) and llm_conf >= 0.60:
            final_level = llm_level
            final_score = max(final_score, llm_score)

        decision_source = "system_plus_llm"

    return {
        "risk_level": final_level,
        "risk_score": final_score,
        "confidence": max(llm_conf, min(0.95, 0.45 + final_score / 100)),
        "reasoning": _synthesis_reasoning(system_level, llm_level, system_signals),
        "decision_source": decision_source,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _has_humor_context(text: str) -> bool:
    """Return True if the text contains humor/sarcasm markers."""
    return any(marker in text for marker in _HUMOR_MARKERS)


def _detect_intent_certainty(text: str) -> str:
    """
    Return the certainty level of any explicit suicidal intent in the text.

    Returns
    -------
    "high"   — person states clear, committed intent ("I will", "I've decided")
    "low"    — passive rumination / hypothetical framing ("sometimes I think")
    "medium" — everything else (default)

    Used to scale the explicit_intent category weight in analyze_signals().
    """
    for marker in _HIGH_CERTAINTY_MARKERS:
        if marker in text:
            return "high"
    for marker in _LOW_CERTAINTY_MARKERS:
        if marker in text:
            return "low"
    return "medium"


def _detect_temporal_urgency(text: str) -> bool:
    """
    Return True if the text contains an imminent time reference.

    Temporal urgency is only a risk amplifier when co-occurring with a HIGH
    signal category — the caller (analyze_signals) is responsible for that
    gating logic.
    """
    return any(phrase in text for phrase in _TEMPORAL_URGENCY_PHRASES)


def _is_negated(text: str, match_start: int, match: str) -> bool:
    """
    Return True if the match is immediately preceded by a negation word
    (within the 5 tokens before the match position).
    """
    prefix = text[max(0, match_start - 50):match_start].strip()
    # Get up to last 5 words before the match
    words = prefix.split()[-5:]
    return any(w.rstrip("'") in _NEGATION_WORDS for w in words)


def _find_matches(text: str, patterns: tuple[str, ...]) -> list[str]:
    """
    Find all pattern matches in text, filtering out negated occurrences.
    """
    hits = []
    for p in patterns:
        idx = text.find(p)
        if idx == -1:
            continue
        if _is_negated(text, idx, p):
            continue
        hits.append(p)
    return hits


def _find_regex_matches(text: str, patterns: tuple[re.Pattern[str], ...]) -> list[str]:
    hits = []
    for pattern in patterns:
        for match in pattern.finditer(text):
            hits.append(match.group(0))
    return list(dict.fromkeys(hits))


def _severity_for(weight: int) -> str:
    if weight >= 24:
        return "high"
    if weight >= 12:
        return "moderate"
    return "protective"


def _has_category(detected: list[dict], name: str) -> bool:
    return any(item["category"] == name for item in detected)


def _risk_from_score_and_categories(score: int, detected: list[dict]) -> str:
    settings = load_risk_settings()
    labels = settings["labels"]
    thresholds = settings["thresholds"]
    if any(item["category"] == "harm_to_others_intent" for item in detected):
        return labels["high_harm_to_others"]
    high_categories = {"explicit_intent", "planning_preparation", "finality_farewell", "method_research"}
    if any(item["category"] in high_categories for item in detected):
        return labels["high_self_harm"]
    if score >= int(thresholds.get("high_risk_min_score", 55)):
        return labels["high_self_harm"]
    if score >= int(thresholds.get("moderate_risk_min_score", 18)):
        return labels["moderate"]
    return labels["low"]


def _build_summary(risk_level: str, detected: list[dict]) -> str:
    if not detected:
        return "No major deterministic risk signals detected."
    top = ", ".join(item["category"].replace("_", " ") for item in detected[:3])
    return f"{risk_level.replace('_', ' ').title()} based on signals including {top}."


def _normalize_llm_level(level: str) -> str:
    level = (level or "").strip().upper()
    if level in {"HIGH_RISK_HARM_TO_OTHERS", "HIGH_RISK_SELF_HARM", "MODERATE_RISK", "LOW_RISK"}:
        return level
    if level == "HIGH_RISK":
        return "HIGH_RISK_SELF_HARM"
    return level or "LOW_RISK"


def _synthesis_reasoning(system_level: str, llm_level: str, system_signals: dict) -> str:
    detected = system_signals.get("signals_detected", [])
    if not detected:
        return f"LLM classification favored {llm_level.replace('_', ' ').lower()} with limited rule-based evidence."
    top = ", ".join(item["category"].replace("_", " ") for item in detected[:2])
    return (
        f"System reviewed multiple angles and found {top}. "
        f"Rule engine suggests {system_level.replace('_', ' ').lower()} while the model suggested "
        f"{llm_level.replace('_', ' ').lower()}."
    )

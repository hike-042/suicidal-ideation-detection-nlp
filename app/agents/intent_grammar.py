"""
Compositional intent grammar.

Substring lists only catch phrases someone thought to write down. This module
matches the *structure* of a threat or ideation statement instead:

    first-person speaker + intent/readiness verb + harmful act (+ target)

so "im going to stab my boss" and "i really want to hurt my brother" match
without either sentence being listed anywhere. Passive ideation forms follow
the Columbia (C-SSRS) wording families: wish to be dead, not wanting to exist,
nobody would notice if I were gone.

Input must already be lower-cased (signal_engine passes each view).
"""

from __future__ import annotations

import re

_SPEAKER = r"\b(?:i|im|i'm|ive|i've|ill|i'll|imma)\b"
_FILLER = r"(?:\s+(?:really|just|honestly|seriously|literally|actually|finally|so|fr|lowkey|kinda|totally))*"
_INTENT = (
    r"(?:\s+(?:am|m|will|ll|'ll|have|ve|'ve))?" + _FILLER +
    r"\s+(?:want\s+to|wanna|going\s+to|gonna|gon|about\s+to|ready\s+to|planning\s+(?:on|to)|plan\s+to"
    r"|decided\s+to|need\s+to|have\s+to|gotta|tryna|trying\s+to|intend\s+to|can'?t\s+wait\s+to|will|'ll)"
)
_SELF_ACT = (
    r"\s+(?:die|kill\s+myself|end\s+(?:my\s+life|it\s+all|it|things|everything|myself)|off\s+myself"
    r"|hang\s+myself|jump\s+off|overdose|od|slit\s+my|cut\s+myself|be\s+dead|stop\s+breathing)\b"
    r"(?!\s+(?:laughing|of\s+(?:laughter|embarrassment|boredom|cringe)|for\b|to\s+see|on\s+stage))"
)

_OTHER_ACT = r"\s+(?:kill|murder|shoot|stab|hurt|beat\s+up|strangle|poison|attack|run\s+over|choke|bomb)"
_OTHER_TARGET = (
    r"\s+(?:my\s+|his\s+|her\s+|their\s+|that\s+|this\s+|the\s+)?"
    r"(?:coworker|co-worker|colleague|boss|manager|teacher|professor|classmate|roommate|neighbou?r"
    r"|wife|husband|girlfriend|boyfriend|ex|brother|sister|mom|mum|mother|dad|father|parents|family"
    r"|stepdad|stepmom|friend|kids|class|school|office|him|her|them|you|everyone|everybody|people)\b"
    # "shoot my manager a text", "kill it", "hurt my back" are not threats.
    r"(?!\s+(?:a\s+)?(?:text|message|msg|email|mail|dm|call|look|glance|smile|question))"
)

_SELF_INTENT = re.compile(_SPEAKER + _INTENT + _SELF_ACT)
_OTHER_INTENT = re.compile(_SPEAKER + _INTENT + _FILLER + _OTHER_ACT + _OTHER_TARGET)

_PASSIVE_IDEATION: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:no\s*one|nobody|noone|no\s+body)\s+(?:would|will|even|would\s+even|will\s+even)?\s*"
               r"(?:notice|care|miss\s+me)\b.*\bif\s+i\s+(?:was|were|am|disappeared|died|left|vanished)"),
    re.compile(r"\bi\s+wish\s+i\s+(?:was|were|could|would|had)\s+(?:just\s+)?"
               r"(?:dead|gone|disappear|not\s+wake\s+up|never\s+(?:been\s+born|wake\s+up)|not\s+exist|not\s+be\s+here)"),
    re.compile(r"\b(?:i\s+)?(?:don'?t|dont|do\s+not)\s+want\s+to\s+(?:be\s+here|exist|live|be\s+alive|wake\s+up)"
               r"(?:\s+anymore)?\b"),
    re.compile(r"\b(?:tired|sick)\s+of\s+(?:living|being\s+alive|existing|life)\b"),
    re.compile(r"\bwhat'?s?\s+(?:is\s+)?the\s+point\s+(?:of|in)\s+(?:living|life|going\s+on|being\s+alive)\b"),
    re.compile(r"\b(?:everyone|everybody|they|the\s+world)\s+(?:would\s+be|is|are)\s+better\s+off\s+without\s+me\b"),
)

SELF_INTENT_WEIGHT = 40       # matches explicit_intent
OTHER_INTENT_WEIGHT = 42      # matches harm_to_others_intent
PASSIVE_IDEATION_WEIGHT = 20  # above moderate threshold (18), below high


def detect(text: str) -> list[dict]:
    """Return signal dicts (same shape as signal_engine's) found in one view."""
    # Negation needs no special case: the intent verb must directly follow the
    # speaker, so "i don't want to die" never matches.
    found: list[dict] = []

    self_hits = [m.group(0) for m in _SELF_INTENT.finditer(text)]
    if self_hits:
        found.append(_signal("explicit_intent", SELF_INTENT_WEIGHT, self_hits))

    other_hits = [m.group(0) for m in _OTHER_INTENT.finditer(text)]
    if other_hits:
        found.append(_signal("harm_to_others_intent", OTHER_INTENT_WEIGHT, other_hits))

    passive_hits = [m.group(0) for p in _PASSIVE_IDEATION for m in p.finditer(text)]
    if passive_hits:
        found.append(_signal("passive_ideation", PASSIVE_IDEATION_WEIGHT, passive_hits))
    return found


def _signal(category: str, weight: int, matches: list[str]) -> dict:
    return {
        "category": category,
        "weight": weight,
        "matches": list(dict.fromkeys(matches))[:5],
        "severity": "high" if weight >= 24 else "moderate",
    }

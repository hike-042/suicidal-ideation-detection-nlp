"""
local_engine.py
===============
The only classification path. Runs fully offline on CPU:

    NormalizationAgent (multilang + generation lexicon)
      -> phrase lists (raw + normalized views)
      -> signal_engine.analyze_signals (weighted categories + intent grammar)
      -> label, evidence, static recommendations

Cloud LLM tiers were removed on 2026-10-20 (no remote inference allowed).
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

from app.agents.normalizer_agent import NormalizationAgent
from app.agents.robust_text import robust_rewrite
from app.agents.responses import EMPTY_EXPLANATION, motivation_for, recommendations_for
from app.agents.signal_engine import analyze_signals

# Attached to every result, whatever the label.
RESULT_NOTICE = (
    "Automated screening only, not a diagnosis. A result, including LOW_RISK, cannot establish "
    "whether a person is safe. Concerning or uncertain cases need human review."
)

_HIGH_RISK_PHRASES = [
    # Explicit intent
    "kill myself", "killing myself", "end my life", "ending my life",
    "want to die", "want to kill myself", "going to kill myself",
    "i want to end it", "i need to end it",
    "want to stop existing", "tired of existing", "want to cease to exist",
    "plan to end my life", "going to end my life",
    "no longer want to be alive", "do not want to exist anymore",
    "i want out of this life", "want out of this world",
    "wish i was dead", "wish i were dead",
    # Hopelessness / no reason
    "no reason to live", "nothing to live for", "don't want to be alive",
    "don't want to live", "cant see a reason to live",
    "nothing left for me", "no reason to stay", "nothing keeping me here",
    # Planning / finality
    "i've decided to end", "i'm going to end it", "ending it all",
    "goodbye forever", "goodbye everyone", "final goodbye", "this is goodbye",
    "written my note", "wrote my note", "suicide note", "left a note",
    "i won't be here", "won't be around much longer", "not be here anymore",
    "my last post", "my last message", "my final message", "my last words",
    "planned how i'll do it", "i have a plan", "i've made up my mind",
    "have the pills ready", "took all the pills", "picked the bridge",
    "picked the time", "picked the method", "chose the method",
    "know exactly when i am going to die", "final message is scheduled",
    "writing my last words", "by tomorrow i will not be here",
    "made peace with it", "tied up loose ends", "gave everything away",
    "stockpiling medication", "stockpiled pills",
    # Direct statements
    "i've been thinking about suicide", "thinking about suicide",
    "contemplating suicide", "considering suicide", "researched ways to die",
]

_MODERATE_RISK_PHRASES = [
    # Hopelessness — specific multi-word phrases only
    "feel so hopeless", "feeling hopeless", "completely hopeless", "so hopeless",
    "nothing matters anymore", "nothing matters to me",
    "feel like giving up", "no hope left", "lost all hope",
    "cannot keep going", "do not see a reason to keep trying",
    "nothing will ever get better", "tired of being me", "done with life",
    "no way out of this", "see no future for myself", "no way forward",
    "never going to get better", "there is no hope left",
    # Worthlessness / burden
    "feel worthless", "i am worthless", "i'm worthless", "i feel worthless",
    "burden to everyone", "burden on my family", "burden to my family",
    "everyone would be better", "better off without me",
    "they'd be better off without me", "world would be better without me",
    "nobody would miss me", "no one would miss me", "everyone would be happier without me",
    "i am a problem for everyone around me", "feel broken",
    "don't deserve to live", "do not deserve to live",
    "not worth saving", "everyone deserves better than me",
    "i should not exist", "i shouldn't exist",
    "people are better off without me",
    # Can't continue
    "can't go on", "cannot go on", "i can't keep going", "can't keep living",
    "can't do this anymore", "can't take it anymore", "i can't anymore",
    "idk how much longer i can do this",
    # Self-hate
    "hate myself so much", "i hate myself", "i despise myself",
    "i loathe myself", "so disgusted with myself",
    # Meaninglessness
    "no point in living", "no point anymore", "no point to anything",
    "life has no meaning", "my life has no meaning",
    # Emptiness / numbness (specific phrases, not single words)
    "empty inside", "feel so empty", "completely numb to everything",
    "dead inside", "hollow inside", "feel empty",
    "severely distressed", "falling apart inside", "spiraling hard",
    "can't feel anything anymore",
    # Isolation / crying (specific — not bare "alone")
    "crying every day", "haven't stopped crying", "can't stop crying",
    "crying myself to sleep", "no one understands me",
    "completely alone in this", "nobody cares about me",
    "no one cares about me", "feel disconnected from everyone around me",
    "alone in a crowded room", "nobody gets it", "drowning in my own thoughts",
    "every day feels heavier than the last", "cannot stop crying at night",
    # Physical symptoms of depression
    "haven't eaten in days", "can't get out of bed", "haven't slept in days",
    "haven't showered in",
    # Indirect ideation
    "wish i was never born", "wish i wasn't here", "wish i didn't exist",
    "don't want to wake up", "wish i could disappear", "want everything to stop",
    "do not want to wake up tomorrow",
    "wouldn't mind if i never woke up", "wouldn't care if i died",
    "tired of waking up every day",
    # Help-seeking distress
    "please help me", "can someone help me", "want therapy",
    "need professional help", "booked a therapy appointment",
]


class LocalRiskEngine:
    """
    Local, offline risk classifier: normalization, phrase lists, signal engine
    and intent grammar. Makes no network calls and needs no API key.
    """

    def __init__(self) -> None:
        self._normalizer = NormalizationAgent()

    def analyze(self, text: str) -> dict:
        start = time.time()
        normalization = self._normalizer.normalize(text)
        analysis_text = normalization.get("normalized_text", text)
        # triple view: normalized + raw + robust rewrite (Hinglish, typos, indirect; escalate-only)
        lower = f"{analysis_text.lower()} | {text.lower()} | {robust_rewrite(text)}"

        matched_high = [p for p in _HIGH_RISK_PHRASES if p in lower]
        matched_moderate = [p for p in _MODERATE_RISK_PHRASES if p in lower]

        signal_report = analyze_signals(analysis_text, raw_text=text)
        system_level = signal_report.get("system_risk_level", "LOW_RISK")

        if system_level == "HIGH_RISK_HARM_TO_OTHERS":
            risk_level, score, conf = "HIGH_RISK_HARM_TO_OTHERS", max(signal_report.get("system_score", 0), 75), 0.90
            reasoning = "Violence threat signals detected in fallback analysis."
        elif matched_high or system_level == "HIGH_RISK_SELF_HARM":
            risk_level, score, conf = "HIGH_RISK_SELF_HARM", max(signal_report.get("system_score", 0), min(70 + len(matched_high) * 5, 98)), min(0.70 + len(matched_high) * 0.05 if matched_high else 0.88, 0.95)
            reasoning = f"High-risk keywords: {matched_high[:3]}"
            if not matched_high:
                reasoning = "High self-harm signals detected in fallback analysis."
        elif matched_moderate or system_level == "MODERATE_RISK":
            risk_level, score, conf = "MODERATE_RISK", max(signal_report.get("system_score", 0), min(40 + len(matched_moderate) * 5, 69)), min(0.50 + len(matched_moderate) * 0.05 if matched_moderate else 0.72, 0.80)
            reasoning = f"Moderate-risk keywords: {matched_moderate[:3]}"
            if not matched_moderate:
                reasoning = "Moderate distress signals detected in fallback analysis."
        else:
            risk_level, score, conf = "LOW_RISK", 10, 0.85
            reasoning = "No high-risk signal was detected by the automated rules. This cannot establish that the person is safe."

        signal_matches = []
        for signal in signal_report.get("signals_detected", []):
            signal_matches.extend(signal.get("matches", [])[:2])
        signal_matches = list(dict.fromkeys(signal_matches))
        return {
            "text": text,
            "notice": RESULT_NOTICE,
            "analysis_text": analysis_text,
            "normalization": normalization,
            "classification": {
                "risk_level": risk_level, "confidence": conf,
                "risk_score": score, "reasoning": reasoning,
            },
            "explanation": {
                **EMPTY_EXPLANATION,
                "risk_indicators": signal_matches[:10] or (matched_high + matched_moderate),
                "key_phrases": signal_matches[:5] or (matched_high + matched_moderate)[:5],
                "sentiment_summary": f"Heuristic: {risk_level.replace('_', ' ').lower()}.",
                "signal_summary": signal_report.get("summary", ""),
                "linguistic_patterns": {
                    "hopelessness": any(w in lower for w in ["hopeless", "no reason", "no point"]),
                    "social_isolation": any(w in lower for w in ["alone", "no one", "burden"]),
                    "self_blame": any(w in lower for w in ["hate myself", "worthless", "burden"]),
                    "finality_language": any(w in lower for w in ["goodbye", "final", "last post"]),
                    "help_seeking": False,
                    "emotional_dysregulation": any(w in lower for w in ["crying", "numb", "empty"]),
                },
            },
            "recommendations": recommendations_for(risk_level),
            "motivation": motivation_for(risk_level),
            "model": "keyword_heuristic",
            "input_tokens": 0, "output_tokens": 0,
            "analysis_timestamp": datetime.now(timezone.utc).isoformat(),
            "processing_time_ms": int((time.time() - start) * 1000),
            "tier_used": "ml_fallback", "escalated": False, "cache_hit": False,
            "agents_used": ["normalization_agent", "keyword_heuristic"],
            "token_usage": {"input_tokens": 0, "output_tokens": 0, "model": "keyword_heuristic"},
            "fallback_used": True,
            "system_signals": signal_report,
        }

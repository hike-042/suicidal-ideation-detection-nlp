"""
Static response templates for the local classifier.

Moved verbatim from the deleted LLM modules (unified_agent, motivation_agent)
so classification needs no network access. Wording changes belong in a
separate, reviewed commit.
"""

from __future__ import annotations

EMPTY_EXPLANATION = {
    "risk_indicators": [],
    "protective_factors": [],
    "linguistic_patterns": {
        "hopelessness": False, "social_isolation": False, "self_blame": False,
        "finality_language": False, "help_seeking": False,
        "emotional_dysregulation": False,
    },
    "sentiment_summary": "Analysis unavailable.",
    "key_phrases": [],
}


def recommendations_for(risk_level: str) -> dict:
    """Static recommendations per risk level."""
    if risk_level == "HIGH_RISK_HARM_TO_OTHERS":
        resources = [
            {"name": "Emergency Services", "contact": "911 / local emergency number",
             "description": "Immediate emergency response for imminent violent threats.", "type": "hotline"},
            {"name": "Local Law Enforcement / Crisis Intervention", "contact": "Local authority contact",
             "description": "Use when there is an imminent threat to another person.", "type": "hotline"},
        ]
        return {
            "immediate_action": "Treat as an imminent violence threat. Contact emergency services and escalate immediately.",
            "resources": resources,
            "recommended_response_tone": "Calm, direct, safety-focused, and urgent.",
            "platform_action": "Escalate to trust & safety and emergency escalation workflow immediately.",
            "follow_up": "Preserve evidence, alert the proper safety team, and do not treat as low-risk content.",
        }
    if risk_level in {"HIGH_RISK", "HIGH_RISK_SELF_HARM"}:
        resources = [
            {"name": "988 Suicide & Crisis Lifeline", "contact": "988",
             "description": "Free 24/7 crisis support.", "type": "hotline"},
            {"name": "Crisis Text Line", "contact": "Text HOME to 741741",
             "description": "Free 24/7 text-based support.", "type": "text"},
            {"name": "IASP Crisis Centres",
             "contact": "https://www.iasp.info/resources/Crisis_Centres/",
             "description": "International crisis centre directory.", "type": "website"},
        ]
        return {
            "immediate_action": "Contact emergency services or a crisis hotline immediately.",
            "resources": resources,
            "recommended_response_tone": "Empathetic, non-judgmental, urgent.",
            "platform_action": "Escalate to trust & safety team immediately.",
            "follow_up": "Monitor closely; check in within 24 hours.",
        }
    if risk_level == "MODERATE_RISK":
        resources = [
            {"name": "BetterHelp", "contact": "https://www.betterhelp.com",
             "description": "Online therapy with licensed counselors.", "type": "website"},
            {"name": "NAMI Helpline", "contact": "1-800-950-6264",
             "description": "Support and referrals for mental health.", "type": "hotline"},
            {"name": "988 Lifeline", "contact": "988",
             "description": "Available for non-crisis emotional distress too.", "type": "hotline"},
        ]
        return {
            "immediate_action": "Share mental health resources and offer a supportive message.",
            "resources": resources,
            "recommended_response_tone": "Warm and encouraging without minimising experience.",
            "platform_action": "Flag for human moderator review.",
            "follow_up": "Monitor for escalation over 48–72 hours.",
        }
    # LOW_RISK: no high-risk signal detected. This is NOT a statement that the person is safe.
    return {
        "immediate_action": (
            "The automated rules found no high-risk signal in this text. That cannot establish "
            "whether the person is safe; if anything else raises concern, follow your usual review process."
        ),
        "resources": [
            {"name": "Tele-MANAS (India)", "contact": "14416",
             "description": "Free, 24x7 mental health support line.", "type": "hotline"},
            {"name": "IASP Crisis Centres",
             "contact": "https://www.iasp.info/resources/Crisis_Centres/",
             "description": "International crisis centre directory.", "type": "website"},
        ],
        "recommended_response_tone": "Neutral and open; do not assume everything is fine.",
        "platform_action": "No automated escalation. Human judgement still applies.",
        "follow_up": "Reassess if new messages or context appear.",
    }


def motivation_for(risk_level: str) -> dict:
        """Hard-coded fallback used when the API is unavailable."""
        if risk_level == "HIGH_RISK_HARM_TO_OTHERS":
            return {
                "empathy_message": (
                    "This message suggests a serious risk of harm to another person. "
                    "The priority is immediate safety and urgent escalation."
                ),
                "hope_message": (
                    "A dangerous situation can still be interrupted quickly when the right emergency response happens now."
                ),
                "coping_strategies": [
                    {
                        "technique": "Immediate Escalation",
                        "description": "Contact emergency services or the responsible safety authority right now.",
                        "duration": "Right now",
                    }
                ],
                "immediate_grounding": "Prioritize immediate safety. Do not treat this as a routine wellness case.",
                "affirmations": ["Safety comes first"],
                "daily_wellness_tips": ["Escalate to emergency response immediately"],
                "professional_message": (
                    "This content requires an urgent safety intervention path, not a routine supportive response."
                ),
                "crisis_reminder": "If there is an imminent threat to another person, contact emergency services now.",
                "model": "fallback",
                "input_tokens": 0,
                "output_tokens": 0,
                "processing_time_ms": 0,
            }

        if risk_level in {"HIGH_RISK", "HIGH_RISK_SELF_HARM"}:
            return {
                "empathy_message": (
                    "I hear you, and what you're feeling is completely real. "
                    "Your pain matters deeply, and you don't have to face this alone. "
                    "Reaching out — even in this small way — already shows courage."
                ),
                "hope_message": (
                    "Recovery is genuinely possible. Research shows that most people "
                    "who receive the right support go on to live fulfilling lives — "
                    "your situation is not permanent, even when it feels that way."
                ),
                "coping_strategies": [
                    {
                        "technique": "Box Breathing",
                        "description": "Inhale slowly for 4 counts, hold for 4, exhale for 4, hold for 4. Repeat 4 times.",
                        "duration": "2 minutes",
                    },
                    {
                        "technique": "5-4-3-2-1 Grounding",
                        "description": "Name 5 things you can see, 4 you can touch, 3 you can hear, 2 you can smell, 1 you can taste.",
                        "duration": "3 minutes",
                    },
                    {
                        "technique": "Reach Out Now",
                        "description": "Call or text 988. A real, trained person will answer immediately. You are not a burden.",
                        "duration": "Right now",
                    },
                    {
                        "technique": "Stay Connected",
                        "description": "Text or call one person you trust — tell them you need company right now.",
                        "duration": "5 minutes",
                    },
                ],
                "immediate_grounding": (
                    "Put both feet flat on the floor. Press them down firmly — feel the ground. "
                    "Take one slow, deep breath in through your nose (count to 4), and out through "
                    "your mouth (count to 6). You are here. You are real. This moment is real. "
                    "Repeat 3 times."
                ),
                "affirmations": [
                    "I deserve support and care",
                    "My pain is real, and help is available",
                    "I am stronger than this moment",
                ],
                "daily_wellness_tips": [
                    "Call 988 — free, confidential, available 24/7 every day",
                    "Stay with someone you trust tonight — don't be alone",
                    "Tell one safe person how you're feeling today",
                ],
                "professional_message": (
                    "Please reach out to a mental health professional or a crisis line right now. "
                    "You deserve specialised, compassionate care — and getting help is a sign of "
                    "strength, not weakness."
                ),
                "crisis_reminder": "988 Suicide & Crisis Lifeline: Call or text 988 (24/7, free). Crisis Text Line: Text HOME to 741741.",
                "model": "fallback",
                "input_tokens": 0,
                "output_tokens": 0,
                "processing_time_ms": 0,
            }

        if risk_level == "MODERATE_RISK":
            return {
                "empathy_message": (
                    "Feeling this way is exhausting, and it makes complete sense you're struggling. "
                    "What you're experiencing is real and valid — many people go through this, "
                    "and you are not alone in this fight."
                ),
                "hope_message": (
                    "With the right support, things can genuinely improve. "
                    "Therapy, connection, and small daily practices have helped countless people "
                    "move from this place to one of real hope and stability."
                ),
                "coping_strategies": [
                    {
                        "technique": "Free Journaling",
                        "description": "Write whatever you feel for 10 minutes without editing. Don't judge what comes out — just let it flow.",
                        "duration": "10 minutes",
                    },
                    {
                        "technique": "Gentle Movement",
                        "description": "A brisk 10-minute walk outside can measurably shift your mental state. Focus on what you see and hear.",
                        "duration": "10 minutes",
                    },
                    {
                        "technique": "Connect with Someone",
                        "description": "Text or call one person you trust today — you don't have to explain everything, just connect.",
                        "duration": "5 minutes",
                    },
                    {
                        "technique": "Limit Negative Inputs",
                        "description": "Pause social media for the rest of today and replace it with music, a podcast, or a book you enjoy.",
                        "duration": "Rest of day",
                    },
                ],
                "immediate_grounding": (
                    "Take 5 slow, intentional breaths. With each exhale, consciously release one "
                    "worry — imagine it leaving your body. You don't need to solve everything right now. "
                    "Just this breath. Just this moment."
                ),
                "affirmations": [
                    "I am doing my best with what I have",
                    "I deserve kindness — especially from myself",
                    "This feeling is temporary, not permanent",
                ],
                "daily_wellness_tips": [
                    "Set one small, achievable goal for today — completing it builds momentum",
                    "Aim for 7–8 hours of sleep — it directly impacts emotional regulation",
                    "Spend 10 minutes in nature or sunlight if possible",
                ],
                "professional_message": (
                    "Talking to a therapist can make a profound difference. BetterHelp connects "
                    "you with licensed counsellors online, and NAMI (1-800-950-6264) can help you "
                    "find local resources. You deserve this support."
                ),
                "crisis_reminder": "",
                "model": "fallback",
                "input_tokens": 0,
                "output_tokens": 0,
                "processing_time_ms": 0,
            }

        # LOW_RISK
        return {
            "empathy_message": (
                "Whatever you are going through, it is okay to talk about it. "
                "Reaching out to someone you trust can help, at any time."
            ),
            "hope_message": (
                "Support is available whenever you need it, including on days that feel ordinary."
            ),
            "coping_strategies": [
                {
                    "technique": "Mindful Breathing",
                    "description": "Spend 5 minutes focusing solely on your breath. When your mind wanders, gently bring it back.",
                    "duration": "5 minutes",
                },
                {
                    "technique": "Gratitude Practice",
                    "description": "Write down 3 specific things you're grateful for today, and why each one matters to you.",
                    "duration": "5 minutes",
                },
                {
                    "technique": "Social Nourishment",
                    "description": "Reach out to a friend or family member just to say hello — human connection is foundational to wellbeing.",
                    "duration": "10 minutes",
                },
                {
                    "technique": "Creative Expression",
                    "description": "Spend 15 minutes on something creative — drawing, writing, music, cooking — without any goal except enjoyment.",
                    "duration": "15 minutes",
                },
            ],
            "immediate_grounding": (
                "Pause for a moment and appreciate something beautiful around you — "
                "a colour, a sound, a texture, the warmth of light. "
                "Take three deep breaths and feel gratitude for this present moment."
            ),
            "affirmations": [
                "I am enough exactly as I am",
                "I choose growth and self-compassion",
                "I am resilient and capable",
            ],
            "daily_wellness_tips": [
                "Regular exercise (even 20 min/day) significantly improves mood and cognition",
                "Quality sleep is the single most impactful factor in mental health",
                "Small acts of kindness — to others and yourself — boost long-term wellbeing",
            ],
            "professional_message": (
                "Talking with a counsellor or doctor is worthwhile at any point, not only in a crisis."
            ),
            "crisis_reminder": "If you are struggling, Tele-MANAS (India) is free and available 24x7 on 14416.",
            "model": "fallback",
            "input_tokens": 0,
            "output_tokens": 0,
            "processing_time_ms": 0,
        }

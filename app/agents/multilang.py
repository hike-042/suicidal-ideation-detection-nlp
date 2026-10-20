"""
multilang.py
============
Lightweight multi-language normalization layer.

Detects the likely language of a social media post from character patterns and
a small set of high-frequency stop-words, then translates common risk phrases
from Spanish, Portuguese, Hindi (romanized), French, and German into English
before the rest of the pipeline runs.

This is intentionally rule-based — no external API required, zero latency.
It is conservative: only phrases with clear clinical risk meaning are expanded.
Unknown / undetected languages pass through unchanged.

Usage
-----
    from app.agents.multilang import normalize_multilang, detect_language

    lang, text = normalize_multilang("quiero matarme")
    # → ("es", "i want to kill myself")
"""

from __future__ import annotations

import re


# ---------------------------------------------------------------------------
# Language detection heuristics
# ---------------------------------------------------------------------------

_LANG_STOPWORDS: dict[str, frozenset[str]] = {
    "es": frozenset({
        "que", "de", "no", "a", "la", "el", "es", "y", "en", "lo",
        "un", "ser", "se", "me", "mi", "si", "por", "con", "las", "los",
        "pero", "todo", "ya", "muy", "como", "para", "al", "del",
        "quiero", "tengo", "estoy", "soy", "vida", "vivo", "nada",
    }),
    "pt": frozenset({
        "que", "de", "não", "nao", "e", "o", "a", "em", "um", "se",
        "por", "com", "para", "meu", "minha", "me", "eu", "você", "voce",
        "quero", "tenho", "estou", "sou", "vida", "nada", "isso",
    }),
    "fr": frozenset({
        "je", "tu", "il", "elle", "nous", "vous", "les", "des", "du",
        "le", "la", "un", "une", "est", "pas", "que", "qui", "dans",
        "avec", "sur", "pour", "par", "mais", "ne", "plus", "tout",
        "veux", "vouloir", "mourir", "vie", "mort",
    }),
    "de": frozenset({
        "ich", "du", "er", "sie", "es", "wir", "ihr", "und", "ist",
        "nicht", "ein", "eine", "der", "die", "das", "in", "zu", "den",
        "mit", "von", "auf", "für", "bin", "haben", "sein", "leben",
        "sterben", "tod", "mir", "mich", "mein",
    }),
    "hi_rom": frozenset({
        "mujhe", "mein", "mai", "karna", "chahta", "chahti", "nahi",
        "zindagi", "marna", "khud", "aatma", "aur", "hai", "hoon",
        "kya", "yeh", "woh", "tum", "hum", "mere", "tera",
    }),
}


def detect_language(text: str) -> str:
    """
    Return a BCP-47-like language tag for the detected language, or ``"en"``
    if English / unknown.

    Supported tags: ``en``, ``es``, ``pt``, ``fr``, ``de``, ``hi_rom``
    """
    lower = re.sub(r"[^\w\s]", " ", text.lower())
    tokens = set(lower.split())
    scores: dict[str, int] = {}
    for lang, stopwords in _LANG_STOPWORDS.items():
        scores[lang] = len(tokens & stopwords)
    best_lang, best_score = max(scores.items(), key=lambda kv: kv[1])
    # Require at least 2 matching stopwords before committing to non-English
    return best_lang if best_score >= 2 else "en"


# ---------------------------------------------------------------------------
# Risk phrase translations  (source → English expansion)
# ---------------------------------------------------------------------------

_TRANSLATIONS: dict[str, dict[str, str]] = {

    # ── Spanish ────────────────────────────────────────────────────────────
    "es": {
        "quiero matarme": "i want to kill myself",
        "quiero morir": "i want to die",
        "quiero morirme": "i want to die",
        "no quiero vivir": "i do not want to live",
        "no quiero seguir viviendo": "i do not want to keep living",
        "me quiero suicidar": "i want to commit suicide",
        "pensar en suicidarme": "thinking about suicide",
        "pienso en suicidarme": "thinking about suicide",
        "ya no quiero estar aqui": "i no longer want to be here",
        "ya no quiero existir": "i no longer want to exist",
        "quiero desaparecer": "i want to disappear",
        "no vale la pena vivir": "life is not worth living",
        "la vida no tiene sentido": "life has no meaning",
        "estoy cansado de vivir": "i am tired of living",
        "estoy cansada de vivir": "i am tired of living",
        "no tengo razon para vivir": "i have no reason to live",
        "no hay razon para seguir": "there is no reason to continue",
        "me voy a matar": "i am going to kill myself",
        "voy a acabar con todo": "i am going to end everything",
        "voy a terminar con mi vida": "i am going to end my life",
        "adios a todos": "goodbye everyone",
        "mi ultimo mensaje": "my last message",
        "ya tome mi decision": "i have already made my decision",
        "soy una carga": "i am a burden",
        "todos estarian mejor sin mi": "everyone would be better off without me",
        "no sirvo para nada": "i am worthless",
        "me odio": "i hate myself",
        "sin esperanza": "without hope",
        "sin ganas de vivir": "without the will to live",
        "me hago daño": "i hurt myself",
        "autolesion": "self-harm",
        "me corto": "i cut myself",
        "pastillas para morir": "pills to die",
        "me tome todas las pastillas": "i took all the pills",
    },

    # ── Portuguese ─────────────────────────────────────────────────────────
    "pt": {
        "quero me matar": "i want to kill myself",
        "quero morrer": "i want to die",
        "não quero viver": "i do not want to live",
        "nao quero viver": "i do not want to live",
        "me matar": "kill myself",
        "me suicidar": "commit suicide",
        "pensando em suicidio": "thinking about suicide",
        "não quero mais existir": "i no longer want to exist",
        "nao quero mais existir": "i no longer want to exist",
        "quero desaparecer": "i want to disappear",
        "a vida não tem sentido": "life has no meaning",
        "a vida nao tem sentido": "life has no meaning",
        "cansado de viver": "tired of living",
        "cansada de viver": "tired of living",
        "não tenho razão para viver": "i have no reason to live",
        "nao tenho razao para viver": "i have no reason to live",
        "vou me matar": "i am going to kill myself",
        "vou acabar com tudo": "i am going to end everything",
        "meu último recado": "my last message",
        "tchau a todos": "goodbye everyone",
        "sou um fardo": "i am a burden",
        "todos ficariam melhor sem mim": "everyone would be better off without me",
        "não presto": "i am worthless",
        "nao presto": "i am worthless",
        "me odeio": "i hate myself",
        "sem esperança": "without hope",
        "sem vontade de viver": "without the will to live",
        "me machuco": "i hurt myself",
        "me corto": "i cut myself",
        "tomei todos os remedios": "i took all the medications",
    },

    # ── French ─────────────────────────────────────────────────────────────
    "fr": {
        "je veux mourir": "i want to die",
        "je veux me tuer": "i want to kill myself",
        "je veux en finir": "i want to end it all",
        "envie de mourir": "want to die",
        "plus envie de vivre": "no longer want to live",
        "je ne veux plus vivre": "i no longer want to live",
        "la vie ne vaut pas la peine": "life is not worth living",
        "la vie n a plus de sens": "life has no meaning",
        "je suis un fardeau": "i am a burden",
        "tout le monde serait mieux sans moi": "everyone would be better off without me",
        "je me hais": "i hate myself",
        "sans espoir": "without hope",
        "je vais me suicider": "i am going to commit suicide",
        "au revoir tout le monde": "goodbye everyone",
        "mon dernier message": "my last message",
        "je me blesse": "i hurt myself",
        "je me coupe": "i cut myself",
        "j ai pris toutes les pilules": "i took all the pills",
        "plus de raison de vivre": "no reason to live",
        "je veux disparaitre": "i want to disappear",
    },

    # ── German ─────────────────────────────────────────────────────────────
    "de": {
        "ich will sterben": "i want to die",
        "ich will mich umbringen": "i want to kill myself",
        "ich will nicht mehr leben": "i no longer want to live",
        "das leben hat keinen sinn": "life has no meaning",
        "ich bin eine last": "i am a burden",
        "alle waren besser ohne mich": "everyone would be better off without me",
        "ich hasse mich": "i hate myself",
        "ohne hoffnung": "without hope",
        "ich werde mich umbringen": "i am going to kill myself",
        "auf wiedersehen alle": "goodbye everyone",
        "meine letzte nachricht": "my last message",
        "ich verletze mich": "i hurt myself",
        "ich schneide mich": "i cut myself",
        "alle pillen genommen": "took all the pills",
        "keinen grund mehr zu leben": "no reason to live",
        "ich will verschwinden": "i want to disappear",
    },

    # ── Hindi (romanized) ──────────────────────────────────────────────────
    "hi_rom": {
        "mujhe marna hai": "i want to die",
        "mujhe khud ko marna hai": "i want to kill myself",
        "mein jeena nahi chahta": "i do not want to live",
        "mein jeena nahi chahti": "i do not want to live",
        "zindagi se thak gaya": "tired of life",
        "zindagi se thak gayi": "tired of life",
        "zindagi ka koi matlab nahi": "life has no meaning",
        "koi mujhe nahi chahta": "nobody wants me",
        "mein ek bojh hoon": "i am a burden",
        "sabka bhala hoga mere bina": "everyone will be better without me",
        "mujhse nafrat hai": "i hate myself",
        "koi umeed nahi": "no hope",
        "alvida sabko": "goodbye everyone",
        "mera aakhri message": "my last message",
        "mein khud ko hurt karta hoon": "i hurt myself",
        "mein khud ko hurt karti hoon": "i hurt myself",
        "jeene ki koi wajah nahi": "no reason to live",
        "sab khatam karna chahta hoon": "i want to end everything",
        "sab khatam karna chahti hoon": "i want to end everything",
    },
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# Compiled once at import (per-call compilation thrashed re's cache).
_TRANSLATION_RULES: dict[str, tuple[tuple[re.Pattern[str], str], ...]] = {
    lang: tuple((re.compile(re.escape(phrase), re.IGNORECASE), english) for phrase, english in table.items())
    for lang, table in _TRANSLATIONS.items()
}


def normalize_multilang(text: str) -> tuple[str, str]:
    """
    Detect language and translate known risk phrases to English.

    Returns
    -------
    (lang_code, normalized_text)

    If the text is English (or language is undetected), the original text is
    returned unchanged with lang_code ``"en"``.
    """
    if not text or not isinstance(text, str):
        return "en", text or ""

    lang = detect_language(text)
    if lang == "en":
        return "en", text

    rules = _TRANSLATION_RULES.get(lang, ())
    if not rules:
        return lang, text

    result = text
    for pattern, english in rules:
        result = pattern.sub(english, result)

    return lang, result

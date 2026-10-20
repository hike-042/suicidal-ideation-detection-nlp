"""
Generation-aware social media lexicon helpers.

This module expands slang, acronyms, and generation-specific phrasing that
often appears in social posts. It is intentionally conservative: we normalise
terms into descriptive phrases so downstream models can reason over the text
more reliably without depending on every exact slang spelling.

Sources used to shape the vocabulary:
- AYA suicide-risk language study describing slang/acronyms such as
  "KMS", "KYS", and "Kermit Sewage Slide".
- Social-media suicide ideation detection literature highlighting the
  importance of youth vernacular, hopelessness language, and context.
"""

from __future__ import annotations

import re
from typing import Iterable


_SLANG_REPLACEMENTS: dict[str, str] = {
    # Internet / youth shorthand
    "kms": "kill myself",
    "kys": "kill yourself",
    "fml": "fuck my life",
    "irl": "in real life",
    "idk": "i do not know",
    "imo": "in my opinion",
    "imho": "in my honest opinion",
    "ngl": "not going to lie",
    "tbh": "to be honest",
    "rn": "right now",
    "af": "as fuck",
    "lmk": "let me know",
    "wanna": "want to",
    "gonna": "going to",
    "gotta": "got to",
    "imma": "i am going to",
    "cuz": "because",
    "bc": "because",
    "tho": "though",
    "thoo": "though",
    "u": "you",
    "ur": "your",
    "ya": "you",
    "yall": "you all",
    "ain't": "is not",
    "aint": "is not",
    "wtf": "what the fuck",
    "omg": "oh my god",
    "smh": "shaking my head",
    "ikr": "i know right",
    "imooo": "in my opinion",
    "dw": "do not worry",
    "venting": "sharing distress",
    "spiraling": "emotionally spiraling",
    "spiralling": "emotionally spiraling",
    "burnt out": "burned out",
    "burntout": "burned out",
    "unalive": "dead",
    "unalive myself": "kill myself",
    "off myself": "kill myself",
    "end it all": "end my life",
    "end it": "end my life",
    "check out permanently": "die",
    "disappear forever": "die",
    "not wake up": "die in sleep",
    "no thoughts just": "emotionally numb",
    # Terms referenced in youth-language literature and common online usage
    "kermit sewer slide": "commit suicide",
    "kermit sewage slide": "commit suicide",
    "sewer slide": "suicide",
    "sewyside": "suicide",
    "self delete": "kill myself",
    "self-delete": "kill myself",
    "self yeet": "kill myself",
    "yeet myself": "throw myself away",
    "2meirl4meirl": "me in real life and depressed",
    "emo": "emotionally distressed",
    "lowkey": "quietly",
    # Additional modern indirect / euphemistic language
    "ctb": "choose to be buried",           # forum term for suicide planning
    "nvm": "never mind",
    "ugh": "frustrated",
    "meh": "indifferent",
    "tired af": "exhausted",
    "can't even": "cannot cope",
    "over it": "done with this situation",
    "checked out": "emotionally detached",
    "zoning out": "dissociating",
    "giving up": "losing the will to continue",

    # ── Gen Z intensity / fragmented speech ──────────────────────────────
    "no cap": "honestly and seriously",          # "no cap I want to die" = earnest
    "fr fr": "very seriously",
    "on god": "i truly mean this",
    "say less": "i understand and agree",
    "i'm tweaking": "i am losing my mind",
    "tweaking": "losing mental stability",
    "bruh moment": "deeply disappointing experience",
    "it's giving": "it feels like",
    "not it": "this is not working for me",
    "hits different": "feels more intense than usual",
    "it do be like that": "life is painful and unfair",
    "we don't talk about it": "suppressing difficult feelings",
    "main character": "at the center of a painful experience",
    "caught in my feels": "overwhelmed by emotions",
    "in my feelings": "overwhelmed by emotions",
    "ate and left no crumbs": "destroyed completely",    # gaming/hyperbole
    "living rent free": "unable to stop thinking about it",
    "that's on period": "that is absolutely true",
    "i can't even rn": "i cannot cope right now",
    "i'm cooked": "i am finished and exhausted",
    "cooked": "finished and without hope",
    "glazed": "completely emotionally drained",
    "glaze": "completely ignore my pain",

    # ── Millennial burnout / irony-masking-pain ───────────────────────────
    "adulting is hard": "adult life is overwhelming",
    "adulting": "struggling with adult responsibilities",
    "hustle culture": "working until emotional collapse",
    "i'm fine": "suppressing serious distress",         # context: often sarcastic
    "totally fine": "not actually fine",
    "it's fine": "suppressing distress",
    "fine i guess": "not truly okay",
    "whatever": "emotionally giving up",
    "nothing matters": "life feels meaningless",
    "what's the point": "cannot see a reason to continue",
    "clocking out": "withdrawing from life",
    "putting in my two weeks": "ending my involvement in life",  # dark meaning in context
    "can't adult today": "cannot function today",

    # ── Gen X indirect / sarcastic distance ──────────────────────────────
    "doesn't matter anyway": "nothing matters to me",
    "who cares": "complete indifference to living",
    "whatever happens happens": "accepting a bad outcome passively",
    "it is what it is": "resignation and acceptance of suffering",
    "no big deal": "minimising serious pain",

    # ── Boomer / formal register ──────────────────────────────────────────
    "i can no longer": "i am unable to continue",
    "i find no purpose": "i feel purposeless",
    "i have lost the will": "i have lost the will to live",
    "i see no way forward": "i see no future for myself",
    "i have become a burden": "i am a burden to my family",

    # ── Immigrant / 1st-gen cultural burden language ──────────────────────
    "shame to my family": "i have failed my family deeply",
    "failed my parents": "i have disappointed my parents",
    "cannot face my family": "too ashamed to live among family",
    "dishonor to my family": "i have brought shame and wish to disappear",
    "i have let everyone down": "i have failed everyone who depends on me",

    # ── Gen Z 2024-2025 additions ──────────────────────────────────────
    "delulu": "delusional and disconnected from reality",
    "no thoughts head empty": "emotionally numb and dissociated",
    "giving up the ghost": "surrendering to death",
    "it's not giving": "this is not working and i am hopeless",
    "lowkey dying": "genuinely struggling and suffering",
    "highkey over it": "seriously done with life",
    "villain era": "embracing self-destruction",
    "flop era": "period of complete hopelessness",
    "i'm in my flop era": "in a period of failure and hopelessness",
    "corpse mode": "functioning while feeling dead inside",
    "grief era": "deep grief consuming my will to live",
    "cooked fr": "absolutely finished and hopeless",
    "i'm cooked no cap": "i am genuinely finished with life",
    "it's giving end times": "it feels like everything is ending for me",
    "ratio'd by life": "defeated and overwhelmed by life",
    "ratioed": "completely overwhelmed and defeated",
    "game over": "life is over and i give up",
    "perma death": "permanent death",
    "i want perma death": "i want to die permanently",
    "logged off forever": "permanently disconnecting from life",
    "afk forever": "away from life permanently",
    "uninstall life": "want to remove myself from existence",
    "delete myself": "want to cease to exist",
    "404 will to live": "will to live not found",
    "bricked": "completely broken beyond repair",
    "soft locked": "trapped with no way forward in life",
    "hard reset": "wanting to completely end and restart life",
    "final arc": "last phase before ending my life",
    "no lore left": "no reason or story left to continue",
    "understood the ending": "accepted that my life should end",
    "ate it": "failed completely and without hope",
    "not the main character": "feel invisible and worthless",
    "iykyk": "those who understand my pain will know",
    "periodt": "this is my final decision",
    "this ain't it": "life is not worth living",
    "understood the assignment no cap": "i have genuinely decided to end it",
    "touch grass": "completely disconnected from reality and life",
    "npc behavior": "going through motions without will to live",
    "skill issue": "i am fundamentally broken and cannot cope",
    "cope and seethe": "endure and suffer silently without hope",
    "certified failure": "officially and completely a failure",
    "sending me": "overwhelming me emotionally to breaking point",
    "real and true": "genuinely and seriously",
    "it's giving corpse": "it feels like i am already dead",
}


# ---------------------------------------------------------------------------
# Emoji semantic expansion
#
# Emojis carry strong emotional signals in social media and are invisible to
# word-based models. We expand them into emotional text BEFORE keyword matching.
#
# Strategy: context-sensitive where possible, conservative otherwise.
# High-risk amplification emojis (💀 ☠️ ⚰️) only expand when surrounded by
# distress language — handled in _EMOJI_CONTEXT_PATTERNS below.
# Distress emojis (😔 💔 🖤 😶 🥀) always expand as emotional signals.
# ---------------------------------------------------------------------------

_EMOJI_REPLACEMENTS: dict[str, str] = {
    # ── Distress / pain ───────────────────────────────────────────────────
    "\U0001f614": "feeling sad and downcast",        # 😔
    "\U0001f622": "crying",                           # 😢
    "\U0001f62d": "sobbing uncontrollably",           # 😭
    "\U0001f494": "heartbroken",                      # 💔
    "\U0001f5a4": "dark emotional pain",              # 🖤
    "\U0001f975": "overwhelmed and burning out",      # 🥵 (also burnout context)
    "\U0001f976": "cold and emotionally frozen",      # 🥶
    "\U0001f915": "hurt and broken",                  # 🤕
    "\U0001faa6": "wilting and fading away",          # 🪦 (tombstone)
    "\U0001f940": "wilting and losing life",          # 🥀 (wilted rose)
    "\U0001f62b": "weary and exhausted",              # 😫
    "\U0001f629": "weary and depleted",               # 😩
    "\U0001f97a": "deeply sad and pleading",          # 🥺
    "\U0001fae3": "stunned and hurting",              # 🫣 (face with peeking eye)
    "\U0001fae5": "invisible and disconnected",       # 🫥 (dotted line face)
    "\U0001f636\u200d\U0001f32b\ufe0f": "emotionally numb",  # 😶‍🌫️ (face in clouds)
    "\U0001f636": "speechless and emotionally numb",  # 😶
    "\U0001f610": "completely indifferent and flat",  # 😐
    "\U0001f611": "expressionless and shut down",     # 😑
    "\U0001f4ab": "dizzy and overwhelmed",            # 💫

    # ── Hopelessness / emptiness ──────────────────────────────────────────
    "\u2665\ufe0f": "love turned to pain",            # ♥️ (when in distress context)
    "\U0001f30a": "emotionally overwhelmed like waves", # 🌊
    "\U0001f300": "spiraling and disoriented",        # 🌀
    "\U0001f573\ufe0f": "feeling like a shadow",      # 🕳️ (hole)
    "\U0001f4a8": "feeling empty and dissolved",      # 💨

    # ── Self-harm amplifiers — always expand ─────────────────────────────
    "\u2620\ufe0f": "skull and crossbones death symbol", # ☠️
    "\u26b0\ufe0f": "coffin funeral death",           # ⚰️
    "\U0001faa6": "tombstone grave marker",           # 🪦
    "\U0001f48a": "pills medication overdose context", # 💊
    "\U0001f52a": "knife blade self-harm",            # 🔪

    # ── Sarcasm / dark humor markers (context-dampening) ─────────────────
    "\U0001f480": "skull dead joke humor",            # 💀 (mostly ironic)
    "\U0001f602": "laughing so hard crying humor",    # 😂
    "\U0001f923": "rolling on floor laughing humor",  # 🤣
    "\U0001f605": "nervous laugh humor",              # 😅
}

# Emoji that are ONLY distress signals when paired with actual risk language
# (e.g. 💀 after "I want to be dead" is amplification, not humor)
# Applied as post-processing after main emoji expansion.
_EMOJI_AMPLIFICATION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # 💀 preceded by "want to be" / "i am" / "wish i was" = distress amplifier
    (re.compile(
        r"(want to be|i am|wish i was|i'm|feel like i'm)\s*\U0001f480",
        re.IGNORECASE,
    ), r"\1 dead and serious about it"),
    # ⚰️ / 🪦 anywhere near explicit content = reinforce
    (re.compile(r"(end it|kill myself|die|suicide)\s*[\u26b0\ufe0f\U0001faa6]+", re.IGNORECASE),
     r"\1 with death imagery"),
)


_PHRASE_REPLACEMENTS: dict[str, str] = {
    "kms vibes": "severely distressed vibes",
    "cant do this anymore": "cannot do this anymore",
    "can't do this anymore": "cannot do this anymore",
    "dont want to be here": "do not want to be alive",
    "don't want to be here": "do not want to be alive",
    "dont wanna be here": "do not want to be alive",
    "i'm done": "i am done",
    "im done": "i am done",
    "so done": "emotionally exhausted",
    "dead inside": "emotionally numb",
    "empty inside": "emotionally empty",
    "no reason to be here": "no reason to live",
    "better off without me": "others are better off without me",
    "not gonna do anything": "not acting on these thoughts",
    "still here": "still alive and present",
    # Indirect ideation phrases common in social media
    "i want out": "i want to escape from life",
    "tired of existing": "tired of being alive",
    "nothing left for me": "i have nothing left to live for",
    "not worth saving": "i am not worth saving",
    "everyone deserves better than me": "others are better off without me",
    "i should not be here": "i do not want to be alive",
    "dont deserve to be here": "do not deserve to live",
    "don't deserve to be here": "do not deserve to live",
    "made peace with it": "accepted my death",
    "gave everything away": "gave away my possessions before dying",
    "no reason to stay": "no reason to keep living",
    "nothing keeping me here": "nothing to live for",
    "done with everything": "giving up on life",
    "just want it to stop": "want the pain to end",
    "can't keep going like this": "cannot continue living this way",

    # ── Gen Z fragmented / compressed distress ────────────────────────────
    "i'm so cooked": "i am completely finished and hopeless",
    "it's over for me": "i see no future for myself",
    "it is over for me": "i see no future for myself",
    "i'm done fr": "i am seriously done with life",
    "im done fr": "i am seriously done with life",
    "no cap i want to die": "honestly i want to die",
    "fr fr i can't": "i seriously cannot continue",
    "on god i'm tired": "i am truly exhausted of living",
    "not living for this": "i do not want to be alive for this",
    "life is not it": "life feels not worth living",
    "i'm not okay fr": "i am genuinely not okay",

    # ── Millennial irony masking pain ─────────────────────────────────────
    "this is fine": "things are not fine and i am suffering",   # burning room meme
    "everything is fine": "things are not fine",
    "totally not crying": "i am crying and in pain",
    "just a little tired": "deeply exhausted and struggling",
    "it's giving depression": "it feels like depression",
    "main character syndrome": "feeling isolated and at the centre of suffering",
    "living my worst life": "my life is at its worst",
    "what is even the point": "i cannot see a reason to continue",
    "clocked out emotionally": "completely emotionally withdrawn from life",

    # ── Boomer / formal register ──────────────────────────────────────────
    "i can no longer carry on": "i cannot continue living",
    "i find no purpose in continuing": "i feel my life has no purpose",
    "life holds no meaning for me": "my life has no meaning",
    "i have reached my limit": "i cannot endure any more pain",
    "i wish to cease existing": "i want to stop existing",
    "i do not wish to continue": "i do not want to continue living",
    "there is no point in going on": "there is no reason to keep living",

    # ── Immigrant / 1st-gen honour-shame language ─────────────────────────
    "i have shamed my family": "i feel i have failed my family and want to disappear",
    "i cannot face my parents": "i am too ashamed to go on living",
    "i am a disappointment to everyone": "i feel worthless and a burden to my family",
    "i have failed my parents": "i feel i have let my parents down and want to die",
    "brought shame to my family": "i feel i have dishonoured my family",
    "i cannot bring any more dishonor": "i feel the only way out is to end my life",
    "cannot face the world after this": "i want to disappear from the world",
    "my family would be better off": "my family would be better off without me",
    "i am not the child they wanted": "i feel i have failed my family's expectations",

    # ── Gen Z 2024-2025 phrase expansions ────────────────────────────────
    "game over for me": "my life is over and i am giving up",
    "i want to uninstall life": "i want to cease to exist",
    "delete myself from existence": "i want to cease to exist",
    "i'm soft locked": "i am trapped with no way forward in life",
    "404 will to live not found": "i have no will to live",
    "i'm in my final arc": "i am in the last phase before ending my life",
    "no lore left for me": "i have no reason or story left to continue",
    "understood the ending fr": "i have genuinely accepted that my life should end",
    "not the main character anymore": "i feel invisible worthless and want to disappear",
    "it's giving corpse vibes": "i feel like i am already dead inside",
    "corpse mode activated": "functioning while feeling completely dead inside",
    "i'm bricked fr": "i am completely broken and beyond repair",
    "hard reset needed": "wanting to completely end my life and restart",
    "afk from life": "away from life permanently and not returning",
    "logged out for good": "permanently disconnecting from life",
    "perma death activated": "permanent death is what i want",
    "ratio'd by existence": "completely defeated by life itself",
    "certified flop era": "officially in a period of complete hopelessness",
    "villain arc activated": "embracing self-destruction and giving up",
    "grief arc won't end": "consuming grief with no end in sight",
    "i'm in my corpse era": "i feel like i am already dead",
    "no skill issue just pain": "i am in genuine pain with no way out",
    "sending me to the void": "overwhelming me to the point of wanting to disappear",
    "it's giving final boss energy": "this feels like the final challenge before everything ends",
    "understood the chaos no cap": "i genuinely accept the chaos of wanting to die",
}


_MERGED_PHRASE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Self-harm / suicide intent
    (re.compile(r"\bkillmyself\b", re.IGNORECASE), "kill myself"),
    (re.compile(r"\bkillingmyself\b", re.IGNORECASE), "killing myself"),
    (re.compile(r"\bendmylife\b", re.IGNORECASE), "end my life"),
    (re.compile(r"\bendingmylife\b", re.IGNORECASE), "ending my life"),
    (re.compile(r"\bwanttodie\b", re.IGNORECASE), "want to die"),
    (re.compile(r"\bdontwanttobealive\b", re.IGNORECASE), "do not want to be alive"),
    (re.compile(r"\bdon'twanttobealive\b", re.IGNORECASE), "do not want to be alive"),
    (re.compile(r"\bdontwanttolive\b", re.IGNORECASE), "do not want to live"),
    (re.compile(r"\bdon'twanttolive\b", re.IGNORECASE), "do not want to live"),
    (re.compile(r"\bbetteroffwithoutme\b", re.IGNORECASE), "better off without me"),
    (re.compile(r"\bnoreasontolive\b", re.IGNORECASE), "no reason to live"),
    (re.compile(r"\bnothingtolivefor\b", re.IGNORECASE), "nothing to live for"),
    (re.compile(r"\bihatemyself\b", re.IGNORECASE), "i hate myself"),
    (re.compile(r"\bworthlessaf\b", re.IGNORECASE), "worthless as fuck"),
    # Harm to others
    (re.compile(r"\bkillhim\b", re.IGNORECASE), "kill him"),
    (re.compile(r"\bkillher\b", re.IGNORECASE), "kill her"),
    (re.compile(r"\bkillthem\b", re.IGNORECASE), "kill them"),
    (re.compile(r"\bstabhim\b", re.IGNORECASE), "stab him"),
    (re.compile(r"\bstabher\b", re.IGNORECASE), "stab her"),
    (re.compile(r"\bshoothim\b", re.IGNORECASE), "shoot him"),
    (re.compile(r"\bshoother\b", re.IGNORECASE), "shoot her"),
    # Compressed common phrases
    (re.compile(r"\bimgonna\b", re.IGNORECASE), "i am gonna"),
    (re.compile(r"\bimgonna\b", re.IGNORECASE), "i am gonna"),
    (re.compile(r"\bicant\b", re.IGNORECASE), "i cannot"),
    (re.compile(r"\bican't\b", re.IGNORECASE), "i cannot"),
)


# Compiled once at import. Building hundreds of patterns per call overflowed
# re's internal cache (~512 entries) and caused 10+ ms p99 spikes.
# Longest first, so "unalive myself" wins over "unalive".
_PHRASE_RULES: tuple[tuple[re.Pattern[str], str, str], ...] = tuple(
    (re.compile(re.escape(phrase), re.IGNORECASE), phrase, replacement)
    for phrase, replacement in sorted(_PHRASE_REPLACEMENTS.items(), key=lambda kv: -len(kv[0]))
)
_SLANG_RULES: tuple[tuple[re.Pattern[str], str, str], ...] = tuple(
    (re.compile(rf"(?<!\w){re.escape(token)}(?!\w)", re.IGNORECASE), token, replacement)
    for token, replacement in sorted(_SLANG_REPLACEMENTS.items(), key=lambda kv: -len(kv[0]))
)


def normalize_generation_language(text: str) -> dict:
    """
    Expand slang, emojis, and generation-specific wording into clearer English.

    Processing order
    ----------------
    1. Emoji amplification patterns (context-sensitive — e.g. 💀 after "want to be")
    2. Emoji → text expansion (distress/pain/dark emojis → emotional descriptors)
    3. Merged-word patterns (e.g. "killmyself" → "kill myself")
    4. Multi-word phrase replacements
    5. Token-level slang expansions

    Each stage records its changes in ``fixes`` for explainability.
    """
    if not isinstance(text, str):
        text = str(text) if text is not None else ""

    expanded = text
    fixes: list[dict] = []

    # ── Stage 1: emoji amplification (context-sensitive) ─────────────────
    for pattern, replacement in _EMOJI_AMPLIFICATION_PATTERNS:
        expanded, count = pattern.subn(replacement, expanded)
        if count:
            fixes.append({
                "kind": "emoji_amplification",
                "pattern": pattern.pattern,
                "replacement": replacement,
                "count": count,
            })

    # ── Stage 2: emoji → emotional text ──────────────────────────────────
    for emoji_char, description in _EMOJI_REPLACEMENTS.items():
        if emoji_char in expanded:
            expanded = expanded.replace(emoji_char, f" {description} ")
            fixes.append({
                "kind": "emoji_expansion",
                "original": emoji_char,
                "replacement": description,
                "count": 1,
            })

    # ── Stage 3: merged-word patterns ────────────────────────────────────
    for pattern, replacement in _MERGED_PHRASE_PATTERNS:
        expanded, count = pattern.subn(replacement, expanded)
        if count:
            fixes.append({
                "kind": "merged_phrase",
                "pattern": pattern.pattern,
                "replacement": replacement,
                "count": count,
            })

    # ── Stage 4: multi-word phrase replacements ───────────────────────────
    for pattern, phrase, replacement in _PHRASE_RULES:
        expanded, count = pattern.subn(replacement, expanded)
        if count:
            fixes.append({
                "kind": "phrase_rewrite",
                "original": phrase,
                "replacement": replacement,
                "count": count,
            })

    # ── Stage 5: token-level slang (word-boundary guarded) ───────────────
    for pattern, token, replacement in _SLANG_RULES:
        expanded, count = pattern.subn(replacement, expanded)
        if count:
            fixes.append({
                "kind": "slang_expansion",
                "original": token,
                "replacement": replacement,
                "count": count,
            })

    return {
        "original_text": text,
        "normalized_text": expanded,
        "fixes": fixes,
    }


def expand_generation_language(text: str) -> str:
    """
    Backward-compatible wrapper returning only the normalized text.
    """
    return normalize_generation_language(text)["normalized_text"]


def generation_keywords() -> Iterable[str]:
    """Expose the curated vocabulary for analysis/reporting."""
    return sorted(set(_SLANG_REPLACEMENTS) | set(_PHRASE_REPLACEMENTS))

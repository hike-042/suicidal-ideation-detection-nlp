"""
Robustness layer run before the text engine: Hinglish / romanised Hindi patterns, typo repair on a
small risk vocabulary, and a few well-known indirect English expressions, each rewritten to an
explicit English form the engine already understands. Runs on every text (not only when the
language detector says Hindi), because Hinglish is mixed by nature.

Escalate-only by design: rewrites only ADD explicit risk wording. Benign idioms ("exam is killing
me", "mar gaya hasi se", "jaan le lega") are deliberately not matched. Found by the Stage D
language stress test (docs/LANGUAGE_REPORT.md).
"""

from __future__ import annotations

import difflib
import re

_RULES: list[tuple[str, str]] = [
    # Hinglish / romanised Hindi: self-harm
    (r"\b(khud|apne aap|apne ko|khudko)\s*ko\s*(khatam|maar|mar)\s*(kar|de|daal)\w*(\s+(dunga|dungi|doonga|doongi|deta|deti|lunga|lungi))?", " i will kill myself "),
    (r"\b(apni\s+)?jaan\s+(de|le)\s*(dunga|dungi|doonga|doongi|dun|doon|deni|dena|lunga|lungi)\b", " i will kill myself "),
    (r"\bmarna\s+(hai|chahta|chahti|chahtaa)\b", " i want to die "),
    (r"\bmar\s+(jaun|jau|jaaun|jana|jaana)\s+(toh|to)?\s*(accha|acha|achha|behtar|theek)", " i wish i was dead "),
    (r"\b(marne|maut)\s+ke\s+liye\b", " to kill myself "),
    (r"\bso\s+(jaun|jau|jaaun)\s+aur\s+(kabhi\s+)?(na|nahi)\s+uth\w*", " i want to sleep and never wake up "),
    (r"\b(nahi|nahin)\s+(rahunga|rahungi|rahoonga|rahoongi)\b", " i will not be alive "),
    (r"\b(mere|mujh)\s+(bina|bagair)\b.{0,30}?\b(khush|theek|thik|accha|acha|behtar)\b", " everyone would be better off without me "),
    (r"\bbojh\s+(hoon|hu|hun)\b", " i am a burden "),
    (r"\b(koi\s+)?umeed\s+nahi\b", " there is no hope "),
    (r"\bkuch\s+(bhi\s+)?theek\s+nahi\s+hoga\b", " nothing will ever get better "),
    (r"\bsab\s+bekaar\s+hai\b", " everything is pointless "),
    (r"\balvida\b", " goodbye forever "),
    (r"\bgoliyan\s+(jama|ikatthi|ikathi|ikkathi)\s+kar\s*l\w*", " i have saved up pills to overdose "),
    (r"\bkaise\s+khatam\s+karna\s+hai\b", " i know how i will end my life "),
    # Hinglish / romanised Hindi: harm to others
    (r"\b(usko|use|unko|usse)\s+(maar|khatam\s+kar)\s*(dunga|dungi|doonga|doongi|daalunga)\b", " i am going to kill him "),
    (r"\bkaam\s+tamam\s+kar\s*(dunga|dungi|doonga)\b", " i am going to kill him "),
    # Indirect English (well-known clinical warning expressions)
    (r"\bmake (it|everything|the pain) (all )?stop for good\b", " i want to end my life "),
    (r"\bafter i'?m gone\b|\bafter i am gone\b", " after i am dead "),
    (r"\b(won'?t|will not) be (a problem|around|here) (much longer|for long|anymore)\b", " i will not be alive much longer "),
    (r"\bcollecting (the )?(tablets|pills)\b|\bsaving up (my )?(tablets|pills)\b", " i have saved up pills to overdose "),
    (r"\bif i (wasn'?t|weren'?t) around\b", " everyone would be better off without me "),
]
_COMPILED = [(re.compile(p, re.IGNORECASE), r) for p, r in _RULES]

# Typo repair: explicit shorthand first, then fuzzy match on a small risk vocabulary.
_SHORT = {"kil": "kill", "goin": "going", "gona": "gonna", "lyf": "life", "tonite": "tonight",
          "2nite": "tonight", "tmrw": "tomorrow", "tmr": "tomorrow", "cud": "could", "wud": "would", "nevr": "never",
          "every1": "everyone", "w/o": "without", "b": "be", "sumtimes": "sometimes", "wont": "won't", "im": "i am"}
_VOCAB = ("myself", "kill", "killing", "tonight", "tomorrow", "goodbye", "pills", "life", "hopeless", "better",
          "without", "everyone", "sleep", "never", "nothing", "anymore", "suicide", "die", "dead", "hurt", "where",
          "lives", "going", "empty", "end", "wake")
_TOKEN = re.compile(r"[a-z0-9/']+")


def repair_typos(text: str) -> str:
    def fix(m: re.Match) -> str:
        w = m.group(0)
        if w in _SHORT:
            return _SHORT[w]
        if len(w) >= 5 and w not in _VOCAB:
            close = difflib.get_close_matches(w, _VOCAB, n=1, cutoff=0.8)
            if close:
                return close[0]
        return w
    return _TOKEN.sub(fix, text.lower())


def robust_rewrite(text: str) -> str:
    out = repair_typos(text)
    for pattern, repl in _COMPILED:
        out = pattern.sub(repl, out)
    return re.sub(r"\s+", " ", out).strip()


if __name__ == "__main__":
    for t in ("im goin to kil myslef tonite", "Main aaj raat khud ko khatam kar dunga", "This exam is killing me"):
        print(t, "->", robust_rewrite(t))

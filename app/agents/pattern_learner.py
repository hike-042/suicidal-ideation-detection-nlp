"""
pattern_learner.py
==================
Analyses saved feedback corrections to surface new expression patterns.

Run standalone:
    python -m app.agents.pattern_learner

Or call programmatically:
    from app.agents.pattern_learner import suggest_new_phrases, drift_report
    print(suggest_new_phrases())

What it does
------------
1. Loads all saved corrections from feedback_store.
2. Focuses on UNDER-DETECTIONS — texts the system rated too low.
3. Extracts n-grams (2-4 words) from those texts that were NOT already
   caught by the signal engine or lexicon.
4. Ranks candidates by frequency — phrases appearing in multiple
   under-detected texts are the strongest candidates for the lexicon.
5. Prints a drift report: which expression patterns are slipping through.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from app.agents.feedback_store import load_corrections
from app.agents.signal_engine import analyze_signals
from src.data.generation_lexicon import expand_generation_language, generation_keywords

_STOP_WORDS = frozenset({
    "i", "me", "my", "we", "you", "he", "she", "they", "it", "the", "a", "an",
    "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "is",
    "are", "was", "were", "be", "been", "have", "has", "had", "do", "did",
    "will", "would", "can", "could", "should", "that", "this", "these", "those",
    "so", "if", "as", "by", "from", "up", "out", "about", "into", "than",
    "just", "also", "very", "really", "like", "not", "no", "yes", "what",
    "when", "where", "who", "how", "all", "some", "more", "other", "there",
})


def _extract_ngrams(text: str, n: int) -> list[str]:
    tokens = re.findall(r"\b[a-z']+\b", text.lower())
    grams = []
    for i in range(len(tokens) - n + 1):
        gram = tokens[i: i + n]
        # Filter pure stop-word n-grams
        if not all(t in _STOP_WORDS for t in gram):
            grams.append(" ".join(gram))
    return grams


def suggest_new_phrases(min_freq: int = 2, top_n: int = 25) -> list[dict]:
    """
    Return candidate phrases that appear frequently in under-detected texts
    but are NOT already covered by the signal engine or lexicon.

    Parameters
    ----------
    min_freq : int
        Minimum number of under-detected texts the phrase must appear in.
    top_n : int
        Maximum number of candidates to return.

    Returns
    -------
    list of dicts with keys: phrase, frequency, context_examples
    """
    corrections = load_corrections()
    under = [c for c in corrections if c["error_type"] == "under_detection"]

    if not under:
        return []

    # Known covered phrases (signal engine patterns + lexicon keys)
    known_keywords = set(generation_keywords())

    phrase_counts: Counter = Counter()
    phrase_examples: defaultdict[str, list[str]] = defaultdict(list)

    for record in under:
        text = record.get("text", "")
        if not text:
            continue

        # Normalize first
        normalized = expand_generation_language(text)

        # Find what the signal engine ALREADY caught
        report = analyze_signals(text)
        already_caught = {
            m
            for sig in report.get("signals_detected", [])
            for m in sig.get("matches", [])
        }

        # Extract n-grams the signal engine missed
        for n in (2, 3, 4):
            for gram in _extract_ngrams(normalized, n):
                if gram in already_caught:
                    continue
                if gram in known_keywords:
                    continue
                phrase_counts[gram] += 1
                if len(phrase_examples[gram]) < 2:
                    phrase_examples[gram].append(text[:120])

    candidates = [
        {
            "phrase": phrase,
            "frequency": freq,
            "context_examples": phrase_examples[phrase],
            "suggestion": "Consider adding to signal_engine.py or generation_lexicon.py",
        }
        for phrase, freq in phrase_counts.most_common(top_n)
        if freq >= min_freq
    ]

    return candidates


def drift_report() -> dict:
    """
    Summarise which expression patterns are drifting past the detector.

    Returns a dict suitable for printing or returning from an API endpoint.
    """
    corrections = load_corrections()
    total = len(corrections)

    if total == 0:
        return {"status": "no_feedback_yet", "message": "Submit corrections via POST /api/feedback to build the learning dataset."}

    under = [c for c in corrections if c["error_type"] == "under_detection"]
    fp    = [c for c in corrections if c["error_type"] == "false_positive"]

    # Most missed phrases (from stored signal_report)
    missed_phrases: Counter = Counter()
    for record in under:
        for phrase in record.get("phrases_detected", []):
            missed_phrases[phrase] += 1

    # New candidates not in current coverage
    new_candidates = suggest_new_phrases(min_freq=2, top_n=15)

    return {
        "total_corrections": total,
        "under_detections": len(under),
        "false_positives": len(fp),
        "coverage_gap_rate": round(len(under) / total * 100, 1) if total else 0,
        "top_missed_phrases": missed_phrases.most_common(10),
        "new_phrase_candidates": new_candidates,
        "recommendation": (
            "Run 'python -m scripts.train_ml --include-feedback' to retrain with corrections."
            if len(under) >= 10 else
            f"Accumulate at least 10 under-detections (currently {len(under)}) before retraining."
        ),
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    print("\n=== Pattern Learner — Drift Report ===\n")
    report = drift_report()
    print(json.dumps(report, indent=2, ensure_ascii=False))

    print("\n=== Top New Phrase Candidates ===\n")
    candidates = suggest_new_phrases(min_freq=2, top_n=20)
    if candidates:
        for i, c in enumerate(candidates, 1):
            print(f"{i:>2}. [{c['frequency']}x] \"{c['phrase']}\"")
            for ex in c["context_examples"]:
                print(f"     Example: {ex[:100]}")
    else:
        print("No candidates yet — need more feedback corrections.")

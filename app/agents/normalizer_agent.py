"""
Deterministic normalization agent for noisy social-media text.
"""

from __future__ import annotations

from src.data.generation_lexicon import normalize_generation_language
from app.agents.multilang import normalize_multilang


class NormalizationAgent:
    """Expose normalization as a first-class agent stage."""

    def normalize(self, text: str) -> dict:
        # Stage 0: multi-language phrase translation → English
        detected_lang, translated = normalize_multilang(text or "")

        # Stage 1: generation-aware slang / emoji expansion
        report = normalize_generation_language(translated)
        normalized = report.get("normalized_text", "")
        original = report.get("original_text", "")
        fixes = report.get("fixes", [])

        if detected_lang != "en":
            fixes = [{"kind": "language_translation", "detected_language": detected_lang, "count": 1}] + fixes

        return {
            "original_text": text or "",
            "normalized_text": normalized,
            "detected_language": detected_lang,
            "fixes": fixes,
            "changed": normalized != (text or ""),
            "fix_count": sum(int(item.get("count", 0) or 0) for item in fixes),
        }

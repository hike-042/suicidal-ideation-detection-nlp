"""
ml_classifier.py
================
Runtime TF-IDF + Logistic Regression classifier — Tier 0.5 in the pipeline.

Runs AFTER the keyword prefilter and BEFORE the LLM tiers, providing a
lightweight ML probability score (0 API tokens) that feeds the smart fusion
layer in synthesize_risk().

The model is loaded from pre-trained pickle files in models/. If the files
are absent (Vercel deployment, first run before training), the classifier
disables itself silently and the pipeline continues without the ML tier.

To build the model:
    python -m scripts.train_ml
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

from app.artifact_integrity import ArtifactIntegrityError, read_verified

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_MODEL_DIR = _REPO_ROOT / "models"
_VECTORIZER_FILE = "tfidf_vectorizer.pkl"
_MODEL_FILE = "tfidf_logreg.pkl"
# ---------------------------------------------------------------------------
# Label mapping
# sklearn sorts classes alphabetically: high_risk=0, low_risk=1, moderate_risk=2
# We map each raw training label back to the API risk-level string.
# ---------------------------------------------------------------------------
_LABEL_MAP: dict[str, str] = {
    "high_risk": "HIGH_RISK_SELF_HARM",
    "low_risk": "LOW_RISK",
    "moderate_risk": "MODERATE_RISK",
}

# Continuous score per predicted class (used in weighted score fusion, 0–100)
_SCORE_BY_LEVEL: dict[str, int] = {
    "LOW_RISK": 10,
    "MODERATE_RISK": 50,
    "HIGH_RISK_SELF_HARM": 90,
}


class TFIDFClassifier:
    """
    Lightweight TF-IDF + Logistic Regression classifier.

    Loaded once at app startup; predictions are sub-millisecond.
    Falls back to disabled state when model files are absent so the rest of
    the pipeline is unaffected.
    """

    def __init__(self, model_dir: str | Path | None = None):
        base = Path(model_dir) if model_dir else _DEFAULT_MODEL_DIR
        self._vectorizer_path = base / _VECTORIZER_FILE
        self._model_path = base / _MODEL_FILE
        self._vectorizer = None
        self._model = None
        self._classes: list[str] = []
        self._available = False
        self._load()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _load(self) -> None:
        try:
            # Hash and deserialize the same bytes (no check/use gap).
            self._vectorizer = pickle.loads(read_verified(self._vectorizer_path))
            self._model = pickle.loads(read_verified(self._model_path))
            self._classes = [str(c) for c in self._model.classes_]
            self._available = True
            logger.info(
                "TFIDFClassifier loaded from %s  (classes=%s)",
                self._model_path.parent,
                self._classes,
            )
        except ArtifactIntegrityError as exc:
            logger.error("TFIDFClassifier refused to load: %s", exc)
        except FileNotFoundError:
            logger.info(
                "TFIDFClassifier: model not found at %s — ML tier disabled. "
                "Run 'python -m scripts.train_ml' to enable it.",
                self._vectorizer_path.parent,
            )
        except Exception as exc:
            logger.warning("TFIDFClassifier failed to load: %s", exc)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def available(self) -> bool:
        """True when model files were loaded successfully."""
        return self._available

    def predict(self, text: str) -> dict | None:
        """
        Predict risk for a single text string.

        Parameters
        ----------
        text : str
            Raw or normalised post text.

        Returns
        -------
        dict
            ``risk_level``     — API risk label (HIGH_RISK_SELF_HARM / MODERATE_RISK / LOW_RISK)
            ``ml_score``       — continuous 0–100 risk score for weighted fusion
            ``confidence``     — probability of the predicted class (0–1)
            ``probabilities``  — per-level probability breakdown
        None
            When the model is unavailable or inference fails.
        """
        if not self._available:
            return None
        try:
            from src.data.generation_lexicon import expand_generation_language
            normalized = expand_generation_language(text)

            X = self._vectorizer.transform([normalized])
            proba = self._model.predict_proba(X)[0]          # shape: (n_classes,)
            best_idx = int(proba.argmax())
            predicted_raw = self._classes[best_idx]
            risk_level = _LABEL_MAP.get(predicted_raw, "LOW_RISK")

            # Build per-level probability dict
            prob_dict: dict[str, float] = {}
            for raw_label, api_level in _LABEL_MAP.items():
                idx = self._classes.index(raw_label) if raw_label in self._classes else -1
                prob_dict[api_level] = float(proba[idx]) if idx >= 0 else 0.0

            # Continuous ML risk score (0–100) for weighted fusion
            ml_score = int(
                prob_dict.get("LOW_RISK", 0.0) * 10
                + prob_dict.get("MODERATE_RISK", 0.0) * 50
                + prob_dict.get("HIGH_RISK_SELF_HARM", 0.0) * 100
            )

            return {
                "risk_level": risk_level,
                "ml_score": ml_score,
                "confidence": float(proba[best_idx]),
                "probabilities": prob_dict,
            }
        except Exception as exc:
            logger.debug("TFIDFClassifier.predict failed: %s", exc)
            return None

    def __repr__(self) -> str:
        return (
            f"TFIDFClassifier(available={self._available}, "
            f"classes={self._classes}, "
            f"model={self._model_path.name})"
        )

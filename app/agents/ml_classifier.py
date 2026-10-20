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

import hashlib
import json
import logging
import pickle
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_MODEL_DIR = _REPO_ROOT / "models"
_VECTORIZER_FILE = "tfidf_vectorizer.pkl"
_MODEL_FILE = "tfidf_logreg.pkl"
MANIFEST_FILE = "manifest.json"


class ArtifactIntegrityError(RuntimeError):
    """A model artifact failed verification and must not be deserialized."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifact(model_dir: Path, name: str) -> Path:
    """
    Return the artifact path only if it is listed in models/manifest.json,
    resolves inside model_dir, and its SHA-256 matches. pickle can execute
    code on load, so nothing is unpickled before this check passes.
    The manifest is tracked in git: a changed hash is a reviewable diff.
    """
    base = Path(model_dir).resolve()
    path = (base / name).resolve()
    if path.parent != base:
        raise ArtifactIntegrityError(f"{name}: resolves outside {base}")
    manifest_path = base / MANIFEST_FILE
    if not manifest_path.exists():
        raise ArtifactIntegrityError(f"no {MANIFEST_FILE} in {base}; refusing to load {name}")
    entry = json.loads(manifest_path.read_text(encoding="utf-8")).get("artifacts", {}).get(name)
    if not entry:
        raise ArtifactIntegrityError(f"{name} is not listed in {MANIFEST_FILE}")
    actual = sha256_file(path)
    if actual != entry.get("sha256"):
        raise ArtifactIntegrityError(f"{name}: sha256 mismatch (expected {entry.get('sha256')}, got {actual})")
    return path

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
            base = self._model_path.parent
            vectorizer_path = verify_artifact(base, self._vectorizer_path.name)
            model_path = verify_artifact(base, self._model_path.name)
            with open(vectorizer_path, "rb") as f:
                self._vectorizer = pickle.load(f)  # verified above
            with open(model_path, "rb") as f:
                self._model = pickle.load(f)  # verified above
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

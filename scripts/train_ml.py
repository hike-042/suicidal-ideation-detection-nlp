"""
train_ml.py
===========
Train a TF-IDF + Logistic Regression classifier for the pipeline's ML tier.

Usage
-----
    # Use auto-generated synthetic dataset (default):
    python -m scripts.train_ml

    # Use your own labelled CSV (columns: text, risk_level):
    python -m scripts.train_ml --data data/raw/social_media_suicide_detection.csv

    # Train on full data without 80/20 eval split:
    python -m scripts.train_ml --no-eval

Output
------
    models/tfidf_vectorizer.pkl   — fitted TF-IDF vectorizer
    models/tfidf_logreg.pkl       — trained Logistic Regression model

Once these files exist the app loads them automatically.
The ML tier adds a weighted probability score to every analysis (0 API tokens).

Labels expected in CSV (risk_level column)
------------------------------------------
    high_risk        -> HIGH_RISK_SELF_HARM
    moderate_risk    -> MODERATE_RISK
    low_risk         -> LOW_RISK
"""

import argparse
import csv
import pickle
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def load_synthetic() -> tuple[list[str], list[str]]:
    """Generate (or reload) the built-in 2 400-sample synthetic dataset."""
    from src.data.generate_synthetic import generate_dataset

    data_path = REPO_ROOT / "data" / "raw" / "synthetic_social_media_detection.csv"
    if not data_path.exists():
        print("Generating synthetic dataset …")
        generate_dataset(n_per_class=800, output_path=data_path)
    else:
        print(f"Using existing synthetic dataset at {data_path}")

    texts, labels = [], []
    with open(data_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = row.get("text", "").strip()
            l = row.get("risk_level", "").strip().lower()
            if t and l in {"high_risk", "moderate_risk", "low_risk"}:
                texts.append(t)
                labels.append(l)
    print(f"Loaded {len(texts)} rows from synthetic dataset.")
    return texts, labels


def load_csv(path: str) -> tuple[list[str], list[str]]:
    """Load a custom CSV that has 'text' and 'risk_level' columns."""
    valid = {"high_risk", "moderate_risk", "low_risk"}
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = row.get("text", "").strip()
            l = row.get("risk_level", "").strip().lower()
            if t and l in valid:
                texts.append(t)
                labels.append(l)
    print(f"Loaded {len(texts)} valid rows from {path}")
    return texts, labels


def load_feedback_corrections() -> tuple[list[str], list[str]]:
    """Load human corrections saved by the feedback endpoint."""
    _API_TO_TRAIN = {
        "HIGH_RISK_SELF_HARM": "high_risk",
        "HIGH_RISK_HARM_TO_OTHERS": "high_risk",
        "HIGH_RISK": "high_risk",
        "MODERATE_RISK": "moderate_risk",
        "LOW_RISK": "low_risk",
    }
    try:
        from app.agents.feedback_store import load_corrections
        corrections = load_corrections()
    except Exception as e:
        print(f"Could not load feedback: {e}")
        return [], []

    texts, labels = [], []
    for record in corrections:
        t = record.get("text", "").strip()
        api_label = record.get("correct_label", "").strip()
        train_label = _API_TO_TRAIN.get(api_label)
        if t and train_label:
            texts.append(t)
            labels.append(train_label)

    print(f"Loaded {len(texts)} human corrections from feedback store.")
    return texts, labels


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess(texts: list[str]) -> list[str]:
    """Expand slang / generation language before TF-IDF vectorisation."""
    from src.data.generation_lexicon import expand_generation_language
    print(f"Preprocessing {len(texts)} texts (slang expansion) …")
    return [expand_generation_language(t) for t in texts]


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------

def train(texts: list[str], labels: list[str], eval_mode: bool = True) -> None:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

    # ── Dataset stats ──────────────────────────────────────────────────────
    print(f"\nDataset: {len(texts)} total samples")
    dist = Counter(labels)
    for cls in ["high_risk", "moderate_risk", "low_risk"]:
        cnt = dist.get(cls, 0)
        bar = "#" * int(cnt / len(texts) * 40)
        print(f"  {cls:<18}  {cnt:>5}  ({cnt / len(texts) * 100:.1f}%)  {bar}")

    # ── Vectoriser config ──────────────────────────────────────────────────
    VEC_KWARGS = dict(
        max_features=5000,
        ngram_range=(1, 2),   # unigrams + bigrams
        sublinear_tf=True,    # apply log(1 + tf) — helps with long posts
        min_df=2,             # ignore terms appearing in only one document
        strip_accents="unicode",
        analyzer="word",
    )

    CLASS_ORDER = ["high_risk", "low_risk", "moderate_risk"]  # alphabetical (sklearn default)

    if eval_mode:
        # ── 80 / 20 stratified split ───────────────────────────────────────
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            texts, labels, test_size=0.20, random_state=42, stratify=labels
        )
        print(f"\nTrain / test split: {len(X_train_raw)} / {len(X_test_raw)} samples")

        print("\nFitting TF-IDF vectorizer …")
        vectorizer = TfidfVectorizer(**VEC_KWARGS)
        X_train = vectorizer.fit_transform(X_train_raw)
        X_test  = vectorizer.transform(X_test_raw)
        print(f"  Vocabulary size: {len(vectorizer.vocabulary_)}")

        print("Training Logistic Regression (C=1.0, max_iter=1000) …")
        model = LogisticRegression(C=1.0, max_iter=1000, random_state=42, solver="lbfgs")
        model.fit(X_train, y_train)

        # ── Evaluation ─────────────────────────────────────────────────────
        y_pred = model.predict(X_test)
        acc    = accuracy_score(y_test, y_pred)

        print("\n" + "=" * 65)
        print("  EVALUATION RESULTS  (20% held-out test set)")
        print("=" * 65)
        print(f"\n  Overall accuracy: {acc * 100:.2f}%\n")
        print(classification_report(
            y_test, y_pred,
            target_names=CLASS_ORDER,
            digits=4,
        ))
        print("Confusion Matrix  (rows = actual, cols = predicted)")
        print("  Labels:", CLASS_ORDER)
        cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
        for row_label, row in zip(CLASS_ORDER, cm):
            print(f"  {row_label:<18}  {list(row)}")

        print("\n  What this means:")
        print("  ---------------------------------------------------------")
        print("  Precision = of all predicted HIGH, how many were truly HIGH")
        print("  Recall    = of all true HIGH posts, how many did we catch")
        print("  F1-score  = harmonic mean of precision and recall")
        print("  (High recall on high_risk is critical -- missing a crisis is worse than a false alarm)")
        print("=" * 65)

        # Retrain on full dataset for the production model
        print("\nRetraining on FULL dataset for production model …")
        vectorizer_prod = TfidfVectorizer(**VEC_KWARGS)
        X_full = vectorizer_prod.fit_transform(texts)
        model_prod = LogisticRegression(C=1.0, max_iter=1000, random_state=42, solver="lbfgs")
        model_prod.fit(X_full, labels)
        vectorizer, model = vectorizer_prod, model_prod

    else:
        # ── No eval — just train on everything ────────────────────────────
        print("\nFitting TF-IDF vectorizer …")
        vectorizer = TfidfVectorizer(**VEC_KWARGS)
        X_full = vectorizer.fit_transform(texts)
        print(f"  Vocabulary size: {len(vectorizer.vocabulary_)}")

        print("Training Logistic Regression (C=1.0, max_iter=1000) …")
        model = LogisticRegression(C=1.0, max_iter=1000, random_state=42, solver="lbfgs")
        model.fit(X_full, labels)

    print(f"  Model classes: {list(model.classes_)}")

    # ── Save artifacts ─────────────────────────────────────────────────────
    MODELS_DIR.mkdir(exist_ok=True)
    vec_path = MODELS_DIR / "tfidf_vectorizer.pkl"
    mdl_path = MODELS_DIR / "tfidf_logreg.pkl"

    with open(vec_path, "wb") as f:
        pickle.dump(vectorizer, f)
    with open(mdl_path, "wb") as f:
        pickle.dump(model, f)

    _write_manifest([vec_path, mdl_path])

    vec_kb = vec_path.stat().st_size / 1024
    mdl_kb = mdl_path.stat().st_size / 1024
    print(f"\nSaved -> {vec_path}  ({vec_kb:.0f} KB)")
    print(f"Saved -> {mdl_path}  ({mdl_kb:.0f} KB)")
    print("\nDone! Start your app — the ML tier will load automatically.")
    print("The ML layer adds a weighted probability score to every analysis.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train TF-IDF + Logistic Regression ML tier for the pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to a real CSV dataset with 'text' and 'risk_level' columns. "
             "If omitted, the built-in synthetic dataset is used.",
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="Skip the 80/20 evaluation split and train on all data directly.",
    )
    parser.add_argument(
        "--include-feedback",
        action="store_true",
        help="Merge human corrections from data/feedback/corrections.jsonl into training data.",
    )
    args = parser.parse_args()

    if args.data:
        print(f"Loading dataset from: {args.data}")
        texts, labels = load_csv(args.data)
        if not texts:
            print(
                "ERROR: No valid rows found.\n"
                "Ensure the CSV has 'text' and 'risk_level' columns,\n"
                "and that risk_level is one of: high_risk, moderate_risk, low_risk."
            )
            sys.exit(1)
    else:
        print("No --data path provided. Using built-in synthetic dataset.")
        texts, labels = load_synthetic()

    if args.include_feedback:
        fb_texts, fb_labels = load_feedback_corrections()
        if fb_texts:
            # Weight corrections higher by repeating them 3x
            texts  = texts  + fb_texts  * 3
            labels = labels + fb_labels * 3
            print(f"Merged feedback: {len(fb_texts)} corrections x3 = {len(fb_texts)*3} extra samples.")
        else:
            print("No feedback corrections found — training on base dataset only.")

    texts = preprocess(texts)
    train(texts, labels, eval_mode=not args.no_eval)


def _write_manifest(paths: list[Path]) -> None:
    """Record SHA-256 of freshly trained artifacts. Commit models/manifest.json so the change is reviewed."""
    import json
    from datetime import datetime, timezone

    from app.agents.ml_classifier import MANIFEST_FILE, sha256_file

    manifest_path = MODELS_DIR / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"artifacts": {}}
    for p in paths:
        manifest["artifacts"][p.name] = {
            "sha256": sha256_file(p),
            "produced_by": "scripts/train_ml.py",
            "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Manifest updated -> {manifest_path} (commit it so the new hashes are reviewed)")


if __name__ == "__main__":
    main()


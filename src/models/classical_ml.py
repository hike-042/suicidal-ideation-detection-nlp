from app.artifact_integrity import read_verified, record_candidates
import os
import pickle
import time
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, cohen_kappa_score
)
from sklearn.model_selection import GridSearchCV, cross_validate


def _make_logistic_regression(**kwargs):
    try:
        return LogisticRegression(multi_class="multinomial", **kwargs)
    except TypeError:
        return LogisticRegression(**kwargs)


class ClassicalMLModels:
    """
    Classical machine learning models for 3-class suicidal ideation detection.
    Classes: low_risk=0, moderate_risk=1, high_risk=2
    """

    def __init__(self, models=None, random_state=42):
        if models is not None:
            self.models = models
        else:
            self.models = {
                "logistic_regression": _make_logistic_regression(
                    max_iter=1000, C=1.0, random_state=random_state
                ),
                "linear_svm": CalibratedClassifierCV(
                    LinearSVC(max_iter=2000, random_state=random_state)
                ),
                "random_forest": RandomForestClassifier(
                    n_estimators=200, random_state=random_state, n_jobs=-1
                ),
                "gradient_boosting": GradientBoostingClassifier(
                    n_estimators=100, random_state=random_state
                ),
                "extra_trees": ExtraTreesClassifier(
                    n_estimators=200, random_state=random_state, n_jobs=-1
                ),
                "complement_nb": ComplementNB(),
            }
        self.random_state = random_state
        self.trained_models = {}
        self.training_times = {}
        self.results = {}

    def train_model(self, name, X_train, y_train) -> float:
        """Fits a single model by name and records elapsed time. Returns fit time in seconds."""
        if name not in self.models:
            raise ValueError(f"Model '{name}' not found. Available: {list(self.models.keys())}")
        model = self.models[name]
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start
        self.trained_models[name] = model
        self.training_times[name] = elapsed
        return elapsed

    def train_all(self, X_train, y_train) -> dict:
        """Trains all models sequentially, printing progress. Returns dict of training times."""
        times = {}
        for name in self.models:
            print(f"Training {name}...", end=" ", flush=True)
            elapsed = self.train_model(name, X_train, y_train)
            print(f"done ({elapsed:.1f}s)")
            times[name] = elapsed
        self.training_times.update(times)
        return times

    def predict(self, name, X) -> np.ndarray:
        """Returns class predictions for a trained model."""
        if name not in self.trained_models:
            raise ValueError(f"Model '{name}' has not been trained yet.")
        return self.trained_models[name].predict(X)

    def predict_proba(self, name, X) -> np.ndarray:
        """
        Returns a (n_samples, 3) probability array.
        All default models support this; LinearSVC is wrapped in CalibratedClassifierCV.
        """
        if name not in self.trained_models:
            raise ValueError(f"Model '{name}' has not been trained yet.")
        model = self.trained_models[name]
        if not hasattr(model, "predict_proba"):
            raise ValueError(f"Model '{name}' does not support predict_proba.")
        return model.predict_proba(X)

    def evaluate(self, name, X, y, split_name="test") -> dict:
        """
        Evaluates a trained model, prints a full report, and returns a metrics dict.

        Keys in returned dict:
            accuracy, f1_weighted, f1_macro, f1_low, f1_moderate, f1_high, kappa, roc_auc
        """
        if name not in self.trained_models:
            raise ValueError(f"Model '{name}' has not been trained yet.")

        y_pred = self.predict(name, X)
        target_names = ["Low Risk", "Moderate Risk", "High Risk"]

        print(f"\n=== {name} on {split_name} ===")
        print(classification_report(y, y_pred, target_names=target_names))
        print("Confusion Matrix:")
        print(confusion_matrix(y, y_pred))

        accuracy = accuracy_score(y, y_pred)
        f1_weighted = f1_score(y, y_pred, average="weighted")
        f1_macro = f1_score(y, y_pred, average="macro")
        per_class_f1 = f1_score(y, y_pred, average=None, labels=[0, 1, 2])
        f1_low = float(per_class_f1[0])
        f1_moderate = float(per_class_f1[1])
        f1_high = float(per_class_f1[2])
        kappa = cohen_kappa_score(y, y_pred)

        print(f"  Accuracy:                {accuracy:.4f}")
        print(f"  F1 (weighted):           {f1_weighted:.4f}")
        print(f"  F1 (macro):              {f1_macro:.4f}")
        print(f"  F1 Low Risk:             {f1_low:.4f}")
        print(f"  F1 Moderate Risk:        {f1_moderate:.4f}")
        print(f"  F1 High Risk:            {f1_high:.4f}")
        print(f"  Cohen's Kappa:           {kappa:.4f}")

        roc_auc = None
        try:
            y_proba = self.predict_proba(name, X)
            roc_auc = roc_auc_score(y, y_proba, multi_class="ovr", average="weighted")
            print(f"  ROC-AUC (weighted OvR): {roc_auc:.4f}")
        except Exception as exc:
            print(f"  ROC-AUC: unavailable ({exc})")

        metrics = {
            "accuracy": float(accuracy),
            "f1_weighted": float(f1_weighted),
            "f1_macro": float(f1_macro),
            "f1_low": f1_low,
            "f1_moderate": f1_moderate,
            "f1_high": f1_high,
            "kappa": float(kappa),
            "roc_auc": float(roc_auc) if roc_auc is not None else None,
        }
        self.results[name] = metrics
        return metrics

    def evaluate_all(self, X, y, split_name="test") -> dict:
        """Evaluates all trained models. Returns {model_name: metrics_dict}."""
        all_results = {}
        for name in self.trained_models:
            metrics = self.evaluate(name, X, y, split_name=split_name)
            all_results[name] = metrics
        return all_results

    def get_best_model(self, results=None, metric="f1_weighted") -> str:
        """Returns the name of the best model by the given metric."""
        results = results or self.results
        if not results:
            raise ValueError(
                "No evaluation results found. Call evaluate() or evaluate_all() first."
            )
        best_name = max(results, key=lambda n: results[n].get(metric) or -1)
        return best_name

    def save_model(self, name, path):
        """Saves a single trained model as a pickle file."""
        if name not in self.trained_models:
            raise ValueError(f"Model '{name}' has not been trained yet.")
        with open(path, "wb") as f:
            pickle.dump(self.trained_models[name], f)
        record_candidates([path], produced_by="src/models/classical_ml.py")
        print(f"Saved {name} -> {path}")

    def load_model(self, name, path):
        """Loads a single model from a pickle file into self.trained_models."""
        model = pickle.loads(read_verified(path))  # hash-verified bytes only
        self.trained_models[name] = model
        print(f"Loaded {name} from {path}")

    def save_all(self, directory):
        """Saves all trained models to {directory}/{name}.pkl, plus a meta.json."""
        os.makedirs(directory, exist_ok=True)
        for name, model in self.trained_models.items():
            path = os.path.join(directory, f"{name}.pkl")
            with open(path, "wb") as f:
                pickle.dump(model, f)
            record_candidates([path], produced_by="src/models/classical_ml.py")
            print(f"Saved {name} -> {path}")
        meta = {
            "training_times": self.training_times,
            "results": {
                k: {mk: (float(mv) if mv is not None else None) for mk, mv in v.items()}
                for k, v in self.results.items()
            },
        }
        meta_path = os.path.join(directory, "meta.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"Saved metadata -> {meta_path}")

    def load_all(self, directory):
        """Loads all .pkl model files from a directory and optional meta.json."""
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"Directory not found: {directory}")
        for fname in os.listdir(directory):
            if fname.endswith(".pkl"):
                name = fname[: -len(".pkl")]
                path = os.path.join(directory, fname)
                # Unlisted or modified files raise ArtifactIntegrityError instead of loading.
                self.trained_models[name] = pickle.loads(read_verified(path))
                print(f"Loaded {name} from {path}")
        meta_path = os.path.join(directory, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            self.training_times = meta.get("training_times", {})
            self.results = meta.get("results", {})


def tune_hyperparameters(model_name, X_train, y_train, cv=5) -> GridSearchCV:
    """
    Performs grid-search hyperparameter tuning for the specified classical model.

    Parameters
    ----------
    model_name : str
        One of: logistic_regression, linear_svm, random_forest,
        gradient_boosting, extra_trees, complement_nb
    X_train : array-like
        Feature matrix.
    y_train : array-like
        Target labels.
    cv : int
        Number of cross-validation folds.

    Returns
    -------
    GridSearchCV
        Fitted GridSearchCV object (best estimator is accessible via .best_estimator_).
    """
    param_grids = {
        "logistic_regression": {
            "model": _make_logistic_regression(max_iter=1000, random_state=42),
            "params": {
                "C": [0.01, 0.1, 1, 10],
                "solver": ["lbfgs", "saga"],
            },
        },
        "linear_svm": {
            "model": CalibratedClassifierCV(LinearSVC(max_iter=2000, random_state=42)),
            "params": {
                "estimator__C": [0.01, 0.1, 1, 10],
            },
        },
        "random_forest": {
            "model": RandomForestClassifier(random_state=42, n_jobs=-1),
            "params": {
                "n_estimators": [100, 200],
                "max_depth": [None, 10, 20],
            },
        },
        "gradient_boosting": {
            "model": GradientBoostingClassifier(random_state=42),
            "params": {
                "n_estimators": [50, 100],
                "learning_rate": [0.05, 0.1],
            },
        },
        "extra_trees": {
            "model": ExtraTreesClassifier(random_state=42, n_jobs=-1),
            "params": {
                "n_estimators": [100, 200],
                "max_depth": [None, 10],
            },
        },
        "complement_nb": {
            "model": ComplementNB(),
            "params": {
                "alpha": [0.1, 0.5, 1.0],
            },
        },
    }

    if model_name not in param_grids:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {list(param_grids.keys())}"
        )

    entry = param_grids[model_name]
    grid_search = GridSearchCV(
        estimator=entry["model"],
        param_grid=entry["params"],
        cv=cv,
        scoring="f1_weighted",
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    print(f"Running grid search for '{model_name}' ({cv}-fold CV)...")
    grid_search.fit(X_train, y_train)
    print(f"  Best params:            {grid_search.best_params_}")
    print(f"  Best CV F1 (weighted):  {grid_search.best_score_:.4f}")
    return grid_search

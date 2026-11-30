"""
BERT-based transformer models for suicidal ideation 3-class text
classification.  Uses HuggingFace Transformers and the Trainer API.

Classes
-------
0 — low_risk      : normal social media posts
1 — moderate_risk : depressive language, indirect signals
2 — high_risk     : explicit suicidal ideation
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    pipeline,
    EarlyStoppingCallback,
)
import torch
from torch.utils.data import Dataset as TorchDataset
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


CLASS_NAMES = ["low_risk", "moderate_risk", "high_risk"]
NUM_CLASSES = 3

# Mapping from raw pipeline label strings to 3 risk levels.
# Keys are lower-cased; values are 0/1/2.
_LABEL_TO_RISK: Dict[str, int] = {
    # Emotion model labels (j-hartmann/emotion-english-distilroberta-base)
    "joy": 0,
    "surprise": 0,
    "neutral": 0,
    "disgust": 1,
    "anger": 1,
    "fear": 1,
    "sadness": 2,
    # Generic sentiment labels
    "positive": 0,
    "negative": 2,
    "label_0": 0,
    "label_1": 1,
    "label_2": 2,
    # Explicit crisis labels that may appear in fine-tuned models
    "suicide": 2,
    "crisis": 2,
    "depression": 1,
    "normal": 0,
}


# ---------------------------------------------------------------------------
# Helper dataset
# ---------------------------------------------------------------------------


class _HFDataset(TorchDataset):
    """Internal PyTorch Dataset wrapping HuggingFace tokenizer output."""

    def __init__(self, encodings: dict, labels: Optional[List[int]] = None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx: int) -> dict:
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ---------------------------------------------------------------------------
# TransformerClassifier
# ---------------------------------------------------------------------------


class TransformerClassifier:
    """
    Fine-tune a HuggingFace AutoModelForSequenceClassification model for
    3-class suicidal ideation detection.

    Parameters
    ----------
    model_name : str
        Any HuggingFace model hub identifier (default: distilbert-base-uncased).
    num_labels : int
        Number of output classes (default: 3).
    max_length : int
        Maximum tokenization length; longer inputs are truncated.
    device : str or None
        Force a specific device string (e.g. "cpu", "cuda:0").
        When None, CUDA is used if available.
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_labels: int = NUM_CLASSES,
        max_length: int = 128,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.tokenizer = None
        self.model = None
        self._load_model()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """Load tokenizer and model from HuggingFace Hub."""
        print(f"Loading tokenizer and model: {self.model_name} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels,
            ignore_mismatched_sizes=True,
        )
        self.model.to(self.device)
        print(f"Model loaded on {self.device}  (num_labels={self.num_labels}).")

    # ------------------------------------------------------------------
    # Tokenization
    # ------------------------------------------------------------------

    def tokenize(
        self,
        texts: List[str],
        labels: Optional[List[int]] = None,
    ) -> _HFDataset:
        """
        Tokenize a list of texts and return a dataset ready for the Trainer.

        Parameters
        ----------
        texts  : list of str
        labels : list of int, optional — values in {0, 1, 2}

        Returns
        -------
        _HFDataset
        """
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors=None,
        )
        return _HFDataset(encodings, labels)

    # ------------------------------------------------------------------
    # compute_metrics (used by HuggingFace Trainer)
    # ------------------------------------------------------------------

    def _compute_metrics(self, eval_pred) -> dict:
        """
        Compute accuracy, weighted F1, and per-class F1 for all 3 classes.
        This method is passed to the HuggingFace Trainer.
        """
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)

        # Softmax probabilities (shape N x 3)
        proba = torch.softmax(
            torch.tensor(logits, dtype=torch.float32), dim=1
        ).numpy()

        acc = accuracy_score(labels, preds)
        f1_w = f1_score(labels, preds, average="weighted", zero_division=0)
        f1_m = f1_score(labels, preds, average="macro", zero_division=0)

        per_class_f1 = f1_score(
            labels, preds, average=None, labels=[0, 1, 2], zero_division=0
        )

        # Weighted OvR ROC-AUC
        try:
            roc_auc = roc_auc_score(
                labels, proba, multi_class="ovr", average="weighted"
            )
        except ValueError:
            roc_auc = float("nan")

        result = {
            "accuracy": acc,
            "f1_weighted": f1_w,
            "f1_macro": f1_m,
            "roc_auc_weighted": roc_auc,
        }
        # Per-class F1 for each risk level
        for i, cls_name in enumerate(CLASS_NAMES):
            result[f"f1_{cls_name}"] = float(per_class_f1[i])

        return result

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        train_texts: List[str],
        train_labels: List[int],
        val_texts: List[str],
        val_labels: List[int],
        epochs: int = 3,
        batch_size: int = 16,
        lr: float = 2e-5,
        output_dir: str = "outputs/models/transformer",
    ) -> None:
        """
        Fine-tune the model using the HuggingFace Trainer API.

        Parameters
        ----------
        train_texts, train_labels : training split (labels in {0, 1, 2})
        val_texts, val_labels     : validation split
        epochs                    : number of training epochs
        batch_size                : per-device batch size for train and eval
        lr                        : AdamW learning rate
        output_dir                : directory for checkpoints and logs
        """
        train_dataset = self.tokenize(train_texts, train_labels)
        val_dataset = self.tokenize(val_texts, val_labels)

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=lr,
            weight_decay=0.01,
            warmup_ratio=0.1,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1_weighted",
            greater_is_better=True,
            logging_dir=os.path.join(output_dir, "logs"),
            logging_steps=50,
            fp16=(self.device != "cpu"),
            report_to="none",
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=self._compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )

        print(
            f"Starting fine-tuning: {self.model_name}  "
            f"num_labels={self.num_labels}  epochs={epochs} ..."
        )
        trainer.train()
        self.model = trainer.model
        print("Fine-tuning complete.")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(
        self,
        texts: List[str],
        batch_size: int = 32,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run inference on a list of texts.

        Returns
        -------
        predictions  : np.ndarray of shape (N,)   — hard labels (0, 1, or 2)
        probabilities: np.ndarray of shape (N, 3) — softmax probabilities
        """
        self.model.eval()
        all_preds = []
        all_probs = []

        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            encoding = self.tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**encoding)

            logits = outputs.logits
            probs = torch.softmax(logits, dim=1).cpu().numpy()  # (B, 3)
            preds = probs.argmax(axis=1)
            all_probs.extend(probs)
            all_preds.extend(preds)

        return np.array(all_preds), np.array(all_probs)

    def evaluate(self, texts: List[str], labels: List[int]) -> dict:
        """
        Compute classification metrics on a labelled set.

        Returns
        -------
        dict with keys: accuracy, f1_weighted, f1_macro, precision_weighted,
        recall_weighted, roc_auc_weighted, per_class
        """
        preds, probs = self.predict(texts)
        labels_arr = np.asarray(labels)

        acc = accuracy_score(labels_arr, preds)
        f1_w = f1_score(labels_arr, preds, average="weighted", zero_division=0)
        f1_m = f1_score(labels_arr, preds, average="macro", zero_division=0)
        prec_w = precision_score(labels_arr, preds, average="weighted", zero_division=0)
        rec_w = recall_score(labels_arr, preds, average="weighted", zero_division=0)

        per_class_f1 = f1_score(
            labels_arr, preds, average=None, labels=[0, 1, 2], zero_division=0
        )
        per_class_prec = precision_score(
            labels_arr, preds, average=None, labels=[0, 1, 2], zero_division=0
        )
        per_class_rec = recall_score(
            labels_arr, preds, average=None, labels=[0, 1, 2], zero_division=0
        )

        try:
            roc_auc = roc_auc_score(
                labels_arr, probs, multi_class="ovr", average="weighted"
            )
        except ValueError:
            roc_auc = float("nan")

        per_class = {
            cls: {
                "precision": float(per_class_prec[i]),
                "recall": float(per_class_rec[i]),
                "f1": float(per_class_f1[i]),
            }
            for i, cls in enumerate(CLASS_NAMES)
        }

        metrics = {
            "accuracy": acc,
            "f1_weighted": f1_w,
            "f1_macro": f1_m,
            "precision_weighted": prec_w,
            "recall_weighted": rec_w,
            "roc_auc_weighted": roc_auc,
            "per_class": per_class,
        }
        print(f"TransformerClassifier evaluation: {metrics}")
        return metrics

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save model and tokenizer to *path* directory."""
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"TransformerClassifier saved -> {path}")

    def load(self, path: str) -> None:
        """Load model and tokenizer from *path* directory."""
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.model.to(self.device)
        print(f"TransformerClassifier loaded <- {path}")


# ---------------------------------------------------------------------------
# SimpleTransformerClassifier — zero-shot / pipeline-based baseline
# ---------------------------------------------------------------------------


class SimpleTransformerClassifier:
    """
    Lightweight inference-only classifier using HuggingFace pipelines.

    Provides a zero-shot or task-specific baseline without fine-tuning.
    Pipeline outputs are mapped to the 3 risk levels (low/moderate/high).

    Default model: j-hartmann/emotion-english-distilroberta-base
    (emotions are mapped: joy/surprise/neutral -> 0,
     disgust/anger/fear -> 1, sadness -> 2)

    Parameters
    ----------
    model_name : str
        HuggingFace model hub identifier.
    task : str
        Pipeline task string (default: "text-classification").
    device : int
        Device index for the pipeline.  Use -1 for CPU, >=0 for CUDA.
    label_map : dict or None
        Custom mapping from lower-cased label strings to risk integers
        (0/1/2).  When None the built-in ``_LABEL_TO_RISK`` dict is used.
    """

    DEFAULT_MODEL = "j-hartmann/emotion-english-distilroberta-base"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        task: str = "text-classification",
        device: int = -1,
        label_map: Optional[Dict[str, int]] = None,
    ):
        self.model_name = model_name
        self.task = task
        self.device = device
        self.label_map: Dict[str, int] = label_map if label_map is not None else _LABEL_TO_RISK

        print(f"Loading pipeline: task='{task}', model='{model_name}' ...")
        self._pipeline = pipeline(
            task,
            model=model_name,
            device=device,
            return_all_scores=True,
        )
        print("Pipeline ready.")

    def predict_raw(self, texts: List[str], batch_size: int = 32) -> List[List[dict]]:
        """Return raw pipeline output (list of list of {label, score} dicts)."""
        return self._pipeline(texts, batch_size=batch_size)

    def _scores_to_risk_proba(self, sample_scores: List[dict]) -> np.ndarray:
        """
        Convert a list of {label, score} dicts to a 3-element probability
        vector [p_low, p_moderate, p_high] by summing scores per risk bucket.
        """
        risk_scores = np.zeros(NUM_CLASSES, dtype=float)
        for item in sample_scores:
            risk_idx = self.label_map.get(item["label"].lower(), -1)
            if 0 <= risk_idx < NUM_CLASSES:
                risk_scores[risk_idx] += item["score"]

        total = risk_scores.sum()
        if total > 0:
            return risk_scores / total
        # If nothing mapped, treat all as low-risk
        return np.array([1.0, 0.0, 0.0])

    def predict(
        self, texts: List[str], batch_size: int = 32
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return 3-class predictions and per-class probability matrix.

        The output label (0/1/2) is the argmax of the mapped probability
        vector.

        Returns
        -------
        predictions  : np.ndarray of shape (N,)   — class 0, 1, or 2
        probabilities: np.ndarray of shape (N, 3) — [p_low, p_mod, p_high]
        """
        raw = self.predict_raw(texts, batch_size=batch_size)
        preds = []
        probs = []

        for sample_scores in raw:
            prob_vec = self._scores_to_risk_proba(sample_scores)
            pred = int(prob_vec.argmax())
            preds.append(pred)
            probs.append(prob_vec)

        return np.array(preds), np.array(probs)

    def evaluate(self, texts: List[str], labels: List[int]) -> dict:
        """
        Evaluate the pipeline baseline against ground-truth 3-class labels.

        Returns
        -------
        dict with keys: accuracy, f1_weighted, f1_macro, precision_weighted,
        recall_weighted, per_class
        """
        preds, probs = self.predict(texts)
        labels_arr = np.asarray(labels)

        acc = accuracy_score(labels_arr, preds)
        f1_w = f1_score(labels_arr, preds, average="weighted", zero_division=0)
        f1_m = f1_score(labels_arr, preds, average="macro", zero_division=0)
        prec_w = precision_score(labels_arr, preds, average="weighted", zero_division=0)
        rec_w = recall_score(labels_arr, preds, average="weighted", zero_division=0)

        per_class_f1 = f1_score(
            labels_arr, preds, average=None, labels=[0, 1, 2], zero_division=0
        )
        per_class_prec = precision_score(
            labels_arr, preds, average=None, labels=[0, 1, 2], zero_division=0
        )
        per_class_rec = recall_score(
            labels_arr, preds, average=None, labels=[0, 1, 2], zero_division=0
        )

        per_class = {
            cls: {
                "precision": float(per_class_prec[i]),
                "recall": float(per_class_rec[i]),
                "f1": float(per_class_f1[i]),
            }
            for i, cls in enumerate(CLASS_NAMES)
        }

        metrics = {
            "accuracy": acc,
            "f1_weighted": f1_w,
            "f1_macro": f1_m,
            "precision_weighted": prec_w,
            "recall_weighted": rec_w,
            "per_class": per_class,
        }
        print(
            f"SimpleTransformerClassifier ({self.model_name}) evaluation: "
            f"acc={acc:.4f}  f1_w={f1_w:.4f}  f1_m={f1_m:.4f}"
        )
        return metrics

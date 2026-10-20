"""
Deep learning models (LSTM, TextCNN) for suicidal ideation 3-class text
classification.  Uses PyTorch.

Classes
-------
0 — low_risk      : normal social media posts
1 — moderate_risk : depressive language, indirect signals
2 — high_risk     : explicit suicidal ideation
"""

import io
from app.artifact_integrity import read_verified, record_candidates
import os
import json
import time
from collections import Counter
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score


CLASS_NAMES = ["low_risk", "moderate_risk", "high_risk"]
NUM_CLASSES = 3


# ---------------------------------------------------------------------------
# Neural network architectures
# ---------------------------------------------------------------------------


class LSTMClassifier(nn.Module):
    """
    Bidirectional LSTM classifier for 3-class suicidal ideation text
    classification.

    Parameters
    ----------
    vocab_size : int
        Size of the token vocabulary (including padding and unknown tokens).
    embed_dim : int
        Dimensionality of token embeddings.
    hidden_dim : int
        Number of hidden units per LSTM layer (per direction).
    num_layers : int
        Number of stacked LSTM layers.
    num_classes : int
        Number of output classes (default: 3).
    dropout : float
        Dropout probability applied between LSTM layers and before the
        classification head.
    bidirectional : bool
        Whether to use a bidirectional LSTM.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.dropout = nn.Dropout(dropout)
        directions = 2 if bidirectional else 1
        self.fc = nn.Linear(hidden_dim * directions, num_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x       : LongTensor of shape (batch, seq_len)
        lengths : LongTensor of shape (batch,) — actual sequence lengths

        Returns
        -------
        logits : FloatTensor of shape (batch, num_classes)
        """
        embedded = self.dropout(self.embedding(x))  # (B, T, E)

        # Sort by length descending (required by pack_padded_sequence on CPU)
        lengths_cpu = lengths.cpu()
        sorted_lengths, sort_idx = lengths_cpu.sort(descending=True)
        sorted_embedded = embedded[sort_idx]

        packed = pack_padded_sequence(
            sorted_embedded,
            sorted_lengths.clamp(min=1),
            batch_first=True,
            enforce_sorted=True,
        )
        packed_out, (hidden, _) = self.lstm(packed)
        # hidden: (num_layers * directions, B, hidden_dim)

        # Concatenate the final forward and backward hidden states
        if self.lstm.bidirectional:
            h = torch.cat([hidden[-2], hidden[-1]], dim=1)  # (B, 2*hidden)
        else:
            h = hidden[-1]  # (B, hidden)

        # Restore original order
        _, unsort_idx = sort_idx.sort()
        h = h[unsort_idx]

        logits = self.fc(self.dropout(h))  # (B, num_classes)
        return logits


class TextCNNClassifier(nn.Module):
    """
    Text-CNN classifier using parallel convolutional filters of different sizes,
    adapted for 3-class classification.

    Parameters
    ----------
    vocab_size : int
        Size of the token vocabulary.
    embed_dim : int
        Dimensionality of token embeddings.
    num_filters : int
        Number of output channels (filters) per kernel size.
    filter_sizes : list of int
        Kernel heights (n-gram sizes) for the parallel conv layers.
    num_classes : int
        Number of output classes (default: 3).
    dropout : float
        Dropout probability applied before the final linear layer.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        num_filters: int = 128,
        filter_sizes: List[int] = None,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.5,
    ):
        super().__init__()
        if filter_sizes is None:
            filter_sizes = [2, 3, 4]

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=embed_dim,
                    out_channels=num_filters,
                    kernel_size=fs,
                )
                for fs in filter_sizes
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : LongTensor of shape (batch, seq_len)

        Returns
        -------
        logits : FloatTensor of shape (batch, num_classes)
        """
        embedded = self.embedding(x)              # (B, T, E)
        embedded = embedded.permute(0, 2, 1)      # (B, E, T)

        pooled_outputs = []
        for conv in self.convs:
            conv_out = torch.relu(conv(embedded))  # (B, num_filters, T-fs+1)
            pooled = conv_out.max(dim=2).values    # (B, num_filters)
            pooled_outputs.append(pooled)

        cat = torch.cat(pooled_outputs, dim=1)    # (B, num_filters * len(filter_sizes))
        logits = self.fc(self.dropout(cat))       # (B, num_classes)
        return logits


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------


class Vocabulary:
    """
    Builds and manages a token-to-index vocabulary.

    Special tokens
    --------------
    PAD (index 0) — padding token
    UNK (index 1) — out-of-vocabulary token
    """

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    PAD_IDX = 0
    UNK_IDX = 1

    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.token2idx: dict = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.idx2token: dict = {0: self.PAD_TOKEN, 1: self.UNK_TOKEN}
        self._built = False

    def build(self, texts: List[List[str]]) -> None:
        """
        Build vocabulary from a list of already-tokenized texts.

        Parameters
        ----------
        texts : list of list of str
            Each inner list is a sequence of tokens for one document.
        """
        counter: Counter = Counter()
        for tokens in texts:
            if isinstance(tokens, str):
                tokens = tokens.lower().split()
            counter.update(tokens)

        for token, freq in sorted(counter.items()):
            if freq >= self.min_freq and token not in self.token2idx:
                idx = len(self.token2idx)
                self.token2idx[token] = idx
                self.idx2token[idx] = token

        self._built = True
        print(f"Vocabulary built: {len(self)} tokens (min_freq={self.min_freq})")

    def encode(self, text: List[str]) -> List[int]:
        """Convert a tokenized text to a list of token ids."""
        return [self.token2idx.get(token, self.UNK_IDX) for token in text]

    def __len__(self) -> int:
        return len(self.token2idx)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {"min_freq": self.min_freq, "token2idx": self.token2idx}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        print(f"Vocabulary saved -> {path}")

    def load(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        self.min_freq = data["min_freq"]
        self.token2idx = data["token2idx"]
        self.idx2token = {int(v): k for k, v in self.token2idx.items()}
        self._built = True
        print(f"Vocabulary loaded <- {path}  ({len(self)} tokens)")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class SuicidalIdeationDataset(Dataset):
    """
    PyTorch Dataset that encodes raw texts and returns integer-tensor sequences.

    Parameters
    ----------
    texts : list of str or list of list of str
        Raw texts (strings) or pre-tokenized texts.  When strings are given
        they are whitespace-tokenized.
    labels : list of int
        3-class labels (0 = low_risk, 1 = moderate_risk, 2 = high_risk).
    vocab : Vocabulary
        A built Vocabulary instance.
    max_len : int
        Maximum sequence length; longer sequences are truncated.
    """

    def __init__(
        self,
        texts,
        labels: List[int],
        vocab: Vocabulary,
        max_len: int = 128,
    ):
        self.vocab = vocab
        self.max_len = max_len
        self.labels = labels

        self.encoded = []
        for text in texts:
            if isinstance(text, str):
                tokens = text.lower().split()
            else:
                tokens = text
            ids = vocab.encode(tokens)[:max_len]
            self.encoded.append(ids)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ids = self.encoded[idx]
        x = torch.tensor(ids, dtype=torch.long)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]]):
    """
    Collate a list of (x, y) pairs into padded batch tensors.

    Returns
    -------
    padded_x : LongTensor of shape (batch, max_seq_len)
    lengths   : LongTensor of shape (batch,)
    y         : LongTensor of shape (batch,)
    """
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
    padded_x = pad_sequence(xs, batch_first=True, padding_value=Vocabulary.PAD_IDX)
    y = torch.stack(ys)
    return padded_x, lengths, y


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class DeepLearningTrainer:
    """
    Generic trainer for PyTorch 3-class classification models.

    Parameters
    ----------
    model : nn.Module
        LSTMClassifier, TextCNNClassifier, or any compatible model.
    device : str or torch.device, optional
        If None, CUDA is used when available, otherwise CPU.
    """

    def __init__(self, model: nn.Module, device=None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.model = model.to(self.device)
        print(f"DeepLearningTrainer initialised on {self.device}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _forward(self, batch):
        """Run a single forward pass; handles both LSTM and CNN signatures."""
        if len(batch) == 3:
            x, lengths, y = batch
            x = x.to(self.device)
            lengths = lengths.to(self.device)
            y = y.to(self.device)
            try:
                logits = self.model(x, lengths)
            except TypeError:
                logits = self.model(x)
        else:
            x, y = batch
            x = x.to(self.device)
            y = y.to(self.device)
            logits = self.model(x)
        return logits, y

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train_epoch(
        self,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
    ) -> Tuple[float, float]:
        """
        Run one full training epoch.

        Returns
        -------
        avg_loss : float
        accuracy : float
        """
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_labels = []

        for batch in dataloader:
            optimizer.zero_grad()
            logits, y = self._forward(batch)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.cpu().numpy())

        avg_loss = total_loss / max(len(dataloader), 1)
        acc = accuracy_score(all_labels, all_preds)
        return avg_loss, acc

    def evaluate_epoch(
        self,
        dataloader: DataLoader,
        criterion: nn.Module,
    ) -> Tuple[float, float, np.ndarray, np.ndarray, dict]:
        """
        Evaluate on a dataloader without computing gradients.

        Computes per-class accuracy and macro F1 in addition to overall metrics.

        Returns
        -------
        avg_loss    : float
        accuracy    : float
        predictions : np.ndarray of shape (N,)
        true_labels : np.ndarray of shape (N,)
        extra       : dict with keys macro_f1, per_class_acc
        """
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in dataloader:
                logits, y = self._forward(batch)
                loss = criterion(logits, y)
                total_loss += loss.item()
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(y.cpu().numpy())

        avg_loss = total_loss / max(len(dataloader), 1)
        all_preds_arr = np.array(all_preds)
        all_labels_arr = np.array(all_labels)
        acc = accuracy_score(all_labels_arr, all_preds_arr)

        macro_f1 = f1_score(
            all_labels_arr, all_preds_arr, average="macro", zero_division=0
        )

        # Per-class accuracy: fraction of samples of each true class predicted correctly
        per_class_acc = {}
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            mask = all_labels_arr == cls_idx
            if mask.sum() > 0:
                per_class_acc[cls_name] = float(
                    (all_preds_arr[mask] == cls_idx).mean()
                )
            else:
                per_class_acc[cls_name] = float("nan")

        extra = {"macro_f1": macro_f1, "per_class_acc": per_class_acc}
        return avg_loss, acc, all_preds_arr, all_labels_arr, extra

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 10,
        lr: float = 0.001,
        patience: int = 3,
    ) -> dict:
        """
        Full training loop with early stopping based on validation loss.
        Uses CrossEntropyLoss (supports 3-class targets directly).

        Returns
        -------
        history : dict
            Keys: train_loss, val_loss, train_acc, val_acc,
            val_macro_f1 (lists per epoch).
        """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "val_macro_f1": [],
        }

        best_val_loss = float("inf")
        best_state = None
        epochs_no_improve = 0

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion)
            val_loss, val_acc, _, _, extra = self.evaluate_epoch(val_loader, criterion)
            elapsed = time.time() - t0

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)
            history["val_macro_f1"].append(extra["macro_f1"])

            print(
                f"Epoch {epoch:>3}/{epochs}  "
                f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
                f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
                f"val_macro_f1={extra['macro_f1']:.4f}  "
                f"({elapsed:.1f}s)"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {
                    k: v.clone() for k, v in self.model.state_dict().items()
                }
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(
                        f"Early stopping triggered at epoch {epoch} "
                        f"(no improvement for {patience} epochs)."
                    )
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
            print("Restored best model weights.")

        return history

    def predict(
        self, dataloader: DataLoader
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run inference over a dataloader.

        Returns
        -------
        predictions  : np.ndarray of shape (N,)   — hard labels (0, 1, or 2)
        probabilities: np.ndarray of shape (N, 3) — softmax probabilities
        """
        self.model.eval()
        all_preds = []
        all_probs = []

        with torch.no_grad():
            for batch in dataloader:
                logits, _ = self._forward(batch)
                probs = torch.softmax(logits, dim=1).cpu().numpy()  # (B, 3)
                preds = probs.argmax(axis=1)
                all_preds.extend(preds)
                all_probs.extend(probs)

        return np.array(all_preds), np.array(all_probs)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "model_class": self.model.__class__.__name__,
            },
            path,
        )
        record_candidates([path], produced_by="src/models/deep_learning.py")
        print(f"Model saved -> {path}")

    def load(self, path: str) -> None:
        checkpoint = torch.load(io.BytesIO(read_verified(path)), map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        print(f"Model loaded <- {path}")

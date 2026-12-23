"""Metrics, thresholding and early stopping. Needs NumPy and scikit-learn, not PyTorch."""

import numpy as np
from sklearn.metrics import f1_score

DEFAULT_THRESHOLD = 0.449


class EarlyStopping:
    """Stop when the validation loss has not improved by min_delta for `patience` checks."""

    def __init__(self, patience=7, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        val_loss = float(val_loss)
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        return self.early_stop

    def state_dict(self):
        return {"best_loss": self.best_loss, "counter": self.counter, "early_stop": self.early_stop}


def sigmoid(logits):
    logits = np.asarray(logits, dtype=float)
    # Written in two halves so that large negative values do not overflow.
    positive = logits >= 0
    exp = np.exp(np.where(positive, -logits, logits))
    return np.where(positive, 1 / (1 + exp), exp / (1 + exp))


def apply_threshold(probs, threshold=DEFAULT_THRESHOLD):
    """Return 1 where the probability is strictly above the threshold, else 0."""
    return (np.asarray(probs) > threshold).astype(int)


def compute_macro_f1(y_true, y_pred):
    """Macro F1 over all image and label pairs, flattened into one binary problem."""
    return float(f1_score(np.asarray(y_true).flatten(), np.asarray(y_pred).flatten(), average="macro"))


def find_best_threshold(y_true, probs, grid=None):
    """Return (threshold, macro_f1) for the best threshold on validation data.

    Ties go to the lowest threshold in the grid. Choose the threshold on validation
    data only. A score reported on the same data will be optimistic.
    """
    if grid is None:
        grid = np.arange(0.05, 0.951, 0.005)
    scores = [(float(t), compute_macro_f1(y_true, apply_threshold(probs, t))) for t in grid]
    if not scores:
        raise ValueError("grid must contain at least one threshold")
    return max(scores, key=lambda item: item[1])

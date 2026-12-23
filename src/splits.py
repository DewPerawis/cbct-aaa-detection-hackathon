"""Train and validation split. Needs NumPy only."""

import numpy as np


def split_train_val_indices(n_samples, train_ratio=0.7, seed=None):
    """Return (train, validation) row indices.

    seed=None keeps the file order: the first rows train and the rest validate.
    The original run used this. Any integer seed gives a repeatable random split.

    Neither option groups slices by patient. If one patient has several slices, some
    can land on both sides and make the score too high. For clinical research, split
    by patient ID, for example with scikit-learn's StratifiedGroupKFold.
    """
    if n_samples < 2:
        raise ValueError("at least 2 samples are needed for a split")
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    order = np.arange(n_samples) if seed is None else np.random.default_rng(seed).permutation(n_samples)
    cut = min(max(round(n_samples * train_ratio), 1), n_samples - 1)
    return order[:cut].tolist(), order[cut:].tolist()

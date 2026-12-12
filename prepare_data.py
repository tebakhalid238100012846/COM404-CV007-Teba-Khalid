"""Dataset loading and reproducible 7/3 per-identity splitting."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split

SEED = 42


def load_olivetti(cache_dir: str | Path | None = None):
    """Return (images, flattened_X, labels) for the 400 Olivetti faces."""
    kwargs = {"shuffle": False, "download_if_missing": True}
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        kwargs["data_home"] = str(cache_dir)
    ds = fetch_olivetti_faces(**kwargs)
    images = np.asarray(ds.images, dtype=np.float32)
    X = np.asarray(ds.data, dtype=np.float32)
    y = np.asarray(ds.target, dtype=np.int64)

    if images.shape != (400, 64, 64) or X.shape != (400, 4096):
        raise ValueError(f"Unexpected Olivetti shape: images={images.shape}, X={X.shape}")
    if np.unique(y).size != 40:
        raise ValueError(f"Expected 40 identities, found {np.unique(y).size}")
    if not np.isfinite(X).all() or X.min() < 0 or X.max() > 1:
        raise ValueError("Expected finite grayscale pixels scaled to [0, 1].")
    return images, X, y


def make_reproducible_split(y: np.ndarray, seed: int = SEED):
    """Return sorted train/test indices: 7 train and 3 test per identity."""
    y = np.asarray(y, dtype=np.int64)
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=0.30, random_state=seed, stratify=y
    )
    train_idx = np.sort(train_idx)
    test_idx = np.sort(test_idx)
    train_counts = np.bincount(y[train_idx], minlength=40)
    test_counts = np.bincount(y[test_idx], minlength=40)
    if len(train_idx) != 280 or len(test_idx) != 120:
        raise AssertionError("The split must contain exactly 280 train and 120 test images.")
    if not np.all(train_counts == 7) or not np.all(test_counts == 3):
        raise AssertionError("Every identity must have exactly 7 train and 3 test images.")
    if np.intersect1d(train_idx, test_idx).size:
        raise AssertionError("Data leakage: train/test indices overlap.")
    return train_idx, test_idx

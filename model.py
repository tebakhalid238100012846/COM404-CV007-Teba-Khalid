"""Eigenfaces and Fisherfaces models for COM404 CV-007."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

M_VALUES = list(range(5, 151, 5))


def one_nn(query_features: np.ndarray, train_features: np.ndarray, y_train: np.ndarray):
    """Euclidean 1-NN predictions plus nearest-neighbour positions/distances."""
    q = np.asarray(query_features, dtype=np.float64)
    t = np.asarray(train_features, dtype=np.float64)
    distances = np.linalg.norm(q[:, None, :] - t[None, :, :], axis=2)
    nearest = np.argmin(distances, axis=1)
    predictions = np.asarray(y_train)[nearest]
    nearest_distances = distances[np.arange(len(q)), nearest]
    return predictions.astype(np.int64), nearest.astype(np.int64), nearest_distances


def fit_eigenfaces(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, seed: int = 42):
    """Fit PCA(150) and select M by five-fold CV on training data only."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_scores = {m: [] for m in M_VALUES}

    for inner_train, inner_val in cv.split(X_train, y_train):
        pca_cv = PCA(n_components=150, svd_solver="randomized", random_state=seed)
        z_train = pca_cv.fit_transform(X_train[inner_train])
        z_val = pca_cv.transform(X_train[inner_val])
        for m in M_VALUES:
            pred, _, _ = one_nn(z_val[:, :m], z_train[:, :m], y_train[inner_train])
            fold_scores[m].append(float(accuracy_score(y_train[inner_val], pred)))

    cv_mean = {m: float(np.mean(scores)) for m, scores in fold_scores.items()}
    max_cv = max(cv_mean.values())
    selected_m = min(m for m in M_VALUES if np.isclose(cv_mean[m], max_cv))

    pca = PCA(n_components=150, svd_solver="randomized", random_state=seed)
    train_projection = pca.fit_transform(X_train)
    test_projection = pca.transform(X_test)

    predictions_by_m: dict[int, np.ndarray] = {}
    nearest_by_m: dict[int, np.ndarray] = {}
    distances_by_m: dict[int, np.ndarray] = {}
    for m in M_VALUES:
        pred, nearest, dist = one_nn(test_projection[:, :m], train_projection[:, :m], y_train)
        predictions_by_m[m] = pred
        nearest_by_m[m] = nearest
        distances_by_m[m] = dist

    return {
        "pca": pca,
        "train_projection": train_projection,
        "test_projection": test_projection,
        "cv_scores": cv_mean,
        "selected_m": int(selected_m),
        "predictions_by_m": predictions_by_m,
        "nearest_by_m": nearest_by_m,
        "distances_by_m": distances_by_m,
    }


def fit_fisherfaces(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray):
    """Fit Fisherfaces as PCA(N-C) -> LDA(C-1) -> 1-NN."""
    n_train = int(len(X_train))
    n_classes = int(np.unique(y_train).size)
    pca_components = n_train - n_classes
    lda_components = n_classes - 1
    if pca_components <= 0 or lda_components <= 0:
        raise ValueError("Fisherfaces requires more training samples than classes.")

    pca = PCA(n_components=pca_components, svd_solver="full")
    train_pca = pca.fit_transform(X_train)
    test_pca = pca.transform(X_test)
    lda = LinearDiscriminantAnalysis(solver="svd", n_components=lda_components)
    train_projection = lda.fit_transform(train_pca, y_train)
    test_projection = lda.transform(test_pca)
    return {
        "pca": pca,
        "lda": lda,
        "train_projection": train_projection,
        "test_projection": test_projection,
        "pca_components": pca_components,
        "lda_components": int(train_projection.shape[1]),
    }

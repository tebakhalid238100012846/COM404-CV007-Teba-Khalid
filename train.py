"""Train both CV-007 pipelines and save a reproducible simulator bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
import sklearn

from .model import M_VALUES, fit_eigenfaces, fit_fisherfaces, one_nn
from .prepare_data import SEED, load_olivetti, make_reproducible_split


def run_training(cache_dir: Path | None, output_dir: Path, seed: int = SEED) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    images, X, y = load_olivetti(cache_dir)
    train_idx, test_idx = make_reproducible_split(y, seed=seed)
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    eigen = fit_eigenfaces(X_train, y_train, X_test, seed=seed)
    fisher = fit_fisherfaces(X_train, y_train, X_test)

    eigen_test_accuracy: dict[int, float] = {}
    eigen_predictions: dict[int, np.ndarray] = {}
    eigen_nearest: dict[int, np.ndarray] = {}
    eigen_nearest_distances: dict[int, np.ndarray] = {}
    metrics_by_m: dict[int, dict[str, float]] = {}
    for m in M_VALUES:
        pred, nearest, dist = one_nn(
            eigen["test_projection"][:, :m],
            eigen["train_projection"][:, :m],
            y_train,
        )
        score = float(accuracy_score(y_test, pred))
        eigen_test_accuracy[m] = score
        eigen_predictions[m] = pred
        eigen_nearest[m] = nearest
        eigen_nearest_distances[m] = dist
        metrics_by_m[int(m)] = {
            "cv_accuracy": float(eigen["cv_scores"][m]),
            "test_accuracy": score,
        }

    fisher_predictions, fisher_nearest, fisher_distances = one_nn(
        fisher["test_projection"], fisher["train_projection"], y_train
    )
    fisher_accuracy = float(accuracy_score(y_test, fisher_predictions))
    selected_m = int(eigen["selected_m"])
    selected_m_test_accuracy = eigen_test_accuracy[selected_m]
    best_test_accuracy = max(eigen_test_accuracy.values())
    best_test_m = min(m for m in M_VALUES if np.isclose(eigen_test_accuracy[m], best_test_accuracy))

    np.savez_compressed(
        output_dir / "split_indices.npz", train_idx=train_idx, test_idx=test_idx
    )

    bundle = {
        "schema_version": 1,
        "images": images.astype(np.float32),
        "labels": y.astype(np.int64),
        "train_idx": train_idx.astype(np.int64),
        "test_idx": test_idx.astype(np.int64),
        "X_train": X_train.astype(np.float32),
        "y_train": y_train.astype(np.int64),
        "pca_eigen": eigen["pca"],
        "train_eigen_proj": eigen["train_projection"].astype(np.float32),
        "fisher_pca": fisher["pca"],
        "fisher_lda": fisher["lda"],
        "train_fisher_proj": fisher["train_projection"],
        "metrics_by_m": metrics_by_m,
        "fisher_accuracy": fisher_accuracy,
        "selected_m_cv": selected_m,
        "selected_m_test_accuracy": selected_m_test_accuracy,
        "best_test_m": int(best_test_m),
        "best_test_accuracy": float(best_test_accuracy),
        "fisher_pca_components": int(fisher["pca_components"]),
        "fisher_lda_components": int(fisher["lda_components"]),
        "eigen_predictions_by_m": eigen_predictions,
        "eigen_nearest_by_m": eigen_nearest,
        "eigen_nearest_distances_by_m": eigen_nearest_distances,
        "fisher_predictions": fisher_predictions,
        "fisher_nearest": fisher_nearest,
        "fisher_nearest_distances": fisher_distances,
        "y_test": y_test.astype(np.int64),
    }
    bundle_path = output_dir / "model_bundle.joblib"
    joblib.dump(bundle, bundle_path, compress=3)

    metadata = {
        "project_code": "CV-007",
        "dataset": "Olivetti Faces (AT&T) via scikit-learn",
        "images": int(len(images)),
        "identities": int(np.unique(y).size),
        "image_shape": [64, 64],
        "train_images": int(len(train_idx)),
        "test_images": int(len(test_idx)),
        "images_per_identity_train": 7,
        "images_per_identity_test": 3,
        "random_seed": int(seed),
        "eigenfaces_m_values": M_VALUES,
        "eigenfaces_selected_m_by_training_cv": selected_m,
        "eigenfaces_selected_m_test_accuracy": selected_m_test_accuracy,
        "eigenfaces_best_observed_test_m_descriptive_only": int(best_test_m),
        "eigenfaces_best_observed_test_accuracy_descriptive_only": float(best_test_accuracy),
        "fisherfaces_pca_components": int(fisher["pca_components"]),
        "fisherfaces_lda_components": int(fisher["lda_components"]),
        "fisherfaces_test_accuracy": fisher_accuracy,
        "scikit_learn_version": sklearn.__version__,
        "model_bundle_file": "model_bundle.joblib",
        "note": "PCA/LDA are fitted on training data only; Eigenfaces M selection uses 5-fold CV within training data.",
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"Training images: {len(train_idx)} | Test images: {len(test_idx)}")
    print(f"Eigenfaces CV-selected M: {selected_m}")
    print(f"Eigenfaces test accuracy at selected M: {selected_m_test_accuracy:.4f}")
    print(f"Fisherfaces PCA({fisher['pca_components']}) -> LDA({fisher['lda_components']}) accuracy: {fisher_accuracy:.4f}")
    print(f"Saved model bundle: {bundle_path} ({bundle_path.stat().st_size / (1024 * 1024):.2f} MiB)")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CV-007 face recognition methods")
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "com404_cv007")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_training(args.cache_dir, args.output_dir, args.seed)


if __name__ == "__main__":
    main()

"""Generate CV-007 tables, plots, reconstructions, and real failure examples."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .model import M_VALUES


def _save_accuracy_outputs(bundle: dict, out: Path) -> None:
    selected_m = int(bundle["selected_m_cv"])
    fisher_acc = float(bundle["fisher_accuracy"])
    rows = []
    for m in M_VALUES:
        rows.append({
            "M": m,
            "Eigenfaces_5fold_CV_accuracy": bundle["metrics_by_m"][m]["cv_accuracy"],
            "Eigenfaces_test_accuracy": bundle["metrics_by_m"][m]["test_accuracy"],
            "Fisherfaces_test_accuracy_fixed": fisher_acc,
        })
    pd.DataFrame(rows).to_csv(out / "accuracy_by_m.csv", index=False)

    summary = [
        {
            "Method": "Eigenfaces (PCA + 1-NN)",
            "Configuration": f"M={selected_m} (selected by 5-fold CV on training set)",
            "Test_Accuracy": float(bundle["selected_m_test_accuracy"]),
            "Notes": "Primary baseline score at training-CV-selected M; held-out test evaluated once.",
        },
        {
            "Method": "Fisherfaces (PCA + LDA + 1-NN)",
            "Configuration": f"PCA={bundle['fisher_pca_components']}, LDA={bundle['fisher_lda_components']}",
            "Test_Accuracy": fisher_acc,
            "Notes": "Fixed requested pipeline.",
        },
        {
            "Method": "Eigenfaces best observed test sweep",
            "Configuration": f"M={bundle['best_test_m']}",
            "Test_Accuracy": float(bundle["best_test_accuracy"]),
            "Notes": "Descriptive maximum only; not used for model selection.",
        },
    ]
    pd.DataFrame(summary).to_csv(out / "summary_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(M_VALUES, [bundle["metrics_by_m"][m]["cv_accuracy"] for m in M_VALUES],
            marker="o", linewidth=1.8, label="Eigenfaces 5-fold CV (training only)")
    ax.plot(M_VALUES, [bundle["metrics_by_m"][m]["test_accuracy"] for m in M_VALUES],
            marker="s", linewidth=1.8, label="Eigenfaces held-out test")
    ax.axhline(fisher_acc, linestyle="--", linewidth=2,
               label="Fisherfaces fixed pipeline (held-out test)")
    ax.axvline(selected_m, linestyle=":", linewidth=1.5,
               label=f"CV-selected M={selected_m}")
    ax.set(xlabel="Number of PCA components (M)", ylabel="Accuracy",
           title="Eigenfaces vs Fisherfaces: Accuracy by PCA dimension")
    ax.set_xticks(M_VALUES)
    ax.set_ylim(0, 1.03)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "accuracy_vs_m.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _save_face_space(bundle: dict, out: Path) -> None:
    pca = bundle["pca_eigen"]
    mean_face = np.asarray(pca.mean_).reshape(64, 64)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.imshow(mean_face, cmap="gray", vmin=0, vmax=1)
    ax.set_title("Mean face (training set)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "mean_face.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.5))
    for i, ax in enumerate(axes.flat):
        component = pca.components_[i].reshape(64, 64)
        lim = float(np.max(np.abs(component)))
        ax.imshow(component, cmap="gray", vmin=-lim, vmax=lim)
        ax.set_title(f"Eigenface {i + 1}")
        ax.axis("off")
    fig.suptitle("First 8 Eigenfaces (PCA directions)")
    fig.tight_layout()
    fig.savefig(out / "eigenfaces_grid.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _reconstruct(sample: np.ndarray, m: int, pca) -> np.ndarray:
    z = pca.transform(sample.reshape(1, -1))
    z_m = np.zeros_like(z)
    z_m[:, :m] = z[:, :m]
    return np.clip(pca.inverse_transform(z_m).reshape(64, 64), 0, 1)


def _save_reconstructions(bundle: dict, out: Path) -> None:
    images = bundle["images"]
    labels = bundle["labels"]
    test_idx = bundle["test_idx"]
    selected = []
    seen = set()
    for idx in test_idx:
        label = int(labels[int(idx)])
        if label not in seen:
            selected.append(int(idx))
            seen.add(label)
        if len(selected) == 2:
            break
    fig, axes = plt.subplots(2, 4, figsize=(11, 6))
    titles = ["Original", "M=10", "M=50", "M=150"]
    for row, global_idx in enumerate(selected):
        sample = images[global_idx].reshape(-1)
        axes[row, 0].imshow(images[global_idx], cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_title(titles[0])
        for col, m in enumerate((10, 50, 150), start=1):
            axes[row, col].imshow(_reconstruct(sample, m, bundle["pca_eigen"]),
                                  cmap="gray", vmin=0, vmax=1)
            axes[row, col].set_title(titles[col])
        for ax in axes[row]:
            ax.axis("off")
        axes[row, 0].set_ylabel(f"Employee {int(labels[global_idx]) + 1:02d}")
    fig.suptitle("Face reconstruction using increasing Eigenfaces dimensions")
    fig.tight_layout()
    fig.savefig(out / "reconstructions.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _save_failures(bundle: dict, out: Path) -> None:
    y_test = np.asarray(bundle["y_test"])
    candidates = [(f"Eigenfaces (CV-selected M={bundle['selected_m_cv']})",
                   bundle["eigen_predictions_by_m"][int(bundle["selected_m_cv"])] ,
                   bundle["eigen_nearest_by_m"][int(bundle["selected_m_cv"])] ,
                   bundle["eigen_nearest_distances_by_m"][int(bundle["selected_m_cv"])])]
    candidates.append(("Fisherfaces (fixed PCA+LDA)", bundle["fisher_predictions"],
                       bundle["fisher_nearest"], bundle["fisher_nearest_distances"]))
    for m in sorted(M_VALUES, reverse=True):
        if m == int(bundle["selected_m_cv"]):
            continue
        candidates.append((f"Eigenfaces (M={m})", bundle["eigen_predictions_by_m"][m],
                           bundle["eigen_nearest_by_m"][m],
                           bundle["eigen_nearest_distances_by_m"][m]))

    chosen = []
    used_positions = set()
    for method, preds, nearest, distances in candidates:
        for pos in np.where(np.asarray(preds) != y_test)[0]:
            pos = int(pos)
            if pos in used_positions:
                continue
            chosen.append({
                "test_position": pos,
                "global_image_index": int(bundle["test_idx"][pos]),
                "true_label_zero_based": int(y_test[pos]),
                "predicted_label_zero_based": int(np.asarray(preds)[pos]),
                "method": method,
                "nearest_train_position": int(np.asarray(nearest)[pos]),
                "nearest_distance": float(np.asarray(distances)[pos]),
            })
            used_positions.add(pos)
            if len(chosen) == 2:
                break
        if len(chosen) == 2:
            break

    (out / "failure_examples.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    if not chosen:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, "No misclassifications on this fixed held-out split.",
                ha="center", va="center", fontsize=14)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / "failure_examples.png", dpi=220, bbox_inches="tight")
        plt.close(fig)
        return

    fig, axes = plt.subplots(len(chosen), 2, figsize=(6.5, 3.2 * len(chosen)))
    if len(chosen) == 1:
        axes = np.asarray([axes])
    for row, item in enumerate(chosen):
        global_idx = item["global_image_index"]
        train_pos = item["nearest_train_position"]
        nearest_global = int(bundle["train_idx"][train_pos])
        axes[row, 0].imshow(bundle["images"][global_idx], cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_title(
            f"Test: true Employee {item['true_label_zero_based'] + 1:02d}\n"
            f"Predicted Employee {item['predicted_label_zero_based'] + 1:02d}"
        )
        axes[row, 1].imshow(bundle["images"][nearest_global], cmap="gray", vmin=0, vmax=1)
        axes[row, 1].set_title(f"Nearest training face\n{item['method']} | d={item['nearest_distance']:.3f}")
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle("Actual held-out failure examples")
    fig.tight_layout()
    fig.savefig(out / "failure_examples.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def evaluate(bundle_path: Path, output_dir: Path) -> None:
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle not found: {bundle_path}. Run src.train first.")
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(bundle_path)
    _save_accuracy_outputs(bundle, output_dir)
    _save_face_space(bundle, output_dir)
    _save_reconstructions(bundle, output_dir)
    _save_failures(bundle, output_dir)
    metadata_path = output_dir / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    metadata["generated_visualizations"] = [
        "accuracy_vs_m.png", "mean_face.png", "eigenfaces_grid.png",
        "reconstructions.png", "failure_examples.png", "failure_examples.json",
        "accuracy_by_m.csv", "summary_metrics.csv",
    ]
    metadata["failure_example_count"] = len(json.loads((output_dir / "failure_examples.json").read_text(encoding="utf-8")))
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Evaluation outputs saved to: {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and plot CV-007 results")
    parser.add_argument("--bundle", type=Path, default=Path("results/model_bundle.joblib"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    evaluate(args.bundle, args.output_dir)


if __name__ == "__main__":
    main()

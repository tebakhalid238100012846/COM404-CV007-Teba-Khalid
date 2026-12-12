"""Interactive Eigenfaces vs Fisherfaces demo for COM404 CV-007.

Run after the Colab notebook has generated results/model_bundle.joblib:
    python simulator/app.py --bundle results/model_bundle.joblib --results results --share

The app uses a held-out Olivetti test sample or an uploaded, aligned grayscale face.
Uploaded-face predictions are demonstrations only; test accuracy is reported only
for the fixed held-out test set.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import gradio as gr
import joblib
import numpy as np
from PIL import Image


def load_bundle(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Model bundle not found: {path}. Run all cells in the Colab notebook first."
        )
    bundle = joblib.load(path)
    required = {
        "images", "labels", "train_idx", "test_idx", "X_train", "y_train",
        "pca_eigen", "train_eigen_proj", "fisher_pca", "fisher_lda",
        "train_fisher_proj", "metrics_by_m", "fisher_accuracy", "selected_m_cv",
        "best_test_m", "best_test_accuracy",
    }
    missing = required.difference(bundle)
    if missing:
        raise ValueError(f"The model bundle is incomplete. Missing keys: {sorted(missing)}")
    return bundle


def employee_name(label: int) -> str:
    return f"Employee {int(label) + 1:02d}"


def resize_face(image: np.ndarray) -> np.ndarray:
    """Convert a Gradio image to a 64x64 grayscale float image in [0, 1]."""
    if image is None:
        raise ValueError("Please choose a test image or upload a face image.")
    arr = np.asarray(image)
    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        pil = Image.fromarray(_to_uint8(arr))
        gray = np.asarray(pil.convert("L"))
    else:
        raise ValueError("Unsupported image format. Use a grayscale or RGB image.")
    pil_gray = Image.fromarray(_to_uint8(gray)).convert("L")
    pil_gray = pil_gray.resize((64, 64), Image.Resampling.LANCZOS)
    return np.asarray(pil_gray, dtype=np.float32) / 255.0


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        if arr.size and arr.max() <= 1.0 and arr.min() >= 0.0:
            arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def nearest_two(query: np.ndarray, train_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(query, dtype=np.float64).reshape(1, -1)
    train = np.asarray(train_features, dtype=np.float64)
    d = np.linalg.norm(train - q, axis=1)
    order = np.argsort(d)[:2]
    return order, d[order]


def prediction_block(
    sample: np.ndarray,
    m: int,
    bundle: dict[str, Any],
    source: str,
) -> tuple[str, np.ndarray, str, np.ndarray, np.ndarray]:
    row = sample.reshape(1, -1).astype(np.float32)

    # Eigenfaces: a maximum-150 PCA basis is fitted on training faces only.
    eigen_all = bundle["pca_eigen"].transform(row)
    eigen_train = bundle["train_eigen_proj"][:, :m]
    eig_order, eig_d = nearest_two(eigen_all[:, :m], eigen_train)
    eig_train_pos = int(eig_order[0])
    eig_label = int(bundle["y_train"][eig_train_pos])
    eig_face = bundle["X_train"][eig_train_pos].reshape(64, 64)
    eig_gap = 0.0 if len(eig_d) < 2 or eig_d[1] == 0 else (eig_d[1] - eig_d[0]) / eig_d[1] * 100.0
    eig_text = (
        f"**Eigenfaces prediction:** {employee_name(eig_label)}  \n"
        f"Nearest 1-NN distance: `{eig_d[0]:.4f}` (lower is closer)  \n"
        f"Nearest-vs-second gap: `{eig_gap:.1f}%` (heuristic, not a probability)"
    )

    # Fisherfaces: fixed PCA(N-C) -> LDA(C-1) -> 1-NN pipeline.
    fisher_pca_features = bundle["fisher_pca"].transform(row)
    fisher_features = bundle["fisher_lda"].transform(fisher_pca_features)
    fish_order, fish_d = nearest_two(fisher_features, bundle["train_fisher_proj"])
    fish_train_pos = int(fish_order[0])
    fish_label = int(bundle["y_train"][fish_train_pos])
    fish_face = bundle["X_train"][fish_train_pos].reshape(64, 64)
    fish_gap = 0.0 if len(fish_d) < 2 or fish_d[1] == 0 else (fish_d[1] - fish_d[0]) / fish_d[1] * 100.0
    fish_text = (
        f"**Fisherfaces prediction:** {employee_name(fish_label)}  \n"
        f"Nearest 1-NN distance: `{fish_d[0]:.4f}` (lower is closer)  \n"
        f"Nearest-vs-second gap: `{fish_gap:.1f}%` (heuristic, not a probability)"
    )

    if source == "held-out test set":
        eig_acc = float(bundle["metrics_by_m"][int(m)]["test_accuracy"])
        fish_acc = float(bundle["fisher_accuracy"])
        stats = (
            f"**Held-out test performance at M={m}:** Eigenfaces `{eig_acc*100:.2f}%`  |  "
            f"Fisherfaces fixed pipeline `{fish_acc*100:.2f}%`  \n"
            f"M was selected using 5-fold CV on training data only: `M={bundle['selected_m_cv']}`."
        )
    else:
        stats = (
            "**Uploaded image:** this prediction is a live demonstration only. "
            "Test accuracy is calculated only on the 120 held-out dataset images; "
            "it is not meaningful to assign test accuracy to one uploaded image."
        )

    return eig_text, eig_face, fish_text, fish_face, stats


def reconstruct(sample: np.ndarray, m: int, pca: Any) -> np.ndarray:
    z = pca.transform(sample.reshape(1, -1).astype(np.float32))
    z_truncated = np.zeros_like(z)
    z_truncated[:, :m] = z[:, :m]
    rebuilt = pca.inverse_transform(z_truncated).reshape(64, 64)
    return np.clip(rebuilt, 0.0, 1.0)


def create_demo(bundle_path: Path, results_dir: Path) -> gr.Blocks:
    bundle = load_bundle(bundle_path)
    results_dir = Path(results_dir)
    required_images = ["mean_face.png", "eigenfaces_grid.png", "failure_examples.png"]
    for name in required_images:
        if not (results_dir / name).exists():
            raise FileNotFoundError(f"Missing {results_dir / name}. Run the notebook to generate results first.")

    test_options = []
    for pos, global_idx in enumerate(bundle["test_idx"]):
        label = int(bundle["labels"][int(global_idx)])
        test_options.append((f"{employee_name(label)} · test image {pos + 1:03d}", str(pos)))

    def run_test(pos_text: str, m: int):
        pos = int(pos_text)
        global_idx = int(bundle["test_idx"][pos])
        sample = bundle["images"][global_idx].reshape(-1)
        eig_text, eig_match, fish_text, fish_match, stats = prediction_block(
            sample, int(m), bundle, "held-out test set"
        )
        true_label = int(bundle["labels"][global_idx])
        header = f"**Ground truth:** {employee_name(true_label)}\n\n{stats}"
        rebuilt = reconstruct(sample, int(m), bundle["pca_eigen"])
        return sample.reshape(64, 64), rebuilt, eig_text, eig_match, fish_text, fish_match, header

    def run_upload(image: np.ndarray, m: int):
        sample = resize_face(image)
        eig_text, eig_match, fish_text, fish_match, stats = prediction_block(
            sample.reshape(-1), int(m), bundle, "uploaded image"
        )
        rebuilt = reconstruct(sample.reshape(-1), int(m), bundle["pca_eigen"])
        return sample, rebuilt, eig_text, eig_match, fish_text, fish_match, stats

    with gr.Blocks(title="CV-007 | Eigenfaces vs Fisherfaces") as demo:
        gr.Markdown(
            """
            # CV-007 · Eigenfaces vs Fisherfaces
            **Face identification for 40 simulated employee identities**  
            Olivetti Faces · 7 train + 3 held-out test images per identity · fixed seed 42

            <div class="small-note">Distances are not calibrated probabilities. The app compares 1-NN neighbours in each learned feature space.</div>
            """
        )
        with gr.Tab("Held-out test images"):
            with gr.Row():
                test_dropdown = gr.Dropdown(
                    choices=test_options,
                    value=test_options[0][1],
                    label="Choose a held-out test image",
                    scale=3,
                )
                m_slider = gr.Slider(5, 150, value=int(bundle["selected_m_cv"]), step=5, label="Eigenfaces PCA components (M)", scale=4)
            with gr.Row():
                with gr.Column():
                    original_out = gr.Image(label="Selected test face", image_mode="L", interactive=False)
                with gr.Column():
                    reconstruction_out = gr.Image(label="Eigenfaces reconstruction at selected M", image_mode="L", interactive=False)
            with gr.Row():
                with gr.Column():
                    eigen_text = gr.Markdown()
                    eigen_match = gr.Image(label="Nearest training face · Eigenfaces", image_mode="L", interactive=False)
                with gr.Column():
                    fisher_text = gr.Markdown()
                    fisher_match = gr.Image(label="Nearest training face · Fisherfaces", image_mode="L", interactive=False)
            performance_text = gr.Markdown()
            test_inputs = [test_dropdown, m_slider]
            test_outputs = [original_out, reconstruction_out, eigen_text, eigen_match, fisher_text, fisher_match, performance_text]
            test_dropdown.change(run_test, inputs=test_inputs, outputs=test_outputs)
            m_slider.change(run_test, inputs=test_inputs, outputs=test_outputs)
            demo.load(run_test, inputs=test_inputs, outputs=test_outputs)

        with gr.Tab("Upload an aligned face"):
            gr.Markdown(
                "Upload a frontal, centered face image. The app converts it to grayscale and resizes it to 64×64. "
                "A casual phone photo may not match the dataset's controlled pose, framing, or lighting, so treat this as a demonstration."
            )
            with gr.Row():
                upload_input = gr.Image(type="numpy", label="Upload face image")
                upload_slider = gr.Slider(5, 150, value=int(bundle["selected_m_cv"]), step=5, label="Eigenfaces PCA components (M)")
            upload_button = gr.Button("Compare both methods", variant="primary")
            with gr.Row():
                upload_original = gr.Image(label="Normalized 64×64 input", image_mode="L")
                upload_reconstruction = gr.Image(label="Eigenfaces reconstruction", image_mode="L")
            with gr.Row():
                with gr.Column():
                    upload_eigen_text = gr.Markdown()
                    upload_eigen_match = gr.Image(label="Nearest training face · Eigenfaces", image_mode="L")
                with gr.Column():
                    upload_fisher_text = gr.Markdown()
                    upload_fisher_match = gr.Image(label="Nearest training face · Fisherfaces", image_mode="L")
            upload_stats = gr.Markdown()
            upload_button.click(
                run_upload,
                inputs=[upload_input, upload_slider],
                outputs=[upload_original, upload_reconstruction, upload_eigen_text, upload_eigen_match, upload_fisher_text, upload_fisher_match, upload_stats],
            )
            upload_slider.release(
                run_upload,
                inputs=[upload_input, upload_slider],
                outputs=[upload_original, upload_reconstruction, upload_eigen_text, upload_eigen_match, upload_fisher_text, upload_fisher_match, upload_stats],
            )

        with gr.Tab("Learned face space & error analysis"):
            gr.Markdown("### Mean face")
            gr.Image(value=str(results_dir / "mean_face.png"), label="Mean face computed from training images only", interactive=False)
            gr.Markdown("### First 8 eigenfaces")
            gr.Image(value=str(results_dir / "eigenfaces_grid.png"), label="First eight PCA eigenvectors (normalized for display)", interactive=False)
            gr.Markdown("### Real failure examples")
            gr.Image(value=str(results_dir / "failure_examples.png"), label="Misclassified held-out examples (if any)", interactive=False)
            gr.Markdown(
                "The error examples are selected from actual held-out predictions. If the fixed split produces no misclassification, "
                "the saved figure states that instead of inventing a failure."
            )

        gr.Markdown(
            f"---\n**Training-CV selected M:** {bundle['selected_m_cv']}  ·  "
            f"**Best observed Eigenfaces test M (descriptive only):** {bundle['best_test_m']}  ·  "
            f"**Fisherfaces:** PCA({bundle['fisher_pca_components']}) → LDA({bundle['fisher_lda_components']}) → 1-NN"
        )
    demo.cv007_css = """
    .gradio-container {max-width: 1180px !important; margin: auto !important;}
    .title-wrap {text-align:center;}
    .small-note {font-size: 0.92em; opacity: 0.85;}
    """
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="COM404 CV-007 interactive simulator")
    parser.add_argument("--bundle", type=Path, default=Path("results/model_bundle.joblib"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share URL")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    args = parser.parse_args()
    demo = create_demo(args.bundle, args.results)
    demo.launch(
        share=args.share,
        server_name=args.server_name,
        server_port=args.server_port,
        show_error=True,
        theme=gr.themes.Soft(),
        css=demo.cv007_css,
    )


if __name__ == "__main__":
    main()

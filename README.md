# COM404 — CV-007: Eigenfaces vs. Fisherfaces for Face Identification

**Student:** Taiba Khalid Nasser Abdul Qader Al-Hadithi  
**University:** Al-Farabi University  
**Course:** COM404 — Computer Vision  
**Study:** Morning Studies  
**Project code:** CV-007

## 1. Problem

This project compares two classical face-identification pipelines for a small-office scenario with 40 employee identities. Eigenfaces (PCA + 1-Nearest Neighbor) is used as the baseline, while Fisherfaces (PCA + LDA + 1-Nearest Neighbor) is evaluated as the comparison method. Performance is measured on a fixed, identity-balanced held-out test set.

## 2. Dataset and preprocessing

- **Dataset:** Olivetti Faces (AT&T), loaded using `sklearn.datasets.fetch_olivetti_faces`.
- **Size:** 400 grayscale face images from 40 identities (10 images per identity).
- **Image dimensions:** 64 × 64 pixels (4,096 input features per image).
- **Split:** 7 training images and 3 test images per identity (280 training and 120 test images).
- **Random seed:** 42.
- The raw dataset is downloaded by scikit-learn and is not stored in this repository.

Dataset documentation: [Scikit-learn — Olivetti Faces](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html).

## 3. Method

### 3.1 Eigenfaces — baseline

1. Fit PCA using the 280 training images only, with a maximum of 150 components.
2. Evaluate `M = 5, 10, ..., 150` using Euclidean 1-Nearest Neighbor (1-NN).
3. Select `M` using stratified 5-fold cross-validation within the training partition only.
4. Refit the final PCA representation on all 280 training images and evaluate on the 120 held-out images.

The training-only cross-validation selected **M = 85**.

### 3.2 Fisherfaces — comparison method

The fixed Fisherfaces pipeline is:

`PCA(N − C = 240) → LDA(C − 1 = 39) → Euclidean 1-NN`

where `N = 280` training images and `C = 40` identities. PCA and LDA are fitted using training data only. Fisherfaces remains fixed while the Eigenfaces component count `M` is varied.

### 3.3 Data-leakage controls

- The train/test split is fixed using random seed 42.
- Each identity contributes exactly 7 training and 3 test images.
- PCA and LDA are fitted only on the training partition.
- Eigenfaces model selection uses 5-fold cross-validation within the training partition.
- The held-out test set is not used to select the final Eigenfaces component count.

## 4. Experimental results

| Method | Configuration | Held-out test accuracy | Correct predictions |
|---|---|---:|---:|
| Eigenfaces (baseline) | PCA + Euclidean 1-NN; `M = 85`, selected by training-only 5-fold CV | **93.33%** | 112 / 120 |
| Fisherfaces | PCA(240) + LDA(39) + Euclidean 1-NN | **64.17%** | 77 / 120 |
| Eigenfaces test-sweep maximum (descriptive only) | `M = 55`; not used for model selection | 93.33% | 112 / 120 |

The mean 5-fold cross-validation accuracy for Eigenfaces at the selected `M = 85` was **88.93%**. On this fixed test split, Eigenfaces exceeded Fisherfaces by **29.17 percentage points**. The test-sweep maximum at `M = 55` is reported descriptively only; the final Eigenfaces setting remains `M = 85`, selected without using held-out test data.

Detailed tables: [accuracy_by_m.csv](./accuracy_by_m.csv) · [summary_metrics.csv](./summary_metrics.csv).

### Accuracy versus number of Eigenfaces components

![Accuracy versus Eigenfaces PCA components](https://raw.githubusercontent.com/tebakhalid238100012846/COM404-CV007-Teba-Khalid/main/accuracy_vs_m.png)

### Mean face

![Mean face computed from the training set](https://raw.githubusercontent.com/tebakhalid238100012846/COM404-CV007-Teba-Khalid/main/mean_face.png)

### First eight Eigenfaces

![First eight Eigenfaces](https://raw.githubusercontent.com/tebakhalid238100012846/COM404-CV007-Teba-Khalid/main/eigenfaces_grid.png)

### Face reconstruction

The figure compares two held-out faces with PCA reconstructions at `M = 10`, `M = 50`, and `M = 150`.

![Face reconstruction at M 10, 50, and 150](https://raw.githubusercontent.com/tebakhalid238100012846/COM404-CV007-Teba-Khalid/main/reconstructions.png)

### Failure analysis

Two actual Eigenfaces errors at the cross-validation-selected setting (`M = 85`) are shown below:

- Employee 01 was predicted as Employee 40; nearest-neighbor distance: **6.0277**.
- Employee 04 was predicted as Employee 40; nearest-neighbor distance: **5.3436**.

These examples document identity confusion in the held-out samples; they do not, by themselves, establish a single cause for the misclassification.

![Actual held-out Eigenfaces failure examples](https://raw.githubusercontent.com/tebakhalid238100012846/COM404-CV007-Teba-Khalid/main/failure_examples.png)

## 5. Interactive simulator

The Gradio simulator compares Eigenfaces and Fisherfaces predictions for selected held-out images, allows an aligned face image to be uploaded for demonstration, provides an Eigenfaces component slider from `M = 5` to `M = 150`, and displays face reconstruction, nearest training examples, the mean face, the first eight Eigenfaces, and recorded failure examples.

Nearest-neighbor distances and nearest-versus-second-nearest gaps are similarity indicators, not calibrated probabilities. Predictions for uploaded images are demonstrations; the reported accuracies refer only to the fixed 120-image held-out test set.

- [Interactive simulator source (`app.py`)](./app.py)
- [Google Colab notebookن]([./CV-007_Eigenfaces_vs_Fisherfaces_Colab.ipynb](https://colab.research.google.com/drive/1X011gUwY8m8OITV6YyJMVo5z_QkKxdWO?usp=sharing))

## 6. Implementation files

The current repository contains the submitted implementation files at its top level:

- Data preparation: [`prepare_data.py`](./prepare_data.py)
- Model definitions: [`model.py`](./model.py)
- Training: [`train.py`](./train.py)
- Evaluation and result generation: [`evaluate.py`](./evaluate.py)
- Simulator: [`app.py`](./app.py)
- Dependencies: [`requirements.txt`](./requirements.txt)
- Saved model bundle: [`model_bundle.joblib`](./model_bundle.joblib)

The Colab notebook downloads the dataset, performs the fixed split, runs both methods, generates the evaluation figures and tables, saves the model bundle, and launches the simulator.

## 7. References and AI-tool disclosure

- Olivetti Faces dataset: [Scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html).
- PCA and Linear Discriminant Analysis: [Scikit-learn documentation](https://scikit-learn.org/stable/).
- Interactive interface: [Gradio documentation](https://www.gradio.app/docs).

   **AI-tool disclosure:** AI tools were used as development assistance for code-organization suggestions, debugging support, and drafting documentation. The experiments were executed using the submitted implementation; the generated metrics, figures, model bundle, and failure examples are included in this repository. The student is responsible for understanding and explaining the implementation and its results.

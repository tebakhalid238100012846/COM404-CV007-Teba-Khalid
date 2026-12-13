# Data

This directory contains the dataset retrieval script only. The Olivetti Faces
images are downloaded automatically with `sklearn.datasets.fetch_olivetti_faces`
and cached outside the repository by default.

Run from the repository root:

```bash
python data/download_data.py
```

Do not upload the raw dataset or scikit-learn cache to GitHub.

"""Download/check the public Olivetti Faces dataset via scikit-learn.

The dataset is cached outside this Git repository by default. No raw images are
written into the repository, keeping the repository small and reproducible.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.datasets import fetch_olivetti_faces


def main() -> None:
    parser = argparse.ArgumentParser(description="Download/check Olivetti Faces")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "com404_cv007",
        help="Dataset cache directory (default: ~/.cache/com404_cv007)",
    )
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    dataset = fetch_olivetti_faces(
        data_home=str(args.cache_dir), shuffle=False, download_if_missing=True
    )
    print(f"Dataset ready: {len(dataset.images)} images")
    print(f"Image shape: {dataset.images.shape[1:]} grayscale")
    print(f"Identities: {len(set(dataset.target.tolist()))}")
    print(f"Cache location: {args.cache_dir.resolve()}")


if __name__ == "__main__":
    main()

"""Shared dataset selection and file paths for the K-means project."""

import os
from pathlib import Path

SUPPORTED_DATASETS = ("iris", "wine")
ROOT = Path(__file__).resolve().parents[1]


def get_dataset_name() -> str:
    """Return the selected dataset (Iris by default)."""
    dataset = os.environ.get("KMEANS_DATASET", "iris").strip().lower()
    if dataset not in SUPPORTED_DATASETS:
        choices = ", ".join(SUPPORTED_DATASETS)
        raise ValueError(
            f"Unsupported dataset '{dataset}'. Choose one of: {choices}."
        )
    return dataset


def get_dataset_paths(dataset: str | None = None) -> dict[str, Path]:
    """Return all dataset-specific input and metric paths."""
    selected = dataset or get_dataset_name()
    if selected not in SUPPORTED_DATASETS:
        choices = ", ".join(SUPPORTED_DATASETS)
        raise ValueError(
            f"Unsupported dataset '{selected}'. Choose one of: {choices}."
        )

    data_dir = ROOT / "data"
    return {
        "features": data_dir / f"{selected}.csv",
        "labels": data_dir / f"{selected}_labels.csv",
        "metric": data_dir / f"{selected}_mahalanobis_metric.npz",
    }

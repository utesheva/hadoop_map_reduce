"""Streaming data access and Mahalanobis metric utilities.

Production code reads feature CSVs through :func:`iter_feature_rows`; it never
constructs an in-memory matrix containing all observations. Covariance is
computed online with O(d^2) working memory.
"""
import csv
from pathlib import Path
import numpy as np
from dataset_config import get_dataset_name, get_dataset_paths

DATASET = get_dataset_name()
PATHS = get_dataset_paths(DATASET)
DATA_PATH = PATHS["features"]
METRIC_PATH = PATHS["metric"]

def iter_feature_rows(path: Path):
    """Yield (feature_names, row) from CSV without retaining the dataset."""
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        feature_names = [name for name in reader.fieldnames if name != "id"]
        if not feature_names:
            raise ValueError(f"CSV has no feature columns: {path}")
        for line_number, row in enumerate(reader, start=2):
            values = np.asarray(
                [float(row[name]) for name in feature_names],
                dtype=np.float64,
            )
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Non-finite feature value at line {line_number}")
            yield feature_names, values



def count_features(path: Path):
    """Return row count and feature names using bounded memory."""
    count = 0
    feature_names = None
    for names, _ in iter_feature_rows(path):
        if feature_names is None:
            feature_names = names
        elif names != feature_names:
            raise ValueError("Feature columns changed while reading the CSV.")
        count += 1
    if feature_names is None:
        raise ValueError(f"No data rows found in {path}")
    return count, feature_names


def fit_mahalanobis_metric_streaming(path: Path, regularization=1e-6):
    """
    Compute sample covariance in one pass using Welford's online algorithm.

    Memory complexity is O(d^2), where d is the number of features,
    rather than O(n*d), where n is the number of rows.
    """
    count = 0
    mean = None
    m2 = None
    feature_names = None

    for names, row in iter_feature_rows(path):
        if feature_names is None:
            feature_names = names
            d = len(names)
            mean = np.zeros(d, dtype=np.float64)
            m2 = np.zeros((d, d), dtype=np.float64)
        elif names != feature_names:
            raise ValueError("Feature columns changed while reading the CSV.")

        count += 1
        delta = row - mean
        mean += delta / count
        delta_after = row - mean
        m2 += np.outer(delta, delta_after)

    if count < 2:
        raise ValueError("At least two rows are required to estimate covariance.")

    covariance = m2 / (count - 1)
    scale = float(np.trace(covariance) / len(feature_names))
    covariance_reg = covariance + regularization * scale * np.eye(len(feature_names))
    np.linalg.cholesky(covariance_reg)
    precision = np.linalg.solve(covariance_reg, np.eye(len(feature_names)))
    precision = (precision + precision.T) / 2
    return covariance, covariance_reg, precision, feature_names, count



def mahalanobis_squared(x, y, precision):
    """
    Calculates squared Mahalanobis distance.
    """
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    squared_distance = float(diff.T @ precision @ diff)
    return max(squared_distance, 0.0)


def mahalanobis_distance(x, y, precision):
    """
    Calculates Mahalanobis distance.
    """
    return np.sqrt(
        mahalanobis_squared(x, y, precision)
    )

def save_mahalanobis_metric(path: Path | None = None):
    """Calculate and save the regularized Mahalanobis metric out of core."""
    covariance, covariance_reg, precision, feature_names, n_samples = (
        fit_mahalanobis_metric_streaming(DATA_PATH)
    )
    output_path = path or METRIC_PATH
    np.savez(
        output_path,
        covariance=covariance,
        covariance_reg=covariance_reg,
        precision=precision,
        feature_names=np.asarray(feature_names),
        n_samples=np.asarray(n_samples),
    )
    print(f"Objects processed: {n_samples}")
    print(f"Features: {len(feature_names)}")
    print(f"Metric saved to: {output_path}")


if __name__ == "__main__":
    save_mahalanobis_metric(METRIC_PATH)
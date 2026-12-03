import csv
from pathlib import Path
import numpy as np
from dataset_config import get_dataset_name, get_dataset_paths

DATASET = get_dataset_name()
PATHS = get_dataset_paths(DATASET)
DATA_PATH = PATHS["features"]
METRIC_PATH = PATHS["metric"]

def load_features(path: Path):
    """
    Loads features from CSV.

    Returns:
        X: feature matrix (n_samples, n_features)
        feature_names: list of feature names
    """
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        feature_names = [name for name in reader.fieldnames
                         if name != "id"]
        rows = [[float(row[name]) for name in feature_names]
                for row in reader]
    X = np.asarray(rows, dtype=np.float64)
    return X, feature_names


def fit_mahalanobis_metric(X, regularization=1e-6):
    """
    Calculates covariance matrix and inverse regularized
    covariance matrix.
    """
    X = np.asarray(X, dtype=np.float64)
    n_features = X.shape[1]
    covariance = np.cov(X, rowvar=False)
    scale = np.trace(covariance) / n_features
    regularized_covariance = covariance + regularization * scale * np.eye(n_features)
    np.linalg.cholesky(regularized_covariance)
    precision = np.linalg.solve(
        regularized_covariance,
        np.eye(n_features)
    )
    precision = (precision + precision.T) / 2
    return covariance, regularized_covariance, precision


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
    """
    Saves covariance and precision matrices to a .npz file.
    """
    X, feature_names = load_features(DATA_PATH)
    covariance, covariance_reg, precision = fit_mahalanobis_metric(X)
    output_path = path or METRIC_PATH
    np.savez(
        output_path,
        covariance=covariance,
        covariance_reg=covariance_reg,
        precision=precision,
        feature_names=np.asarray(feature_names)
    )
    print(f"\nMetric saved to: {output_path}")


if __name__ == "__main__":
    save_mahalanobis_metric(METRIC_PATH)
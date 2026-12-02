import csv
import sys
import numpy as np
from pathlib import Path

from src.kmeans_base import load_mr_state, assign_clusters


def mapper():
    if len(sys.argv) != 2:
        raise ValueError("Usage: mapper.py <state_file>")
    state_path = Path(sys.argv[1])
    centroids, precision, feature_names = load_mr_state(state_path)
    n_features = len(feature_names)
    for line_number, line in enumerate(sys.stdin, start=1):
        if not line.strip():
            continue
        row = next(csv.reader([line]))
        if not row:
            continue
        if row[0].strip().lower() == "id":
            continue
        if len(row) != n_features + 1:
            raise ValueError(f"Invalid row at line {line_number}: {row}")
        X = np.asarray(row[1:], dtype=np.float64)
        if not np.all(np.isfinite(X)):
            raise ValueError(f"Invalid features at line {line_number}")
        labels, _ = assign_clusters(
            X.reshape(1, -1),
            centroids,
            precision
        )
        cluster_id = int(labels[0])
        values = [1] + X.tolist()
        print(f"{cluster_id}\t" + ",".join(format(value, ".10g") for value in values))

if __name__ == "__main__":
    mapper()
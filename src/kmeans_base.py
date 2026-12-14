"""Out-of-core local K-means baseline with Mahalanobis distance."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from distance import iter_feature_rows, count_features, mahalanobis_distance
from dataset_config import get_dataset_name, get_dataset_paths

ROOT = Path(__file__).resolve().parents[1]
DATASET = get_dataset_name()
PATHS = get_dataset_paths(DATASET)
DATA_PATH = PATHS["features"]
METRIC_PATH = PATHS["metric"]

def get_output_dir(k: int) -> Path:
    """Return an output directory isolated by cluster count and dataset."""
    if k < 1:
        raise ValueError("k must be a positive integer.")
    return ROOT / f"output_{k}" / DATASET

def get_state_dir(k: int) -> Path:
    """Return a state directory isolated by cluster count and dataset."""
    if k < 1:
        raise ValueError("k must be a positive integer.")
    return ROOT / f"state_{k}" / DATASET


def load_precision_matrix():
    with np.load(METRIC_PATH) as metric:
        precision = np.asarray(metric["precision"], dtype=np.float64)
        feature_names = metric["feature_names"].tolist()
    np.linalg.cholesky(precision)
    return precision, feature_names


def reservoir_sample(path, sample_size, random_state):
    """Uniform reservoir sample; memory is O(sample_size * n_features)."""
    rng = np.random.default_rng(random_state)
    sample = []
    count = 0
    feature_names = None
    for names, row in iter_feature_rows(path):
        if feature_names is None:
            feature_names = names
        elif names != feature_names:
            raise ValueError("Feature columns changed while reading the CSV.")
        count += 1
        if len(sample) < sample_size:
            sample.append(row.copy())
        else:
            index = int(rng.integers(count))
            if index < sample_size:
                sample[index] = row.copy()
    if not sample:
        raise ValueError(f"No data rows found in {path}")
    return np.asarray(sample), feature_names, count


def initialize_centroids(sample, k, precision, rng):
    """K-means++ initialization on the bounded reservoir sample."""
    n = len(sample)
    if k > n:
        raise ValueError(f"k={k} exceeds initialization sample size {n}.")
    selected = [int(rng.integers(n))]
    centroids = [sample[selected[0]].copy()]
    for _ in range(1, k):
        distances = np.full(n, np.inf)
        for center in centroids:
            diff = sample - center
            d2 = np.einsum("nd,de,ne->n", diff, precision, diff)
            distances = np.minimum(distances, np.maximum(d2, 0.0))
        distances[selected] = 0.0
        total = float(distances.sum())
        if total <= 0:
            remaining = np.setdiff1d(np.arange(n), np.asarray(selected))
            index = int(rng.choice(remaining))
        else:
            index = int(rng.choice(n, p=distances / total))
        selected.append(index)
        centroids.append(sample[index].copy())
    return np.asarray(centroids)


def assign_one(row, centroids, precision):
    diff = centroids - row
    d2 = np.einsum("kd,de,ke->k", diff, precision, diff)
    d2 = np.maximum(d2, 0.0)
    cluster = int(np.argmin(d2))
    return cluster, float(d2[cluster])


def evaluate_stream(path, centroids, precision, k, assignment_path=None):
    """One-pass assignment, inertia and cluster sizes; optionally write CSV."""
    sizes = np.zeros(k, dtype=np.int64)
    inertia = 0.0
    count = 0
    feature_names = None
    output = None
    writer = None
    try:
        if assignment_path is not None:
            assignment_path.parent.mkdir(parents=True, exist_ok=True)
            output = assignment_path.open("w", newline="", encoding="utf-8")
            writer = csv.writer(output)
            writer.writerow(["id", "cluster", "mahalanobis_distance"])
        for names, row in iter_feature_rows(path):
            if feature_names is None:
                feature_names = names
            elif names != feature_names:
                raise ValueError("Feature columns changed while reading the CSV.")
            cluster, d2 = assign_one(row, centroids, precision)
            sizes[cluster] += 1
            inertia += d2
            if writer:
                writer.writerow([count, cluster, float(np.sqrt(d2))])
            count += 1
    finally:
        if output:
            output.close()
    return count, feature_names, sizes, float(inertia)


def fit_streaming(path, k, precision, n_init=10, max_iter=300, tol=1e-4,
                  random_state=42, init_sample_size=10000):
    """Run Lloyd iterations with bounded-memory passes over the CSV."""
    sample, feature_names, n_samples = reservoir_sample(
        path, max(init_sample_size, k), random_state
    )
    if not 1 <= k <= n_samples:
        raise ValueError(f"k must be between 1 and number of rows ({n_samples}).")
    rng = np.random.default_rng(random_state)
    best = None
    for run in range(n_init):
        run_rng = np.random.default_rng(int(rng.integers(0, 2**32 - 1)))
        initial = initialize_centroids(sample, k, precision, run_rng)
        centroids = initial.copy()
        converged = False
        for iteration in range(1, max_iter + 1):
            sums = np.zeros_like(centroids)
            counts = np.zeros(k, dtype=np.int64)
            seen = 0
            for names, row in iter_feature_rows(path):
                if names != feature_names:
                    raise ValueError("Feature columns changed while reading the CSV.")
                cluster, _ = assign_one(row, centroids, precision)
                sums[cluster] += row
                counts[cluster] += 1
                seen += 1
            if seen != n_samples:
                raise ValueError("Dataset row count changed during K-means.")
            new_centroids = centroids.copy()
            nonempty = counts > 0
            new_centroids[nonempty] = sums[nonempty] / counts[nonempty, None]
            shifts = [mahalanobis_distance(centroids[j], new_centroids[j], precision)
                      for j in range(k)]
            centroids = new_centroids
            if max(shifts, default=0.0) < tol:
                converged = True
                break
        _, names, sizes, inertia = evaluate_stream(path, centroids, precision, k)
        result = {
            "initial_centroids": initial,
            "centroids": centroids,
            "inertia": inertia,
            "iterations": iteration,
            "converged": converged,
            "cluster_sizes": sizes,
            "n_samples": n_samples,
            "feature_names": feature_names,
        }
        print(f"Run {run + 1}/{n_init}: inertia={inertia:.6f}, "
              f"iterations={iteration}, converged={converged}")
        if best is None or inertia < best["inertia"]:
            best = result
    return best


def assign_clusters(X, centroids, precision):
    """Assign rows to their nearest centroid by squared Mahalanobis distance.

    This helper is intentionally batch-compatible: the Hadoop Mapper passes
    one observation at a time, while small diagnostic callers may pass a
    larger array.
    """
    X = np.asarray(X, dtype=np.float64)
    centroids = np.asarray(centroids, dtype=np.float64)
    precision = np.asarray(precision, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.ndim != 2 or centroids.ndim != 2:
        raise ValueError("X and centroids must be two-dimensional arrays.")
    if X.shape[1] != centroids.shape[1]:
        raise ValueError("Feature count differs between observations and centroids.")
    if precision.shape != (X.shape[1], X.shape[1]):
        raise ValueError("Precision matrix has an incompatible shape.")
    diff = X[:, None, :] - centroids[None, :, :]
    distances = np.einsum("nkd,de,nke->nk", diff, precision, diff)
    if np.any(distances < -1e-9):
        raise ValueError("Negative squared Mahalanobis distance.")
    distances = np.maximum(distances, 0.0)
    labels = np.argmin(distances, axis=1)
    min_distances = distances[np.arange(len(X)), labels]
    return labels, min_distances


def save_mr_state(path, centroids, precision, feature_names, iteration=0):
    """Persist the compact state required by the next MapReduce iteration."""
    state = {
        "iteration": iteration,
        "metric": "mahalanobis",
        "k": len(centroids),
        "feature_names": list(feature_names),
        "centroids": np.asarray(centroids, dtype=np.float64).tolist(),
        "precision": np.asarray(precision, dtype=np.float64).tolist(),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(state, file, indent=4)


def load_mr_state(path):
    """Load and validate centroids and metric state for Mapper/driver."""
    with Path(path).open("r", encoding="utf-8") as file:
        state = json.load(file)
    if state.get("metric") != "mahalanobis":
        raise ValueError("Unsupported or missing distance metric in state file.")
    centroids = np.asarray(state["centroids"], dtype=np.float64)
    precision = np.asarray(state["precision"], dtype=np.float64)
    feature_names = list(state["feature_names"])
    if centroids.ndim != 2 or centroids.shape[0] < 1:
        raise ValueError("State contains invalid centroids.")
    n_features = len(feature_names)
    if centroids.shape[1] != n_features:
        raise ValueError("Centroid dimensions do not match feature names.")
    if precision.shape != (n_features, n_features):
        raise ValueError("Precision matrix dimensions do not match features.")
    if not np.all(np.isfinite(centroids)) or not np.all(np.isfinite(precision)):
        raise ValueError("State contains non-finite values.")
    np.linalg.cholesky(precision)
    return centroids, precision, feature_names


def main():
    parser = argparse.ArgumentParser(description="Out-of-core local K-means with Mahalanobis distance")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-sample-size", type=int, default=10000,
                        help="Maximum reservoir sample size used only for K-means++ initialization")
    args = parser.parse_args()
    state_dir = get_state_dir(args.k)
    initial_state_path = state_dir / "iteration_0000.json"
    if args.k < 1 or args.n_init < 1 or args.max_iter < 1 or args.tol <= 0:
        parser.error("k, n-init and max-iter must be positive; tol must be positive")
    if args.init_sample_size < args.k:
        parser.error("--init-sample-size must be at least k")

    n_samples, feature_names = count_features(DATA_PATH)
    precision, metric_features = load_precision_matrix()
    if feature_names != metric_features:
        raise ValueError("Feature order in data and Mahalanobis metric differs.")
    if len(feature_names) < 3:
        raise ValueError("At least three features are required.")
    if args.k > n_samples:
        parser.error(f"--k cannot exceed the number of samples ({n_samples})")

    output_dir = get_output_dir(args.k)

    print("=== OUT-OF-CORE LOCAL K-MEANS ===")
    print(f"Dataset: {DATASET}; objects: {n_samples}; features: {len(feature_names)}")
    result = fit_streaming(DATA_PATH, args.k, precision, args.n_init,
                           args.max_iter, args.tol, args.seed, args.init_sample_size)
    output_dir.mkdir(parents=True, exist_ok=True)
    assignments_path = output_dir / "clusters_local.csv"
    evaluated_n, names, sizes, inertia = evaluate_stream(
        DATA_PATH, result["centroids"], precision, args.k, assignments_path
    )
    if evaluated_n != n_samples or names != feature_names:
        raise ValueError("Input data changed during final assignment pass.")
    centers_data = {
        "metric": "mahalanobis", "k": args.k, "feature_names": feature_names,
        "initial_centroids": result["initial_centroids"].tolist(),
        "centroids": result["centroids"].tolist(),
        "iterations": result["iterations"], "converged": result["converged"],
        "inertia": inertia, "n_samples": n_samples,
        "initialization": "K-means++ on a bounded uniform reservoir sample",
    }
    with (output_dir / "centroids_local.json").open("w", encoding="utf-8") as file:
        json.dump(centers_data, file, indent=4)
    save_mr_state(initial_state_path, result["initial_centroids"], precision, feature_names)
    print(f"Converged: {result['converged']}; iterations: {result['iterations']}; inertia: {inertia:.6f}")
    print("Cluster sizes:")
    for cluster_id, size in enumerate(sizes):
        print(f"  Cluster {cluster_id}: {size}")
    print(f"Assignments saved to: {assignments_path}")
    print(f"MapReduce state saved to: {initial_state_path}")


if __name__ == "__main__":
    main()

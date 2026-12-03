import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import adjusted_rand_score, silhouette_score
from distance import (
    load_features,
    mahalanobis_distance
)
from dataset_config import get_dataset_name, get_dataset_paths

ROOT = Path(__file__).resolve().parents[1]
DATASET = get_dataset_name()
PATHS = get_dataset_paths(DATASET)
DATA_PATH = PATHS["features"]
LABELS_PATH = PATHS["labels"]
METRIC_PATH = PATHS["metric"]
OUTPUT_DIR = ROOT / "output" / DATASET
STATE_DIR = ROOT / "state" / DATASET
INITIAL_STATE_PATH = STATE_DIR / "iteration_0000.json"


def load_precision_matrix():
    """Loads the inverse regularized covariance matrix."""
    with np.load(METRIC_PATH) as metric:
        precision = np.asarray(metric["precision"], dtype=np.float64)
        feature_names = metric["feature_names"].tolist()
    np.linalg.cholesky(precision)
    return precision, feature_names

def initialize_centroids(X, k, precision, rng):
    """
    K-means initialization using squared Mahalanobis distance.
    """
    n_samples = len(X)
    selected = []
    first_idx = rng.integers(n_samples)
    selected.append(first_idx)
    centroids = [X[first_idx].copy()]
    for i in range(1, k):
        distances = np.full(n_samples, np.inf)
        for centroid in centroids:
            diff = X - centroid
            squared_distances = np.einsum("nd,de,ne->n", diff, precision, diff)
            squared_distances = np.maximum(squared_distances, 0.0)
            distances = np.minimum(distances, squared_distances)
        distances[selected] = 0.0
        total = distances.sum()
        if total <= 0:
            candidates = np.setdiff1d(np.arange(n_samples), selected)
            next_idx = rng.choice(candidates)
        else:
            probabilities = distances / total
            next_idx = rng.choice(n_samples, p=probabilities)
        selected.append(next_idx)
        centroids.append(X[next_idx].copy())
    return np.asarray(centroids)

def assign_clusters(X, centroids, precision):
    """Assigns samples to the nearest centroid using Mahalanobis distance."""
    X = np.asarray(X, dtype=np.float64)
    centroids = np.asarray(centroids, dtype=np.float64)
    diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    distances = np.einsum("nkd,de,nke->nk", diff, precision, diff)
    if np.any(distances < -1e-9):
        raise ValueError("Negative squared Mahalanobis distance")
    distances = np.maximum(distances, 0.0)

    labels = np.argmin(distances, axis=1)
    min_distances = distances[np.arange(len(X)), labels]

    return labels, min_distances

def update_centroids(X, labels, centroids, k):
    """Recalculates centroids using arithmetic means."""
    new_centroids = centroids.copy()
    for cluster_id in range(k):
        cluster_points = X[labels == cluster_id]
        if len(cluster_points) > 0:
            new_centroids[cluster_id] = cluster_points.mean(axis=0)
    return new_centroids

def fit_single_kmeans(X, k, precision, max_iter, tol, rng):
    """
    Runs one K-means initialization.
    """
    initial_centroids = initialize_centroids(X, k, precision, rng)
    centroids = initial_centroids.copy()
    converged = False
    for iteration in range(1, max_iter + 1):
        labels, _ = assign_clusters(X, centroids, precision)
        new_centroids = update_centroids(X, labels, centroids, k)
        shifts = [mahalanobis_distance(centroids[j], new_centroids[j], precision)
                  for j in range(k)]
        max_shift = max(shifts)
        centroids = new_centroids
        if max_shift < tol:
            converged = True
            break
    labels, distances = assign_clusters(X, centroids, precision)
    inertia = float(distances.sum())
    return {
        "initial_centroids": initial_centroids,
        "centroids": centroids,
        "labels": labels,
        "inertia": inertia,
        "iterations": iteration,
        "converged": converged
    }

def fit_kmeans(X, k, precision, n_init=10, max_iter=300, tol=1e-4, random_state=42):
    """
    Performs multiple K-means runs and selects
    the result with the lowest objective function.
    """
    rng = np.random.default_rng(random_state)
    best_result = None
    for run in range(n_init):
        run_seed = int(rng.integers(0, 2**32 - 1))
        run_rng = np.random.default_rng(run_seed)
        result = fit_single_kmeans(X, k, precision, max_iter, tol, run_rng)
        
        print(
            f"Run {run + 1}/{n_init}: "
            f"inertia={result['inertia']:.6f}, "
            f"iterations={result['iterations']}, "
            f"converged={result['converged']}"
        )

        if best_result is None or result["inertia"] < best_result["inertia"]:
            best_result = result
    return best_result

def load_ground_truth():
    """
    Loads true labels exclusively for evaluation.
    They are not used during clustering.
    """
    labels = []
    with LABELS_PATH.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            labels.append(int(row["target"]))
    return np.asarray(labels)

def save_results(X, feature_names, result, precision):
    """
    Saves cluster assignments and cluster centers.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels = result["labels"]
    centroids = result["centroids"]
    _, squared_distances = assign_clusters(X, centroids, precision)
    distances = np.sqrt(np.maximum(squared_distances, 0.0))

    assignments_path = OUTPUT_DIR / "clusters_local.csv"
    with assignments_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "cluster", "mahalanobis_distance"])
        for idx, cluster_id in enumerate(labels):
            writer.writerow([
                idx,
                int(cluster_id),
                float(distances[idx])
            ])

    centers_path = OUTPUT_DIR / "centroids_local.json"
    centers_data = {
        "metric": "mahalanobis",
        "k": len(centroids),
        "feature_names": feature_names,
        "initial_centroids": result["initial_centroids"].tolist(),
        "centroids": centroids.tolist(),
        "iterations": result["iterations"],
        "converged": result["converged"],
        "inertia": result["inertia"]
    }
    with centers_path.open("w", encoding="utf-8") as file:
        json.dump(centers_data, file,  indent=4)

    print(f"\nAssignments saved to: {assignments_path}")
    print(f"Centroids saved to: {centers_path}")

def save_mr_state(path, centroids, precision, feature_names, iteration=0):
    """Saves the state required for a MapReduce iteration."""
    centroids = np.asarray(centroids, dtype=np.float64)
    precision = np.asarray(precision, dtype=np.float64)
    state = {
        "iteration": iteration,
        "metric": "mahalanobis",
        "k": len(centroids),
        "feature_names": feature_names,
        "centroids": centroids.tolist(),
        "precision": precision.tolist()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(state, file, indent=4)

def load_mr_state(path):
    """Loads and validates the state required by the Mapper."""
    with path.open("r", encoding="utf-8") as file:
        state = json.load(file)
    centroids = np.asarray(state["centroids"], dtype=np.float64)
    precision = np.asarray(state["precision"], dtype=np.float64)
    feature_names = state["feature_names"]
    np.linalg.cholesky(precision)
    return centroids, precision, feature_names

def main():
    parser = argparse.ArgumentParser(
        description="Local K-means with Mahalanobis distance"
    )
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be at least 2")
    if args.n_init < 1:
        parser.error("--n-init must be at least 2")
    if args.max_iter < 1:
        parser.error("--max-iter must be at least 2")
    if args.tol <= 0:
        parser.error("--tol must be positive")

    X, feature_names = load_features(DATA_PATH)
    if args.k > len(X):
        parser.error(f"--k cannot exceed the number of samples ({len(X)})")
    precision, metric_features = load_precision_matrix()
    if feature_names != metric_features:
        raise ValueError("Feature order in data and Mahalanobis metric differs.")

    print("=== K-MEANS ===")
    print(f"Dataset: {DATASET}")
    print(f"Number of clusters: {args.k}")
    result = fit_kmeans(
        X,
        args.k,
        precision,
        args.n_init,
        args.max_iter,
        args.tol,
        args.seed
    )
    labels = result["labels"]
    centroids = result["centroids"]
    print("\n=== FINAL RESULTS ===")
    print(f"Converged: {result['converged']}")
    print(f"Iterations: {result['iterations']}")
    print(f"Inertia: {result['inertia']:.6f}")
    print("\nCluster sizes:")
    for cluster_id in range(args.k):
        print(
            f"Cluster {cluster_id}: "
            f"{np.sum(labels == cluster_id)}"
        )
    print("\nCentroids:")

    for cluster_id, centroid in enumerate(centroids):
        print(f"Cluster {cluster_id}: {centroid}")
    true_labels = load_ground_truth()
    ari = adjusted_rand_score(
        true_labels,
        labels
    )
    print("\n=== EVALUATION ===")
    print(f"Adjusted Rand Index: {ari:.6f}")
    n_clusters = len(np.unique(labels))
    if 2 <= n_clusters < len(X):
        silhouette = silhouette_score(
            X,
            labels,
            metric="mahalanobis",
            VI=precision,
        )
        print(f"Silhouette Score: {silhouette:.6f}")
    else:
        print("Silhouette Score: undefined for this clustering result")
    save_results(X, feature_names, result, precision)
    save_mr_state(
        INITIAL_STATE_PATH,
        result["initial_centroids"],
        precision,
        feature_names,
    )

    print(f"MapReduce state saved to: {INITIAL_STATE_PATH}")


if __name__ == "__main__":
    main()
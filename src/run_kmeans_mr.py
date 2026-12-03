import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from kmeans_base import load_mr_state, save_mr_state, assign_clusters
from distance import load_features, mahalanobis_distance
from dataset_config import get_dataset_name, get_dataset_paths


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
DATASET = get_dataset_name()
PATHS = get_dataset_paths(DATASET)
DATA_PATH = PATHS["features"]
STATE_DIR = ROOT / "state" / DATASET
OUTPUT_DIR = ROOT / "output" / DATASET

HDFS_ROOT = os.environ.get(
    "HDFS_ROOT",
    f"/user/{os.environ.get('USER', 'hadoop')}/kmeans/{DATASET}",
)
HDFS_INPUT = f"{HDFS_ROOT}/input/{DATASET}.csv"

MAPPER_PATH = SRC_DIR / "mapper.py"
AGGREGATOR_PATH = SRC_DIR / "reducer.py"
BASE_PATH = SRC_DIR / "kmeans_base.py"
DISTANCE_PATH = SRC_DIR / "distance.py"
DATASET_CONFIG_PATH = SRC_DIR / "dataset_config.py"


def get_streaming_jar():
    """Finds Hadoop Streaming JAR."""
    hadoop_home = Path(os.environ["HADOOP_HOME"])
    jars = list(hadoop_home.glob("share/**/hadoop-streaming-*.jar"))
    if not jars:
        raise FileNotFoundError("Hadoop Streaming JAR not found")
    return jars[0]


def hdfs_exists(path):
    """Checks whether an HDFS path exists."""
    hdfs = shutil.which("hdfs")
    if not hdfs:
        hdfs = str(Path(os.environ["HADOOP_HOME"]) / "bin" / "hdfs")
    result = subprocess.run(
        [hdfs, "dfs", "-test", "-e", path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    return result.returncode == 0


def run_mapreduce(iteration, state_path, output_path, streaming_jar):
    """Runs one Hadoop Streaming iteration."""
    if hdfs_exists(f"{output_path}/_SUCCESS"):
        print(f"Reusing completed iteration {iteration}")
        return
    if hdfs_exists(output_path):
        raise RuntimeError(
            f"Incomplete HDFS output directory: {output_path}. "
            "Inspect or remove it before retrying."
        )
    hadoop = shutil.which("hadoop")
    if not hadoop:
        hadoop = str(Path(os.environ["HADOOP_HOME"]) / "bin" / "hadoop")
    python = sys.executable

    files = [
        MAPPER_PATH,
        AGGREGATOR_PATH,
        BASE_PATH,
        DISTANCE_PATH,
        DATASET_CONFIG_PATH,
        state_path
    ]

    files_argument = ",".join(
        str(path.resolve()) for path in files
    )

    command = [
        hadoop,
        "jar",
        str(streaming_jar),
        "-files",
        files_argument,
        "-D",
        f"mapreduce.job.name=KMeans Iteration {iteration}",
        "-D",
        "mapreduce.job.reduces=1",
        "-cmdenv",
        f"KMEANS_DATASET={DATASET}",
        "-cmdenv",
        "PYTHONPATH=.",
        "-mapper",
        f"{python} mapper.py {state_path.name}",
        "-combiner",
        f"{python} reducer.py",
        "-reducer",
        f"{python} reducer.py",
        "-input",
        HDFS_INPUT,
        "-output",
        output_path
    ]

    print(f"\n=== MAPREDUCE ITERATION {iteration} ===")

    subprocess.run(
        command,
        cwd=ROOT,
        check=True
    )


def read_aggregated_results(output_path, k, n_features):
    """Reads cluster statistics produced by Reducer."""
    hdfs = shutil.which("hdfs")
    if not hdfs:
        hdfs = str(Path(os.environ["HADOOP_HOME"]) / "bin" / "hdfs")
    result = subprocess.run([hdfs, "dfs", "-cat", f"{output_path}/part-00000"],
                            capture_output=True,
                            text=True,
                            check=True
                            )
    clusters = {}
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        key, raw_values = line.split("\t", 1)
        cluster_id = int(key)
        values = [float(value) for value in raw_values.split(",")]
        count = int(values[0])
        sums = np.asarray(values[1:], dtype=np.float64)
        clusters[cluster_id] = {"count": count,
                                "sums": sums}

    return clusters


def calculate_new_centroids(
    old_centroids,
    clusters,
    precision,
    expected_samples,
    tol
):
    """Calculates new centers and checks convergence."""
    new_centroids = old_centroids.copy()
    total_count = sum(cluster["count"] for cluster in clusters.values())
    if total_count != expected_samples:
        raise ValueError(
            f"Expected {expected_samples} objects, got {total_count}"
        )
    for cluster_id in range(len(old_centroids)):
        if cluster_id not in clusters:
            print(f"Warning: cluster {cluster_id} is empty")
            continue
        cluster = clusters[cluster_id]
        new_centroids[cluster_id] = (
            cluster["sums"] / cluster["count"]
        )
    shifts = [
        mahalanobis_distance(
            old_centroids[j],
            new_centroids[j],
            precision
        )
        for j in range(len(old_centroids))
    ]
    max_shift = max(shifts)
    return new_centroids, max_shift, total_count


def main():
    parser = argparse.ArgumentParser(
        description="Distributed K-means using Hadoop MapReduce"
    )
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--tol", type=float, default=1e-4)
    args = parser.parse_args()
    if args.max_iter < 1 or args.tol <= 0:
        raise ValueError("Invalid iteration parameters")

    X, feature_names = load_features(DATA_PATH)
    initial_state = STATE_DIR / "iteration_0000.json"
    if not initial_state.exists():
        raise FileNotFoundError(
            f"Initial state file not found: {initial_state}. "
            "Run the base K-means first to generate it."
        )
    centroids, precision, metric_features = load_mr_state(initial_state)
    if feature_names != metric_features:
        raise ValueError("Feature order mismatch")
    k = len(centroids)
    if not 1 <= k <= len(X):
        raise ValueError(
            f"Invalid number of clusters in initial state: k={k}; "
            f"expected 1 <= k <= {len(X)}."
        )
    n_features = X.shape[1]
    print(f"Dataset: {DATASET}")
    print(f"Number of clusters: {k}")
    streaming_jar = get_streaming_jar()
    converged = False
    max_shift = float("inf")
    completed_iterations = 0
    for iteration in range(1, args.max_iter + 1):
        state_path = STATE_DIR / f"iteration_{iteration - 1:04d}.json"
        next_state_path = STATE_DIR / f"iteration_{iteration:04d}.json"
        output_path = f"{HDFS_ROOT}/iter-{iteration:04d}"
        if not state_path.exists():
            raise FileNotFoundError(state_path)
        run_mapreduce(iteration, state_path, output_path, streaming_jar)

        clusters = read_aggregated_results(output_path, k, n_features)
        new_centroids, max_shift, total_count = calculate_new_centroids(centroids, clusters,
                                                                        precision, len(X), args.tol)
        print(f"\nIteration: {iteration}")
        print(f"Processed objects: {total_count}")
        print(f"Maximum centroid shift: {max_shift:.10f}")

        for cluster_id, cluster in sorted(clusters.items()):
            print(f"Cluster {cluster_id}: {cluster['count']} objects")

        save_mr_state(
            next_state_path,
            new_centroids,
            precision,
            feature_names,
            iteration
        )
        centroids = new_centroids
        completed_iterations = iteration
        if max_shift < args.tol:
            converged = True
            print("\nConvergence reached!")
            break
    if not converged:
        print("\nMaximum number of iterations reached.")
    labels, squared_distances = assign_clusters(X, centroids, precision)
    inertia = float(squared_distances.sum())
    cluster_sizes = np.bincount(labels, minlength=k)

    print("\n=== FINAL RESULTS ===")
    print(f"Converged: {converged}")
    print(f"Iterations: {completed_iterations}")
    print(f"Inertia: {inertia:.6f}")
    print(f"Maximum centroid shift: {max_shift:.10f}")
    for cluster_id, size in enumerate(cluster_sizes):
        print(f"Cluster {cluster_id}: {size}")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    final_result = {
        "metric": "mahalanobis",
        "k": k,
        "feature_names": feature_names,
        "centroids": centroids.tolist(),
        "precision": precision.tolist(),
        "iterations": completed_iterations,
        "converged": converged,
        "inertia": inertia,
        "max_shift": max_shift,
        "cluster_sizes": cluster_sizes.tolist()
    }
    result_path = OUTPUT_DIR / "centroids_hadoop.json"
    with result_path.open("w", encoding="utf-8") as file:
        json.dump(final_result, file, indent=4)

    print(f"\nDataset: {DATASET}")
    print(f"\nFinal results saved to: {result_path}")


if __name__ == "__main__":
    main()
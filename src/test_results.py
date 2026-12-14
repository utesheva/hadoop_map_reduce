#!/usr/bin/env python3
"""Out-of-core validation and bounded-sample visualization for Hadoop K-means."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.metrics import adjusted_rand_score, silhouette_score
from dataset_config import get_dataset_name, get_dataset_paths
from distance import iter_feature_rows, count_features

ROOT = Path(__file__).resolve().parents[1]
DATASET = get_dataset_name()
PATHS = get_dataset_paths(DATASET)
DATA_PATH, LABELS_PATH, METRIC_PATH = PATHS["features"], PATHS["labels"], PATHS["metric"]
PAIRPLOT_FEATURES = {
    "iris": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
    "wine": ["alcohol", "flavanoids", "color_intensity", "proline"],
}


def choose_cluster(row, centroids, precision):
    diff = centroids - row
    d2 = np.einsum("kd,de,ke->k", diff, precision, diff)
    if np.any(d2 < -1e-8):
        raise ValueError("Squared Mahalanobis distance is negative.")
    d2 = np.maximum(d2, 0.0)
    cluster = int(np.argmin(d2))
    return cluster, float(d2[cluster])


def comb2(values):
    values = np.asarray(values, dtype=np.float64)
    return values * (values - 1.0) / 2.0


def ari_from_contingency(table):
    """Exact ARI from a contingency table; no per-row label arrays required."""
    table = np.asarray(table, dtype=np.int64)
    n = int(table.sum())
    if n < 2:
        return 1.0
    sum_cells = float(comb2(table).sum())
    sum_rows = float(comb2(table.sum(axis=1)).sum())
    sum_cols = float(comb2(table.sum(axis=0)).sum())
    total = float(comb2(n))
    expected = sum_rows * sum_cols / total
    maximum = 0.5 * (sum_rows + sum_cols)
    denominator = maximum - expected
    return 1.0 if abs(denominator) < 1e-15 else (sum_cells - expected) / denominator


def read_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_stream(data_path, labels_path, local_path, centroids, precision,
                    k, sample_size, random_state):
    """Stream all rows; maintain exact counts/ARI and a bounded silhouette sample."""
    rng = np.random.default_rng(random_state)
    class_to_index = {}
    contingency_true = np.zeros((k, 0), dtype=np.int64)
    contingency_local = np.zeros((k, k), dtype=np.int64)
    contingency_local_true = np.zeros((k, 0), dtype=np.int64)
    cluster_sizes = np.zeros(k, dtype=np.int64)
    inertia = 0.0
    sample_X, sample_y = [], []
    n = 0

    with labels_path.open("r", newline="", encoding="utf-8") as lf, \
         local_path.open("r", newline="", encoding="utf-8") as af:
        label_reader, assignment_reader = csv.DictReader(lf), csv.DictReader(af)
        if not {"target", "class_name"}.issubset(label_reader.fieldnames or []):
            raise ValueError("Labels CSV must contain target and class_name columns.")
        if not {"id", "cluster"}.issubset(assignment_reader.fieldnames or []):
            raise ValueError("Local assignments CSV must contain id and cluster columns.")
        assignment = next(assignment_reader, None)
        label = next(label_reader, None)
        for names, row in iter_feature_rows(data_path):
            if assignment is None or label is None:
                raise ValueError("Data, labels and local assignments have different row counts.")
            if int(assignment["id"]) != n or int(label["id"]) != n:
                raise ValueError("Input, labels and local assignments must have matching ordered IDs.")
            local_cluster = int(assignment["cluster"])
            if not 0 <= local_cluster < k:
                raise ValueError("Local assignment contains an invalid cluster ID.")
            cluster, d2 = choose_cluster(row, centroids, precision)
            true_class = label["class_name"]
            if true_class not in class_to_index:
                class_to_index[true_class] = len(class_to_index)
                contingency_true = np.pad(contingency_true, ((0, 0), (0, 1)))
                contingency_local_true = np.pad(contingency_local_true, ((0, 0), (0, 1)))
            contingency_true[cluster, class_to_index[true_class]] += 1
            contingency_local[cluster, local_cluster] += 1
            contingency_local_true[local_cluster, class_to_index[true_class]] += 1
            cluster_sizes[cluster] += 1
            inertia += d2
            n += 1

            if len(sample_X) < sample_size:
                sample_X.append(row.copy())
                sample_y.append(cluster)
            else:
                replacement = int(rng.integers(n))
                if replacement < sample_size:
                    sample_X[replacement] = row.copy()
                    sample_y[replacement] = cluster
            assignment = next(assignment_reader, None)
            label = next(label_reader, None)
        if assignment is not None or label is not None:
            raise ValueError("Data, labels and local assignments have different row counts.")

    return {
        "n_samples": n,
        "cluster_sizes": cluster_sizes,
        "inertia": float(inertia),
        "ari_truth": float(ari_from_contingency(contingency_true)),
        "ari_local_mr": float(ari_from_contingency(contingency_local)),
        "ari_local_truth": float(ari_from_contingency(contingency_local_true)),
        "sample_X": np.asarray(sample_X),
        "sample_y": np.asarray(sample_y, dtype=np.int64),
        "class_names": list(class_to_index),
        "contingency": contingency_true,
    }


def make_pairplot(sample_X, feature_names, sample_labels, centroids,
                  cluster_sizes, k, ari_truth, silhouette, inertia, converged):
    global OUTPUT_DIR
    """Plot only a bounded uniform sample, never the full source dataset."""
    selected = PAIRPLOT_FEATURES.get(DATASET, feature_names[:min(4, len(feature_names))])
    selected = [name for name in selected if name in feature_names]
    if len(selected) < 2:
        selected = feature_names[:min(4, len(feature_names))]
    indices = [feature_names.index(name) for name in selected]
    plot_X = sample_X[:, indices]
    plot_centroids = centroids[:, indices]
    m = len(indices)
    cmap = plt.get_cmap("turbo", k)
    colors = [cmap(i) for i in range(k)]
    fig, axes = plt.subplots(m, m, figsize=(2.25*m, 2.15*m), squeeze=False)
    for r in range(m):
        for c in range(m):
            ax = axes[r, c]
            if r == c:
                for cluster in range(k):
                    values = plot_X[sample_labels == cluster, c]
                    if len(values):
                        ax.hist(values, bins=12, alpha=0.42, density=True, color=colors[cluster])
                    ax.axvline(plot_centroids[cluster, c], color=colors[cluster], linestyle="--", linewidth=1.2)
            else:
                for cluster in range(k):
                    mask = sample_labels == cluster
                    ax.scatter(plot_X[mask, c], plot_X[mask, r], s=12, alpha=0.6,
                               color=colors[cluster], edgecolors="none")
                ax.scatter(plot_centroids[:, c], plot_centroids[:, r], marker="X", s=80,
                           c=colors, edgecolors="black", linewidths=0.7)
            if r == m - 1:
                ax.set_xlabel(selected[c].replace("_", " "), fontsize=8)
            else:
                ax.tick_params(labelbottom=False)
            if c == 0:
                ax.set_ylabel(selected[r].replace("_", " "), fontsize=8)
            else:
                ax.tick_params(labelleft=False)
            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.15)
    handles = [Line2D([0], [0], marker="o", linestyle="", color=colors[i],
                      label=f"Cluster {i} (n={int(cluster_sizes[i])})", markersize=6)
               for i in range(k)]
    handles.append(Line2D([0], [0], marker="X", linestyle="", color="black", label="Centroids"))
    fig.suptitle(f"{DATASET.title()}: Hadoop MapReduce K-means clusters", fontsize=14, y=0.99)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955),
               ncol=max(1, len(handles)), fontsize=8, frameon=False)
    fig.text(0.5, 0.035,
             f"ARI vs. true classes: {ari_truth:.3f} | Silhouette sample: {silhouette:.3f} | Inertia: {inertia:.2f} | Converged: {converged}",
             ha="center", fontsize=8)
    fig.text(0.5, 0.012,
             f"Plot uses a uniform sample of {len(sample_X)} rows; clustering uses all {len(feature_names)} features.",
             ha="center", fontsize=8)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.09, top=0.88, wspace=0.08, hspace=0.08)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "pairplot_comparison.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def save_cluster_class_table(path, class_names, contingency):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["cluster", *class_names, "total"])
        for cluster, row in enumerate(contingency):
            writer.writerow([cluster, *row.tolist(), int(row.sum())])


def main():
    global OUTPUT_DIR, LOCAL_ASSIGNMENTS, LOCAL_CENTROIDS, MR_CENTROIDS
    parser = argparse.ArgumentParser(description="Out-of-core validation for Hadoop K-means")
    parser.add_argument("--silhouette-sample-size", type=int, default=2000)
    parser.add_argument("--plot-sample-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    OUTPUT_DIR = ROOT / f"output_{args.k}" / DATASET
    LOCAL_ASSIGNMENTS = OUTPUT_DIR / "clusters_local.csv"
    LOCAL_CENTROIDS = OUTPUT_DIR / "centroids_local.json"
    MR_CENTROIDS = OUTPUT_DIR / "centroids_hadoop.json"

    if args.silhouette_sample_size < 2 or args.plot_sample_size < 2:
        parser.error("Sample sizes must be at least 2")
    required = [DATA_PATH, LABELS_PATH, METRIC_PATH, LOCAL_ASSIGNMENTS, LOCAL_CENTROIDS, MR_CENTROIDS]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n  " + "\n  ".join(missing) + "\nRun the project pipeline first.")

    n_samples, feature_names = count_features(DATA_PATH)
    if len(feature_names) < 3:
        raise ValueError("The dataset must contain at least three numeric features.")
    with np.load(METRIC_PATH) as metric:
        precision = np.asarray(metric["precision"], dtype=np.float64)
        metric_features = metric["feature_names"].tolist()
    if feature_names != metric_features or precision.shape != (len(feature_names), len(feature_names)):
        raise ValueError("Feature order or precision-matrix shape is inconsistent.")
    np.linalg.cholesky(precision)

    mr_result, local_result = read_json(MR_CENTROIDS), read_json(LOCAL_CENTROIDS)
    if mr_result.get("metric") != "mahalanobis" or local_result.get("metric") != "mahalanobis":
        raise ValueError("Both local and Hadoop results must declare Mahalanobis metric.")
    centroids = np.asarray(mr_result["centroids"], dtype=np.float64)
    k = int(mr_result["k"])
    if not 1 <= k <= n_samples or centroids.shape != (k, len(feature_names)):
        raise ValueError("Invalid Hadoop centroid count or shape.")
    if int(local_result.get("k", -1)) != k:
        raise ValueError("Local and Hadoop results use different k values.")
    if not np.all(np.isfinite(centroids)):
        raise ValueError("Hadoop centroids contain non-finite values.")

    result = validate_stream(DATA_PATH, LABELS_PATH, LOCAL_ASSIGNMENTS, centroids,
                             precision, k, max(args.silhouette_sample_size, args.plot_sample_size), args.seed)
    if result["n_samples"] != n_samples:
        raise ValueError("Input row count changed during validation.")
    sx, sy = result["sample_X"], result["sample_y"]
    unique = np.unique(sy)
    silhouette_n = min(len(sx), args.silhouette_sample_size)
    silhouette_X, silhouette_y = sx[:silhouette_n], sy[:silhouette_n]
    if 2 <= len(np.unique(silhouette_y)) < len(silhouette_y):
        silhouette = float(silhouette_score(silhouette_X, silhouette_y, metric="mahalanobis", VI=precision))
    else:
        silhouette = float("nan")

    has_ground_truth = not (result["class_names"] == ["unknown"])
    ari_truth = result["ari_truth"] if has_ground_truth else float("nan")
    ari_local_mr = result["ari_local_mr"]
    ari_local_truth = result["ari_local_truth"] if has_ground_truth else float("nan")
    print("\n========== VALIDATION ==========")
    print(f"Dataset:                        {DATASET}")
    print(f"Number of objects:              {n_samples}")
    print(f"Number of features:             {len(feature_names)}")
    print("Distance metric:                Mahalanobis")
    print(f"Number of clusters (k):         {k}")
    print(f"Hadoop converged:               {mr_result.get('converged')}")
    print(f"Hadoop iterations:              {mr_result.get('iterations')}")
    print(f"Hadoop inertia:                 {result['inertia']:.6f}")
    print(f"Silhouette (uniform sample):    {silhouette:.6f}")
    print(f"ARI: Hadoop vs true classes:    {ari_truth:.6f}")
    print(f"ARI: local vs Hadoop:           {ari_local_mr:.6f}")
    print(f"ARI: local vs true classes:     {ari_local_truth:.6f}")
    print("\nHadoop cluster sizes:")
    for cluster, size in enumerate(result["cluster_sizes"]):
        print(f"  Cluster {cluster}: {size}")

    plot_path = make_pairplot(sx, feature_names, sy, centroids, result["cluster_sizes"],
                              k, ari_truth, silhouette, result["inertia"],
                              mr_result.get("converged", False))
    composition_path = OUTPUT_DIR / "cluster_class_composition.csv"
    save_cluster_class_table(composition_path, result["class_names"], result["contingency"])
    report = {
        "dataset": DATASET, "n_samples": n_samples, "n_features": len(feature_names),
        "feature_names": feature_names, "metric": "mahalanobis", "k": k,
        "converged": bool(mr_result.get("converged", False)),
        "iterations": int(mr_result.get("iterations", 0)), "inertia": result["inertia"],
        "silhouette_mahalanobis_sampled": silhouette if np.isfinite(silhouette) else None,
        "silhouette_sample_size": int(silhouette_n),
        "ari_hadoop_vs_true": ari_truth if np.isfinite(ari_truth) else None,
        "ari_local_vs_hadoop": ari_local_mr,
        "ari_local_vs_true": ari_local_truth if np.isfinite(ari_local_truth) else None,
        "cluster_sizes": result["cluster_sizes"].tolist(),
        "cluster_class_counts": {name: result["contingency"][:, i].tolist()
                                 for i, name in enumerate(result["class_names"])},
        "visualization": {"pairplot_comparison": str(plot_path.relative_to(ROOT)),
                          "cluster_class_table": str(composition_path.relative_to(ROOT))},
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT_DIR / "validation_report.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)
    print("\nVisualizations and diagnostic files:")
    print(f"  Pair plot:           {plot_path}")
    print(f"  Class composition:   {composition_path}")
    print(f"  JSON report:         {report_path}")
    if int(result["cluster_sizes"].sum()) != n_samples:
        raise AssertionError("Some objects were lost during final cluster assignment.")
    if ari_local_mr < 0.999999:
        print("WARNING: Local and Hadoop assignments are not identical up to label permutation.")
    else:
        print("Local and Hadoop assignments match up to cluster-label permutation: PASSED")
    print("Basic validation checks: PASSED")


if __name__ == "__main__":
    main()

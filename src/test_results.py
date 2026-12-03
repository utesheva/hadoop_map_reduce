#!/usr/bin/env python3
"""Validate local/Hadoop K-means outputs and create a pair-plot comparison."""
import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.metrics import adjusted_rand_score, silhouette_score
from dataset_config import get_dataset_name, get_dataset_paths
from distance import load_features

ROOT = Path(__file__).resolve().parents[1]
DATASET = get_dataset_name()
PATHS = get_dataset_paths(DATASET)
DATA_PATH = PATHS["features"]
LABELS_PATH = PATHS["labels"]
METRIC_PATH = PATHS["metric"]
OUTPUT_DIR = ROOT / "output" / DATASET
LOCAL_ASSIGNMENTS = OUTPUT_DIR / "clusters_local.csv"
LOCAL_CENTROIDS = OUTPUT_DIR / "centroids_local.json"
MR_CENTROIDS = OUTPUT_DIR / "centroids_hadoop.json"

PAIRPLOT_FEATURES = {
    "iris": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
    "wine": ["alcohol", "flavanoids", "color_intensity", "proline"],
}


def read_csv_column(path, column, cast=int):
    with path.open("r", newline="", encoding="utf-8") as file:
        return np.asarray([cast(row[column]) for row in csv.DictReader(file)])

def read_local_assignments(path):
    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    ids = np.asarray([int(row["id"]) for row in rows])
    labels = np.asarray([int(row["cluster"]) for row in rows])
    if not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError("Local assignment IDs are missing, duplicated, or unordered.")
    return labels

def squared_mahalanobis_to_centroids(X, centroids, precision):
    diff = X[:, None, :] - centroids[None, :, :]
    distances = np.einsum("nkd,de,nke->nk", diff, precision, diff)
    if np.any(distances < -1e-8):
        raise ValueError("Squared Mahalanobis distances contain negative values.")
    return np.maximum(distances, 0.0)

def feature_display_name(name):
    return name.replace("_", " ").replace("od280 od315", "OD280/OD315")

def make_pairplot(
    X, feature_names, cluster_labels, centroids,
    cluster_sizes, k, ari_truth, silhouette, inertia, converged,
):
    """Draw a pair plot containing Hadoop MapReduce clusters."""
    selected_features = PAIRPLOT_FEATURES[DATASET]
    feature_indices = [feature_names.index(name) for name in selected_features]
    plot_X = X[:, feature_indices]
    plot_centroids = centroids[:, feature_indices]
    n_features = len(selected_features)

    cluster_names = [f"Cluster {i}" for i in range(k)]
    cluster_cmap = plt.get_cmap("turbo", k)
    cluster_colors = [cluster_cmap(i) for i in range(k)]


    fig, axes = plt.subplots(
        n_features,
        n_features,
        figsize=(2.25 * n_features, 2.15 * n_features),
        squeeze=False,
    )
    bins = 12

    for row_idx in range(n_features):
        for col_idx in range(n_features):
            ax = axes[row_idx, col_idx]
            x_values = plot_X[:, col_idx]
            y_values = plot_X[:, row_idx]
            if row_idx == col_idx:
                for cluster_id in range(k):
                    mask = cluster_labels == cluster_id
                    ax.hist(
                        x_values[mask],
                        bins=bins,
                        alpha=0.42,
                        density=True,
                        color=cluster_colors[cluster_id],
                    )
                    ax.axvline(
                        plot_centroids[cluster_id, col_idx],
                        color=cluster_colors[cluster_id],
                        linestyle="--",
                        linewidth=1.3,
                    )
            else:
                for cluster_id in range(k):
                    mask = cluster_labels == cluster_id
                    ax.scatter(
                        x_values[mask],
                        y_values[mask],
                        s=12,
                        alpha=0.65,
                        color=cluster_colors[cluster_id],
                        edgecolors="none",
                    )
                ax.scatter(
                    plot_centroids[:, col_idx],
                    plot_centroids[:, row_idx],
                    marker="X",
                    s=85,
                    c=cluster_colors,
                    edgecolors="black",
                    linewidths=0.7,
                    zorder=5,
                )

            if row_idx == n_features - 1:
                ax.set_xlabel(feature_display_name(selected_features[col_idx]), fontsize=8)
            else:
                ax.tick_params(labelbottom=False)
            if col_idx == 0:
                ax.set_ylabel(feature_display_name(selected_features[row_idx]), fontsize=8)
            else:
                ax.tick_params(labelleft=False)
            ax.tick_params(axis="both", labelsize=6, length=2)
            ax.grid(True, alpha=0.15)

    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="", color=cluster_colors[i],
               label=f"{cluster_names[i]} (n={int(cluster_sizes[i])})", markersize=6)
        for i in range(k)
    ]
    legend_handles.append(
        Line2D([0], [0], marker="X", linestyle="", color="black",
               label="Centroids", markersize=7)
    )

    fig.suptitle(
        f"{DATASET.title()}: Hadoop MapReduce K-means clusters",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=max(1, len(legend_handles)),
        fontsize=8,
        frameon=False,
    )

    metrics_text = (
        f"ARI vs. true classes: {ari_truth:.3f}   |   "
        f"Silhouette (Mahalanobis): {silhouette:.3f}   |   "
        f"Inertia: {inertia:.2f}   |   Converged: {converged}"
    )
    feature_note = (
        f"Displayed features: {', '.join(selected_features)}. "
        f"Clustering uses all {X.shape[1]} features and Mahalanobis distance."
    )
    fig.text(0.5, 0.035, metrics_text, ha="center", fontsize=9)
    fig.text(0.5, 0.012, feature_note, ha="center", fontsize=8)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.09, top=0.88,
                        wspace=0.08, hspace=0.08)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_path = OUTPUT_DIR / "pairplot_comparison.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return plot_path

def save_cluster_class_table(path, cluster_labels, true_classes, k):
    """Save a cross-tabulation for interpretation; true labels are evaluation-only."""
    class_names = list(dict.fromkeys(true_classes.tolist()))
    counts = {
        cluster_id: {
            class_name: int(np.sum((cluster_labels == cluster_id) & (true_classes == class_name)))
            for class_name in class_names
        }
        for cluster_id in range(k)
    }

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["cluster", *class_names, "total"])
        for cluster_id in range(k):
            row_counts = [counts[cluster_id][class_name] for class_name in class_names]
            writer.writerow([cluster_id, *row_counts, int(sum(row_counts))])
    return class_names, counts

def main():
    required = [
        DATA_PATH, LABELS_PATH, METRIC_PATH,
        LOCAL_ASSIGNMENTS, LOCAL_CENTROIDS, MR_CENTROIDS,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required result/input files:\n  " + "\n  ".join(missing)
            + "\nRun the project pipeline first."
        )

    X, feature_names = load_features(DATA_PATH)
    true_labels = read_csv_column(LABELS_PATH, "target", int)
    true_classes = read_csv_column(LABELS_PATH, "class_name", str)
    local_labels = read_local_assignments(LOCAL_ASSIGNMENTS)
    with np.load(METRIC_PATH) as metric:
        precision = np.asarray(metric["precision"], dtype=np.float64)
        metric_features = metric["feature_names"].tolist()
    if feature_names != metric_features:
        raise ValueError("Feature order in data and Mahalanobis metric differs.")
    if not (len(X) == len(true_labels) == len(true_classes) == len(local_labels)):
        raise ValueError("The number of data rows, labels and assignments differs.")
    if not np.all(np.isfinite(X)):
        raise ValueError("Input features contain NaN or infinite values.")
    if X.shape[1] < 3:
        raise ValueError("The selected dataset must contain at least three features.")
    if precision.shape != (X.shape[1], X.shape[1]):
        raise ValueError("Mahalanobis precision matrix has an unexpected shape.")
    np.linalg.cholesky(precision)

    with MR_CENTROIDS.open("r", encoding="utf-8") as file:
        mr_result = json.load(file)
    with LOCAL_CENTROIDS.open("r", encoding="utf-8") as file:
        local_result = json.load(file)

    if mr_result.get("metric") != "mahalanobis":
        raise ValueError("Hadoop result does not declare the Mahalanobis metric.")
    if local_result.get("metric") != "mahalanobis":
        raise ValueError("Local result does not declare the Mahalanobis metric.")

    centroids = np.asarray(mr_result["centroids"], dtype=np.float64)
    k = int(mr_result["k"])
    if not 1 <= k <= len(X):
        raise ValueError(
            f"Invalid number of clusters in Hadoop result: k={k}; "
            f"expected 1 <= k <= {len(X)}."
        )
    if centroids.shape != (k, X.shape[1]):
        raise ValueError(f"Unexpected Hadoop centroid shape: {centroids.shape}")
    if int(local_result.get("k", -1)) != k:
        raise ValueError("Local and Hadoop results use different values of k.")
    if not np.all(np.isfinite(centroids)):
        raise ValueError("Hadoop centroids contain NaN or infinite values.")
    if np.any(local_labels < 0) or np.any(local_labels >= k):
        raise ValueError("Local assignments contain an invalid cluster identifier.")

    distances = squared_mahalanobis_to_centroids(X, centroids, precision)
    cluster_labels = distances.argmin(axis=1)
    inertia = float(distances[np.arange(len(X)), cluster_labels].sum())
    cluster_sizes = np.bincount(cluster_labels, minlength=k)

    n_non_empty_clusters = len(np.unique(cluster_labels))
    if not 2 <= n_non_empty_clusters < len(X):
        silhouette = float("nan")
        print(
            "WARNING: silhouette is undefined unless the result contains "
            "between 2 and n_samples - 1 non-empty clusters."
        )
    else:
        silhouette = float(
            silhouette_score(X, cluster_labels, metric="mahalanobis", VI=precision)
        )

    ari_truth = float(adjusted_rand_score(true_labels, cluster_labels))
    ari_local_mr = float(adjusted_rand_score(local_labels, cluster_labels))
    ari_local_truth = float(adjusted_rand_score(true_labels, local_labels))

    print("\n========== VALIDATION ==========")
    print(f"Dataset:                        {DATASET}")
    print(f"Number of objects:              {len(X)}")
    print(f"Number of features:             {X.shape[1]}")
    print("Distance metric:                Mahalanobis")
    print(f"Number of clusters (k):         {k}")
    print(f"Hadoop converged:               {mr_result.get('converged')}")
    print(f"Hadoop iterations:              {mr_result.get('iterations')}")
    print(f"Hadoop inertia:                 {inertia:.6f}")
    print(f"Silhouette (Mahalanobis):       {silhouette:.6f}")
    print(f"ARI: Hadoop vs true classes:    {ari_truth:.6f}")
    print(f"ARI: local vs Hadoop:           {ari_local_mr:.6f}")
    print(f"ARI: local vs true classes:     {ari_local_truth:.6f}")
    print("\nHadoop cluster sizes:")
    for cluster_id, size in enumerate(cluster_sizes):
        print(f"  Cluster {cluster_id}: {size}")

    pairplot_path = make_pairplot(
        X, feature_names, cluster_labels, centroids,
        cluster_sizes, k, ari_truth, silhouette, inertia,
        mr_result.get("converged", False),
    )

    composition_path = OUTPUT_DIR / "cluster_class_composition.csv"
    class_names, composition = save_cluster_class_table(
        composition_path, cluster_labels, true_classes, k
    )

    report = {
        "dataset": DATASET,
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "feature_names": feature_names,
        "metric": "mahalanobis",
        "k": k,
        "converged": bool(mr_result.get("converged", False)),
        "iterations": int(mr_result.get("iterations", 0)),
        "inertia": inertia,
        "silhouette_mahalanobis": (
            silhouette if np.isfinite(silhouette) else None
        ),
        "ari_hadoop_vs_true": ari_truth,
        "ari_local_vs_hadoop": ari_local_mr,
        "ari_local_vs_true": ari_local_truth,
        "cluster_sizes": cluster_sizes.tolist(),
        "cluster_class_counts": composition,
        "visualization": {
            "pairplot_comparison": str(pairplot_path.relative_to(ROOT)),
            "cluster_class_table": str(composition_path.relative_to(ROOT)),
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT_DIR / "validation_report.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\nVisualizations and diagnostic files:")
    print(f"  Pair plot:           {pairplot_path}")
    print(f"  Class composition:   {composition_path}")
    print(f"  JSON report:         {report_path}")

    if int(cluster_sizes.sum()) != len(X):
        raise AssertionError("Some objects were lost during final cluster assignment.")
    if ari_local_mr < 0.999999:
        print("WARNING: Local and Hadoop cluster assignments are not identical up to label permutation.")
    else:
        print("Local and Hadoop assignments match up to cluster-label permutation: PASSED")
    print("Basic validation checks: PASSED")


if __name__ == "__main__":
    main()

# Mahalanobis K-means with Hadoop MapReduce

A Python implementation of K-means using the **Mahalanobis distance**, with the iterative assignment and aggregation stages executed through **Hadoop Streaming / MapReduce**.

The project supports one selected dataset per run:
- **Iris** — 150 observations and 4 numerical features.
- **Wine** — 178 observations and 13 numerical features.

The clustering algorithm always uses every numerical feature in the selected dataset. Pair plots are visual summaries only and do not determine the clustering result.

## Contents

```text
.
├── data/                       # Generated feature, label and metric files
├── output_<K>/
│   ├── iris/                   # Iris run results
│   └── wine/                   # Wine run results
├── state_K/<dataset>/          # Local state isolated by cluster count K and dataset
├── src/
│   ├── dataset_config.py        # Dataset selection and paths
│   ├── load_data.py             # Iris/Wine CSV generation
│   ├── distance.py              # Mahalanobis metric calculation
│   ├── kmeans_base.py           # Local K-means initialization/baseline
│   ├── mapper.py                # Hadoop Streaming Mapper
│   ├── reducer.py               # Hadoop Streaming Combiner and Reducer
│   ├── run_kmeans_mr.py         # Iterative Hadoop MapReduce driver
│   └── test_results.py          # Validation, report and pair plot
├── run_all.sh                  # End-to-end runner
├── README.md
└── REPORT.md
```

## Requirements

- Python 3
- NumPy
- scikit-learn
- Matplotlib
- A working Hadoop installation with HDFS, YARN/MapReduce and the Hadoop Streaming JAR

Install the Python dependencies in the environment used to run the project:

```bash
python -m pip install numpy scikit-learn matplotlib
```

Before running the pipeline, make sure Hadoop is configured and its command-line tools are available.
`HADOOP_HOME` must point to the Hadoop installation. The Streaming JAR is searched for under `$HADOOP_HOME/share/`.

## Run the project

Run **one experiment at a time**. The runner accepts a dataset and the desired number of clusters `k`:

```bash
# Defaults: Iris and k=3
./run_all.sh

# Iris with the default number of clusters
./run_all.sh iris

# Wine with the default number of clusters
./run_all.sh wine

# Wine with five clusters
./run_all.sh wine 5

# Iris with two clusters
./run_all.sh iris 2
```

The supported form is `./run_all.sh [iris|wine] [k]`. The dataset defaults to `iris`, and `k` defaults to `3`. The value of `k` must be a positive integer no greater than the number of observations in the selected dataset. The same value is passed to the local K-means initialization; the MapReduce driver then reads `k` from the saved initial centroids, so the two stages cannot silently use different cluster counts.

Each run overwrites the result files in `output_<K>/<dataset>/` and reuses the dataset-specific HDFS directory. Run experiments sequentially if you want to compare several values of `k`; copy or rename the output directory between runs if you need to preserve every result.

The runner performs the following stages:

1. Checks the required Python packages and Hadoop commands.
2. Generates the feature and label CSV files for the selected dataset.
3. Calculates and saves the regularized Mahalanobis metric.
4. Removes stale local iteration states for the new run.
5. Runs local K-means with the requested `k` and saves the initial centroids for Hadoop.
6. Uploads the selected feature CSV to HDFS.
7. Removes old Hadoop iteration output directories for the selected dataset.
8. Runs iterative Hadoop Streaming jobs until convergence or the iteration limit.
9. Validates the Hadoop result, saves a cluster/class composition table and JSON report, and creates a pair plot.

The script selects the dataset through `KMEANS_DATASET`. It uses separate HDFS roots for Iris and Wine, for example:

```text
/user/<user>/kmeans/iris
/user/<user>/kmeans/wine
```

Local result files are also kept separately:

```text
output_<K>/iris/
output_<K>/wine/
```

State files are stored in `state_K/<dataset>/`, where `K` is the requested number of clusters (for example, `state_3/iris/`). This prevents runs with different cluster counts or datasets from overwriting one another. The selected state directory is reset at the beginning of each run.

You can override the default HDFS root by setting `HDFS_ROOT` before starting the script. The runner appends the selected dataset name to that root.

## Method

### Mahalanobis distance

For observations \(x\) and \(y\), the project uses

\[
 d_M(x,y)=\sqrt{(x-y)^T\,\Sigma_{reg}^{-1}\,(x-y)},
\]

where \(\Sigma_{reg}\) is the regularized covariance matrix of the selected dataset. The regularization used in the code is

\[
\Sigma_{reg}=\Sigma+10^{-6}\frac{\operatorname{tr}(\Sigma)}{d}I,
\]

with \(d\) denoting the number of features. The inverse regularized covariance matrix is saved and reused by the local and Hadoop stages.

### Local initialization

The local implementation uses a K-means++-style initialization based on squared Mahalanobis distances. It performs 10 initializations and retains the result with the smallest inertia. The selected initial centroids and metric are saved to `state_K/<dataset>/iteration_0000.json` for the Hadoop run.

### Hadoop MapReduce iteration

Each Hadoop iteration follows the same K-means update cycle:

1. **Mapper:** assigns each observation to its closest current centroid using Mahalanobis distance and emits the cluster identifier, a count of one, and the feature vector.
2. **Combiner:** locally aggregates counts and feature-wise sums for each cluster.
3. **Reducer:** aggregates the partial counts and sums by cluster.
4. **Driver:** calculates each new centroid as the feature-wise sum divided by the cluster count, then calculates the maximum Mahalanobis shift of the centroids.

The driver stops when the maximum centroid shift is below the tolerance (default `1e-4`) or when the maximum number of Hadoop iterations is reached (default `100`).

### Evaluation and visualization

The original class labels are **not used to fit clusters**. They are used after clustering to calculate the Adjusted Rand Index (ARI) and to produce the cluster/class composition table.

The pair plot contains only the **Hadoop MapReduce clusters**. Diagonal panels show feature distributions; off-diagonal panels show pairwise feature scatter plots. Centroids are marked with `X` symbols. The plotted feature subset is:

- Iris: `sepal_length`, `sepal_width`, `petal_length`, `petal_width` (all 4 features).
- Wine: `alcohol`, `flavanoids`, `color_intensity`, `proline` (4 of 13 features).

Even for Wine, clustering and all distance calculations use all 13 features.

## Output files

For the selected dataset, `output_<K>/<dataset>/` contains:

| File | Description |
|---|---|
| `clusters_local.csv` | Local baseline assignments |
| `centroids_local.json` | Local baseline centroids and run information |
| `centroids_hadoop.json` | Final Hadoop centroids and validation fields |
| `pairplot_comparison.png` | Pair plot of Hadoop MapReduce clusters only |
| `cluster_class_composition.csv` | Cross-tabulation of cluster IDs and original class labels |
| `validation_report.json` | Machine-readable validation report |

The report also records the sample and feature counts, selected `k`, convergence status, iteration count, inertia, a Mahalanobis silhouette estimate on a bounded uniform sample, ARI values and cluster sizes. The validation and plotting code derives the number of clusters from the saved Hadoop centroids; it does not assume that `k` is three.

## Choosing the number of clusters

`k` is the number of groups to find, not the number of input features. Every centroid still has one coordinate per input feature (4 for Iris and 13 for Wine), regardless of the selected `k`.

The pipeline accepts different values of `k`, but it does not automatically choose the best one. To compare candidate values, run separate experiments, for example:

```bash
./run_all.sh wine 2
./run_all.sh wine 3
./run_all.sh wine 4
./run_all.sh wine 5
```

Compare the results using more than one criterion. Inertia normally decreases as `k` increases, so its absolute value alone is not enough to select `k`; look for an elbow in the inertia curve and consider the silhouette score as well. ARI can be reported when reference labels are available, but those labels remain evaluation-only and must not be used by K-means to form clusters. Silhouette is undefined if fewer than two clusters are non-empty or every observation forms its own cluster; in that case the JSON report stores `null` for this metric.


## Reproducibility note

Cluster identifiers (`0`, ..., `k-1`) are arbitrary labels. Their numeric order does not imply a semantic ranking, and cluster IDs can be permuted without changing the partition. For comparing local and Hadoop results, ARI is used because it is invariant to cluster-label permutations.


## Memory behavior and scalability notes

The Mahalanobis covariance matrix is calculated in one pass over the CSV using
Welford's online algorithm. Its working memory is proportional to the square
of the number of features, not to the number of observations.

The Hadoop Streaming Mapper reads input records from standard input one at a
time. The Reducer keeps only aggregate counts and feature sums for the current
cluster. The Hadoop driver also counts input rows and calculates final cluster
sizes and inertia in a streaming pass; it does not materialize the complete
feature matrix for these operations.

The local baseline in `kmeans_base.py` now uses a bounded uniform reservoir
sample only for K-means++ initialization. Each Lloyd iteration then makes a
streaming pass over the complete CSV to update centroids; final assignments,
cluster sizes and inertia are also written/calculated in a streaming pass.
The initialization sample size is configurable with `--init-sample-size`
(default: 10,000).

`test_results.py` now validates every input row in a streaming pass. It
calculates exact ARI values from compact contingency tables, without keeping
per-row labels in memory. The silhouette score and pair plot use a bounded
uniform sample (defaults: 2,000 and 5,000 rows respectively), because exact
silhouette calculation is quadratic in the number of observations and plotting
every point is not useful for very large inputs. Sample sizes can be changed
with `--silhouette-sample-size` and `--plot-sample-size`.

`load_data.py` writes the built-in Iris/Wine datasets row by row. These two
bundled scikit-learn examples are fixed, very small datasets; their source
arrays are not the path used for arbitrary-size inputs. An external CSV can be
imported with `--input-csv path.csv`; it is read and rewritten one row at a time,
without materializing the source file. Numeric columns are treated as features,
and an optional `--target-column name` is copied to the separate labels file
for evaluation only. The `--repeat N` option is intended solely for
stress-testing the streaming pipeline: it duplicates existing rows and does
not create new independent observations.
To run the complete pipeline on an external CSV, set `KMEANS_INPUT_CSV` (and,
optionally, `KMEANS_TARGET_COLUMN`) when calling `run_all.sh`. For example:

```bash
KMEANS_INPUT_CSV=/path/to/data.csv KMEANS_TARGET_COLUMN=diagnosis ./run_all.sh iris 3
```

The `iris` argument in this example selects the project's output_<K>/HDFS namespace;
it does not mean that the external CSV is replaced with the built-in Iris data.

The main data-processing stages are therefore bounded-memory with respect to
the number of rows. Memory still depends on the number of features (the
covariance/precision matrices require O(d^2)), the configured initialization
and evaluation samples, and the number of clusters. This is scalable for large
`n` at moderate `d`; it is not a claim of constant memory for arbitrarily high
dimensionality or arbitrarily large configured samples.

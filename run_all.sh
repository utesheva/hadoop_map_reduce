#!/usr/bin/env bash
# Run one dataset through the Mahalanobis K-means + Hadoop MapReduce pipeline.
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$ROOT_DIR/src"
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
    echo "Usage: ./run_all.sh [iris|wine] [k]" >&2
    echo "Optional external input: KMEANS_INPUT_CSV=/path/data.csv KMEANS_TARGET_COLUMN=target" >&2
    echo "Defaults: dataset=iris, k=3" >&2
}

if [[ "$#" -gt 2 ]]; then
    usage
    exit 2
fi

DATASET="${1:-iris}"
K="${2:-3}"
case "$DATASET" in
    iris|wine) ;;
    *)
        echo "ERROR: Unsupported dataset '$DATASET'. Choose iris or wine." >&2
        usage
        exit 2
        ;;
esac

if ! [[ "$K" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: k must be a positive integer; got '$K'." >&2
    usage
    exit 2
fi

BASE_HDFS_ROOT="${HDFS_ROOT:-/user/${USER:-hadoop}/kmeans}"
# HDFS input and iteration directories are isolated by dataset.
case "$BASE_HDFS_ROOT" in
    */iris|*/wine) BASE_HDFS_ROOT="${BASE_HDFS_ROOT%/*}" ;;
esac
export HDFS_ROOT="${BASE_HDFS_ROOT%/}/$DATASET"
export KMEANS_DATASET="$DATASET"
export PYTHONPATH="$SRC_DIR:$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

die() { echo "ERROR: $*" >&2; exit 1; }

[[ -f "$SRC_DIR/load_data.py" ]] || die "Expected source directory: $SRC_DIR"
[[ -f "$SRC_DIR/dataset_config.py" ]] || die "Missing src/dataset_config.py"
[[ -f "$SRC_DIR/run_kmeans_mr.py" ]] || die "Missing src/run_kmeans_mr.py"

command -v "$PYTHON_BIN" >/dev/null 2>&1 || die "Python not found: $PYTHON_BIN"
command -v hdfs >/dev/null 2>&1 || die "hdfs command not found; configure Hadoop PATH."
command -v hadoop >/dev/null 2>&1 || die "hadoop command not found; configure Hadoop PATH."
[[ -n "${HADOOP_HOME:-}" ]] || die "HADOOP_HOME is not set."

echo "Project:  $ROOT_DIR"
echo "Dataset:  $DATASET"
echo "Clusters: $K"
echo "HDFS:     $HDFS_ROOT"
echo "Python:   $("$PYTHON_BIN" --version 2>&1)"
echo

echo "=== 1. Check Python dependencies ==="
"$PYTHON_BIN" - <<'PY'
import numpy, sklearn, matplotlib
print("numpy:", numpy.__version__)
print("scikit-learn:", sklearn.__version__)
print("matplotlib:", matplotlib.__version__)
PY

cd "$ROOT_DIR"

echo
echo "=== 2. Generate $DATASET input files ==="
if [[ -n "${KMEANS_INPUT_CSV:-}" ]]; then
    if [[ -n "${KMEANS_TARGET_COLUMN:-}" ]]; then
        "$PYTHON_BIN" "$SRC_DIR/load_data.py" --input-csv "$KMEANS_INPUT_CSV" --target-column "$KMEANS_TARGET_COLUMN"
    else
        "$PYTHON_BIN" "$SRC_DIR/load_data.py" --input-csv "$KMEANS_INPUT_CSV"
    fi
else
    "$PYTHON_BIN" "$SRC_DIR/load_data.py"
fi

echo
echo "=== 3. Calculate the regularized Mahalanobis metric ==="
"$PYTHON_BIN" "$SRC_DIR/distance.py"

echo
STATE_DIR="$ROOT_DIR/state_${K}/$DATASET"
echo "=== 4. Prepare state directory: $STATE_DIR ==="
OUTPUT_DIR="$ROOT_DIR/output_${K}/$DATASET"
mkdir -p "$STATE_DIR" "$OUTPUT_DIR"
rm -f "$OUTPUT_DIR"/*_3d_*.png

echo
echo "=== 5. Run local K-means to initialize centroids and save baseline ==="
"$PYTHON_BIN" "$SRC_DIR/kmeans_base.py" --k "$K"

echo
echo "=== 6. Upload $DATASET input data to HDFS ==="
hdfs dfs -mkdir -p "$HDFS_ROOT/input"
hdfs dfs -put -f "$ROOT_DIR/data/$DATASET.csv" "$HDFS_ROOT/input/$DATASET.csv"

echo
echo "=== 7. Remove previous Hadoop iteration outputs ==="
hdfs dfs -rm -r -f "$HDFS_ROOT"/iter-* >/dev/null 2>&1 || true

echo
echo "=== 8. Run iterative Hadoop MapReduce K-means ==="
"$PYTHON_BIN" "$SRC_DIR/run_kmeans_mr.py" --k "$K"

echo
echo "=== 9. Validate results and build plots ==="
"$PYTHON_BIN" "$SRC_DIR/test_results.py" --k "$K"

"""Prepare numeric feature/label CSV files without expanding datasets in RAM.

By default, export the bundled sklearn Iris or Wine dataset. An external CSV can
also be imported with --input-csv; all numeric columns except the ID and target
column are treated as features. --repeat is intended only for scalability tests:
it repeats source rows and does not create new independent observations.
"""
import argparse
import csv
import math
import re
from collections import Counter
from pathlib import Path

from sklearn.datasets import load_iris, load_wine
from dataset_config import get_dataset_name, get_dataset_paths


def normalize_feature_name(name: str) -> str:
    name = name.lower().replace(" (cm)", "").replace(" (g)", "")
    name = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
    return name or "feature"


def write_rows(rows, feature_names, target_info, paths, repeat=1):
    """Write features and labels in a streaming fashion."""
    paths["features"].parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    class_to_id = {}
    n_features = len(feature_names)
    with paths["features"].open("w", newline="", encoding="utf-8") as xf, \
         paths["labels"].open("w", newline="", encoding="utf-8") as yf:
        xw, yw = csv.writer(xf), csv.writer(yf)
        xw.writerow(["id", *feature_names])
        yw.writerow(["id", "target", "class_name"])
        idx = 0
        for _ in range(repeat):
            for values, target, class_name in rows():
                if len(values) != n_features:
                    raise ValueError("A row has a different number of features.")
                numeric = [float(value) for value in values]
                if not all(math.isfinite(value) for value in numeric):
                    raise ValueError(f"Non-finite feature value at generated row {idx}.")
                label_name = str(class_name)
                if int(target) == -1:
                    label_id = -1
                else:
                    if label_name not in class_to_id:
                        class_to_id[label_name] = len(class_to_id)
                    label_id = class_to_id[label_name]
                xw.writerow([idx, *numeric])
                yw.writerow([idx, label_id, label_name])
                counts[label_name] += 1
                idx += 1
    print(f"Objects: {idx}")
    print(f"Features: {n_features}")
    print("Class distribution:")
    for name, count in sorted(counts.items()):
        print(f"  {name}: {count}")
    print(f"Features saved to: {paths['features']}")
    print(f"Labels saved to: {paths['labels']}")
    if repeat > 1:
        print("WARNING: --repeat duplicates observations; use it only to test streaming/scalability, not to claim a larger independent dataset.")


def load_builtin(dataset_name, paths, repeat):
    dataset = load_iris() if dataset_name == "iris" else load_wine()
    feature_names = [normalize_feature_name(name) for name in dataset.feature_names]
    target_names = dataset.target_names

    def rows():
        for values, target in zip(dataset.data, dataset.target):
            yield values, int(target), target_names[int(target)]

    write_rows(rows, feature_names, target_names, paths, repeat=repeat)
    print(f"Source dataset: sklearn {dataset_name}")


def load_external(input_path, target_column, paths, repeat):
    """Import a user CSV while keeping only one source row in memory at a time."""
    with input_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError("Input CSV must have a header row.")
        fieldnames = list(reader.fieldnames)
    if target_column and target_column not in fieldnames:
        raise ValueError(f"Target column '{target_column}' is not present in the CSV.")
    excluded = {"id"}
    if target_column:
        excluded.add(target_column)
    raw_features = [name for name in fieldnames if name not in excluded]
    feature_names = [normalize_feature_name(name) for name in raw_features]
    if not feature_names:
        raise ValueError("No numeric feature columns found in the input CSV.")
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("Feature names are not unique after normalization.")

    def rows():
        # Reopen the source on every repeat so the generator is restartable.
        with input_path.open("r", newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            for line_number, row in enumerate(reader, start=2):
                try:
                    values = [float(row[name]) for name in raw_features]
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Non-numeric feature at input line {line_number}.") from exc
                label = str(row[target_column]) if target_column else "unknown"
                yield values, (0 if target_column else -1), label

    write_rows(rows, feature_names, None, paths, repeat=repeat)
    print(f"Source CSV: {input_path}")
    if not target_column:
        print("No target column supplied: labels are marked unknown; class-based ARI is not meaningful.")


def main():
    parser = argparse.ArgumentParser(description="Export Iris/Wine or import a numeric CSV")
    parser.add_argument("--input-csv", type=Path, help="Optional external CSV to import")
    parser.add_argument("--target-column", help="Optional categorical/numeric target column in the source CSV")
    parser.add_argument("--repeat", type=int, default=1,
                        help="Repeat source rows for a streaming stress test (not new independent data)")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    paths = get_dataset_paths(get_dataset_name())
    if args.input_csv:
        load_external(args.input_csv, args.target_column, paths, args.repeat)
    else:
        if args.target_column:
            parser.error("--target-column is used only together with --input-csv")
        load_builtin(get_dataset_name(), paths, args.repeat)


if __name__ == "__main__":
    main()

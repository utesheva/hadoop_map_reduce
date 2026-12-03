import argparse
import csv
import re
from collections import Counter

from sklearn.datasets import load_iris, load_wine

from dataset_config import get_dataset_name, get_dataset_paths


def normalize_feature_name(name: str) -> str:
    """Convert a sklearn feature description to a CSV-safe column name."""
    name = name.lower().replace(" (cm)", "").replace(" (g)", "")
    name = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
    return name


def load_data():
    dataset_name = get_dataset_name()
    dataset = load_iris() if dataset_name == "iris" else load_wine()

    X = dataset.data
    y = dataset.target
    feature_names = [normalize_feature_name(name) for name in dataset.feature_names]
    target_names = dataset.target_names
    paths = get_dataset_paths(dataset_name)

    paths["features"].parent.mkdir(parents=True, exist_ok=True)
    with paths["features"].open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id"] + feature_names)
        for idx, row in enumerate(X):
            writer.writerow([idx] + row.tolist())

    with paths["labels"].open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "target", "class_name"])
        for idx, label in enumerate(y):
            writer.writerow([idx, int(label), target_names[label]])

    print(f"Dataset: {dataset_name}")
    print(f"Objects: {X.shape[0]}")
    print(f"Features: {X.shape[1]}")
    print(f"Classes: {len(target_names)}")

    print("\nFeature names:")
    for name in feature_names:
        print(f"  {name}")

    print("\nClass distribution:")
    for label, count in sorted(Counter(y).items()):
        print(f"  {target_names[label]}: {count}")

    print(f"\nFeatures saved to: {paths['features']}")
    print(f"Labels saved to: {paths['labels']}")


if __name__ == "__main__":
    load_data()
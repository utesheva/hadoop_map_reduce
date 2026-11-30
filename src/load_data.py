import csv
from pathlib import Path
from collections import Counter

from sklearn.datasets import load_iris


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

FEATURES_FILE = DATA_DIR / "iris.csv"
LABELS_FILE = DATA_DIR / "iris_labels.csv"


def load_data():
    dataset = load_iris()
    X = dataset.data
    y = dataset.target
    feature_names = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width"
    ]
    target_names = dataset.target_names

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with FEATURES_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id"] + feature_names)
        for idx, row in enumerate(X):
            writer.writerow([idx] + row.tolist())

    with LABELS_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "target", "species"])
        for idx, label in enumerate(y):
            writer.writerow([
                idx,
                int(label),
                target_names[label]
            ])

    print(f"Objects: {X.shape[0]}")
    print(f"Features: {X.shape[1]}")
    print(f"Classes: {len(target_names)}")

    print("\nFeature names:")
    for name in feature_names:
        print(f"  {name}")

    print("\nClass distribution:")
    for label, count in Counter(y).items():
        print(f"  {target_names[label]}: {count}")

    print(f"\nFeatures saved to: {FEATURES_FILE}")
    print(f"Labels saved to: {LABELS_FILE}")


if __name__ == "__main__":
    load_data()
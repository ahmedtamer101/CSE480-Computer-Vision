"""Validate saved GLCM features and run the K-NN validation experiment.

The NumPy standardizer is fitted on TRAIN only.  K-NN predictions and metrics
are calculated on VAL only.  TEST files receive integrity and label-alignment
checks, but TEST is never transformed, predicted, scored, or used for tuning.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from cse480.knn import (
    fit_standardizer,
    nearest_indices,
    predict_1nn,
    predict_knn,
    transform_standardizer,
)


EXPECTED_SHAPES = {
    "train": (2944, 40),
    "val": (736, 40),
    "test": (3669, 40),
}
K_VALUES = (3, 5, 9, 15)
DISTANCES = ("euclidean", "cosine")

PREVIOUS_BEST = (
    {
        "feature_set": "Color",
        "distance": "cosine",
        "K": 3,
        "accuracy": 0.137228,
        "macro_f1": 0.131761,
    },
    {
        "feature_set": "LBP",
        "distance": "euclidean",
        "K": 5,
        "accuracy": 0.135870,
        "macro_f1": 0.129693,
    },
)


def validate_feature_dictionary(path):
    """Verify that the JSON describes 40 distinct ordered GLCM columns."""
    if not path.is_file():
        raise SystemExit(f"Missing GLCM feature dictionary: {path}")

    with path.open("r", encoding="utf-8") as file:
        dictionary = json.load(file)

    entries = dictionary.get("features", [])
    indices = [entry.get("index") for entry in entries]
    names = [entry.get("name") for entry in entries]
    required_fields = (
        "index",
        "name",
        "method",
        "how_computed",
        "preprocessing",
        "resolution",
    )
    valid = (
        dictionary.get("number_of_features") == 40
        and len(entries) == 40
        and indices == list(range(40))
        and len(set(names)) == 40
        and all(
            all(field in entry for field in required_fields)
            for entry in entries
        )
    )
    if not valid:
        raise SystemExit("GLCM dictionary does not describe 40 ordered columns")

    print("Dictionary: 40 ordered feature entries")


def validate_split(features_dir, split_name):
    """Check one saved split without calculating a classification metric."""
    x_path = features_dir / f"X_{split_name}_glcm.npy"
    y_path = features_dir / f"y_{split_name}_glcm.npy"
    color_y_path = features_dir / f"y_{split_name}_color.npy"
    lbp_y_path = features_dir / f"y_{split_name}_lbp.npy"
    required_paths = (x_path, y_path, color_y_path, lbp_y_path)
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing files needed for validation: {', '.join(missing)}")

    X = np.load(x_path, mmap_mode="r")
    y = np.load(y_path, mmap_mode="r")
    color_y = np.load(color_y_path, mmap_mode="r")
    lbp_y = np.load(lbp_y_path, mmap_mode="r")
    expected_x_shape = EXPECTED_SHAPES[split_name]
    expected_y_shape = (expected_x_shape[0],)

    if X.shape != expected_x_shape or y.shape != expected_y_shape:
        raise SystemExit(
            f"Unexpected {split_name.upper()} shapes: X={X.shape}, y={y.shape}"
        )
    if X.dtype != np.float32 or y.dtype != np.int64:
        raise SystemExit(
            f"Unexpected {split_name.upper()} dtypes: X={X.dtype}, y={y.dtype}"
        )
    if not np.isfinite(X).all():
        raise SystemExit(f"Non-finite GLCM value found in {split_name.upper()}")
    if len(X) != len(y):
        raise SystemExit(f"Feature/label row mismatch in {split_name.upper()}")
    if y.min() != 0 or y.max() != 36 or len(np.unique(y)) != 37:
        raise SystemExit(f"Unexpected labels in {split_name.upper()}")
    if not np.array_equal(y, color_y):
        raise SystemExit(f"GLCM and Color labels differ in {split_name.upper()}")
    if not np.array_equal(y, lbp_y):
        raise SystemExit(f"GLCM and LBP labels differ in {split_name.upper()}")

    print(
        f"{split_name.upper():5s}: X={X.shape} {X.dtype}, "
        f"y={y.shape} {y.dtype}, finite, 37 classes, "
        "labels match Color and LBP"
    )


def calculate_metrics(y_true, predicted):
    """Return unrounded accuracy and macro-F1 values."""
    return (
        float(accuracy_score(y_true, predicted)),
        float(f1_score(y_true, predicted, average="macro")),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run the GLCM K-NN grid on the fixed validation split"
    )
    parser.add_argument("--project-dir", type=Path, required=True)
    args = parser.parse_args()

    project = args.project_dir
    features_dir = project / "features"
    results_dir = project / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    validate_feature_dictionary(features_dir / "feature_dictionary_glcm.json")
    for split_name in ("train", "val", "test"):
        validate_split(features_dir, split_name)

    # Only TRAIN and VAL enter the scaling, K-NN, and metric calculations.
    X_train = np.load(features_dir / "X_train_glcm.npy")
    y_train = np.load(features_dir / "y_train_glcm.npy")
    X_val = np.load(features_dir / "X_val_glcm.npy")
    y_val = np.load(features_dir / "y_val_glcm.npy")

    mean, std = fit_standardizer(X_train)
    X_train_scaled = transform_standardizer(X_train, mean, std)
    X_val_scaled = transform_standardizer(X_val, mean, std)
    print("\nStandardizer: fitted on TRAIN; applied to TRAIN and VAL")

    baseline_predictions = predict_1nn(
        X_train_scaled, y_train, X_val_scaled
    )
    baseline_accuracy, baseline_macro_f1 = calculate_metrics(
        y_val, baseline_predictions
    )
    print(
        "1-NN VAL baseline: "
        f"accuracy={baseline_accuracy:.6f} ({baseline_accuracy * 100:.4f}%), "
        f"macro-F1={baseline_macro_f1:.6f}"
    )

    rows = []
    exact_results = []
    for distance in DISTANCES:
        nearest = nearest_indices(
            X_train_scaled,
            X_val_scaled,
            distance=distance,
            max_k=max(K_VALUES),
        )
        for k in K_VALUES:
            predictions = predict_knn(nearest, y_train, k)
            accuracy, macro_f1 = calculate_metrics(y_val, predictions)
            exact_results.append((accuracy, macro_f1, distance, k))

            row = {
                "feature_set": "glcm",
                "distance": distance,
                "K": k,
                "VAL_accuracy": round(accuracy, 6),
                "VAL_macro_F1": round(macro_f1, 6),
            }
            rows.append(row)
            print(row)

    destination = results_dir / "knn_grid_glcm_val.csv"
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    best_accuracy, best_macro_f1, best_distance, best_k = max(
        exact_results,
        key=lambda result: (result[0], result[1]),
    )
    glcm_best = {
        "feature_set": "GLCM",
        "distance": best_distance,
        "K": best_k,
        "accuracy": best_accuracy,
        "macro_f1": best_macro_f1,
    }

    print("\nBest validation results")
    print("Feature | Distance  | K  | Accuracy | Macro-F1")
    print("--------|-----------|----|----------|---------")
    for result in (*PREVIOUS_BEST, glcm_best):
        print(
            f"{result['feature_set']:<7} | {result['distance']:<9} | "
            f"{result['K']:<2} | {result['accuracy'] * 100:>7.4f}% | "
            f"{result['macro_f1']:.6f}"
        )

    print(f"\nSaved VAL grid: {destination}")
    print("TEST received integrity checks only; no TEST metric was calculated.")


if __name__ == "__main__":
    main()

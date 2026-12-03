"""Validate saved LBP features and run the K-NN validation experiment.

The feature scaler is fitted on TRAIN only.  K-NN predictions and metrics are
calculated on VAL only.  TEST files receive integrity checks, but TEST is never
transformed, passed to K-NN, scored, or used to select a configuration.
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
    "train": (2944, 170),
    "val": (736, 170),
    "test": (3669, 170),
}
K_VALUES = (3, 5, 9, 15)
DISTANCES = ("euclidean", "cosine")

COLOR_BEST_ACCURACY = 0.137228
COLOR_BEST_MACRO_F1 = 0.131761


def histograms_are_normalized(matrix, tolerance=1e-5):
    """Check the global and 16 grid histograms for every image."""
    histogram_sums = np.asarray(matrix).reshape(-1, 17, 10).sum(axis=2)
    return np.allclose(histogram_sums, 1.0, atol=tolerance)


def validate_feature_dictionary(path):
    """Verify that the JSON describes 170 distinct LBP columns."""
    if not path.is_file():
        raise SystemExit(f"Missing LBP feature dictionary: {path}")

    with path.open("r", encoding="utf-8") as file:
        dictionary = json.load(file)

    entries = dictionary.get("features", [])
    indices = [entry.get("index") for entry in entries]
    names = [entry.get("name") for entry in entries]
    valid = (
        dictionary.get("number_of_features") == 170
        and len(entries) == 170
        and indices == list(range(170))
        and len(set(names)) == 170
    )
    if not valid:
        raise SystemExit("LBP dictionary does not describe 170 ordered columns")

    print("Dictionary: 170 ordered feature entries")


def validate_split(features_dir, split_name):
    """Check one saved split without calculating any classification metric."""
    x_path = features_dir / f"X_{split_name}_lbp.npy"
    y_path = features_dir / f"y_{split_name}_lbp.npy"
    missing = [str(path) for path in (x_path, y_path) if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing LBP files: {', '.join(missing)}")

    X = np.load(x_path, mmap_mode="r")
    y = np.load(y_path, mmap_mode="r")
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
        raise SystemExit(f"Non-finite LBP value found in {split_name.upper()}")
    if not histograms_are_normalized(X):
        raise SystemExit(f"LBP histograms are not normalized in {split_name.upper()}")
    if len(X) != len(y):
        raise SystemExit(f"Feature/label row mismatch in {split_name.upper()}")

    # The existing Color labels came from the same fixed indices.  When those
    # labels are available, exact equality is a useful extra alignment check.
    color_y_path = features_dir / f"y_{split_name}_color.npy"
    alignment_message = "row counts align"
    if color_y_path.is_file():
        color_y = np.load(color_y_path, mmap_mode="r")
        if not np.array_equal(y, color_y):
            raise SystemExit(
                f"LBP and Color labels differ in {split_name.upper()}"
            )
        alignment_message = "labels exactly match Color split"

    print(
        f"{split_name.upper():5s}: X={X.shape} {X.dtype}, "
        f"y={y.shape} {y.dtype}, finite, normalized, {alignment_message}"
    )


def calculate_metrics(y_true, predicted):
    """Return unrounded accuracy and macro-F1 values."""
    return (
        float(accuracy_score(y_true, predicted)),
        float(f1_score(y_true, predicted, average="macro")),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run the LBP K-NN grid on the fixed validation split"
    )
    parser.add_argument("--project-dir", type=Path, required=True)
    args = parser.parse_args()

    project = args.project_dir
    features_dir = project / "features"
    results_dir = project / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    validate_feature_dictionary(features_dir / "feature_dictionary_lbp.json")
    for split_name in ("train", "val", "test"):
        validate_split(features_dir, split_name)

    # Only TRAIN and VAL are loaded for scaling, prediction, and scoring.
    X_train = np.load(features_dir / "X_train_lbp.npy")
    y_train = np.load(features_dir / "y_train_lbp.npy")
    X_val = np.load(features_dir / "X_val_lbp.npy")
    y_val = np.load(features_dir / "y_val_lbp.npy")

    mean, std = fit_standardizer(X_train)
    X_train_scaled = transform_standardizer(X_train, mean, std)
    X_val_scaled = transform_standardizer(X_val, mean, std)
    print("\nScaler: fitted on TRAIN; applied to TRAIN and VAL")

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
                "feature_set": "lbp",
                "distance": distance,
                "K": k,
                "VAL_accuracy": round(accuracy, 6),
                "VAL_macro_F1": round(macro_f1, 6),
            }
            rows.append(row)
            print(row)

    destination = results_dir / "knn_grid_lbp_val.csv"
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    best_accuracy, best_macro_f1, best_distance, best_k = max(
        exact_results,
        key=lambda result: (result[0], result[1]),
    )

    print(
        "\nBest LBP VAL: "
        f"{best_distance}, K={best_k}, "
        f"accuracy={best_accuracy * 100:.4f}%, "
        f"macro-F1={best_macro_f1:.6f}"
    )
    print(
        "Previous best Color VAL: cosine, K=3, "
        f"accuracy={COLOR_BEST_ACCURACY * 100:.4f}%, "
        f"macro-F1={COLOR_BEST_MACRO_F1:.6f}"
    )
    print(
        "LBP minus Color: "
        f"accuracy={(best_accuracy - COLOR_BEST_ACCURACY) * 100:+.4f} "
        "percentage points, "
        f"macro-F1={best_macro_f1 - COLOR_BEST_MACRO_F1:+.6f}"
    )
    print(f"\nSaved VAL grid: {destination}")
    print("TEST received integrity checks only; no TEST metric was calculated.")


if __name__ == "__main__":
    main()

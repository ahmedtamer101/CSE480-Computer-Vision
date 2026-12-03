"""Run VAL-only K-NN experiments for Standard HOG and Pooled HOG.

Each NumPy standardizer is fitted on its descriptor's TRAIN matrix only.  VAL
queries are processed in batches, so the code never creates a 3D
(validation, training, feature) array or a full high-dimensional difference
tensor.  TEST receives read-only integrity checks and no predictions or metrics.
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
    predict_knn,
    transform_standardizer,
)


EXPECTED_ROWS = {"train": 2944, "val": 736, "test": 3669}
DESCRIPTORS = {
    "hog": {
        "display_name": "Standard HOG",
        "feature_count": 1764,
    },
    "hog_pooled": {
        "display_name": "Pooled HOG",
        "feature_count": 144,
    },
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
    {
        "feature_set": "GLCM",
        "distance": "euclidean",
        "K": 9,
        "accuracy": 0.084239,
        "macro_f1": 0.084114,
    },
)


def validate_feature_dictionary(path, expected_count):
    """Verify an ordered HOG feature dictionary."""
    if not path.is_file():
        raise SystemExit(f"Missing feature dictionary: {path}")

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
        dictionary.get("number_of_features") == expected_count
        and len(entries) == expected_count
        and indices == list(range(expected_count))
        and len(set(names)) == expected_count
        and all(
            all(field in entry for field in required_fields)
            for entry in entries
        )
    )
    if not valid:
        raise SystemExit(
            f"Dictionary {path.name} does not describe {expected_count} columns"
        )

    print(f"Dictionary: {expected_count} ordered entries in {path.name}")


def validate_split(features_dir, descriptor_key, split_name):
    """Check one split without calculating a classification metric."""
    specification = DESCRIPTORS[descriptor_key]
    expected_rows = EXPECTED_ROWS[split_name]
    expected_shape = (expected_rows, specification["feature_count"])
    x_path = features_dir / f"X_{split_name}_{descriptor_key}.npy"
    y_path = features_dir / f"y_{split_name}_{descriptor_key}.npy"
    reference_paths = [
        features_dir / f"y_{split_name}_{reference}.npy"
        for reference in ("color", "lbp", "glcm")
    ]
    required_paths = [x_path, y_path, *reference_paths]
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing files needed for validation: {', '.join(missing)}")

    X = np.load(x_path, mmap_mode="r")
    y = np.load(y_path, mmap_mode="r")
    if X.shape != expected_shape or y.shape != (expected_rows,):
        raise SystemExit(
            f"Unexpected {specification['display_name']} {split_name.upper()} "
            f"shapes: X={X.shape}, y={y.shape}"
        )
    if X.dtype != np.float32 or y.dtype != np.int64:
        raise SystemExit(
            f"Unexpected {specification['display_name']} {split_name.upper()} "
            f"dtypes: X={X.dtype}, y={y.dtype}"
        )
    if not np.isfinite(X).all():
        raise SystemExit(
            f"Non-finite value in {specification['display_name']} {split_name.upper()}"
        )
    if y.min() != 0 or y.max() != 36 or len(np.unique(y)) != 37:
        raise SystemExit(
            f"Unexpected labels in {specification['display_name']} {split_name.upper()}"
        )

    for reference_path in reference_paths:
        reference_y = np.load(reference_path, mmap_mode="r")
        if not np.array_equal(y, reference_y):
            raise SystemExit(
                f"{y_path.name} does not match {reference_path.name}"
            )

    print(
        f"{specification['display_name']:<12} {split_name.upper():5s}: "
        f"X={X.shape} {X.dtype}, y={y.shape} {y.dtype}, finite, "
        "37 classes, labels match Color/LBP/GLCM"
    )


def nearest_indices_batched(
    X_train,
    X_query,
    distance,
    max_k,
    batch_size,
):
    """Call the existing NumPy K-NN distance function on query batches."""
    batches = []
    number_of_batches = (len(X_query) + batch_size - 1) // batch_size
    for batch_number, start in enumerate(
        range(0, len(X_query), batch_size),
        start=1,
    ):
        stop = min(start + batch_size, len(X_query))
        batches.append(
            nearest_indices(
                X_train,
                X_query[start:stop],
                distance=distance,
                max_k=max_k,
            )
        )
        print(
            f"    {distance} batch {batch_number}/{number_of_batches}: "
            f"VAL rows {start}-{stop - 1}"
        )
    return np.concatenate(batches, axis=0)


def calculate_metrics(y_true, predicted):
    """Return unrounded validation accuracy and macro-F1."""
    return (
        float(accuracy_score(y_true, predicted)),
        float(f1_score(y_true, predicted, average="macro")),
    )


def run_descriptor_experiment(
    project,
    descriptor_key,
    batch_size,
):
    """Validate and run one descriptor's complete VAL-only experiment."""
    features_dir = project / "features"
    results_dir = project / "results"
    specification = DESCRIPTORS[descriptor_key]
    display_name = specification["display_name"]

    validate_feature_dictionary(
        features_dir / f"feature_dictionary_{descriptor_key}.json",
        specification["feature_count"],
    )
    for split_name in ("train", "val", "test"):
        validate_split(features_dir, descriptor_key, split_name)

    # TEST is intentionally not loaded below this point.
    X_train = np.load(features_dir / f"X_train_{descriptor_key}.npy")
    y_train = np.load(features_dir / f"y_train_{descriptor_key}.npy")
    X_val = np.load(features_dir / f"X_val_{descriptor_key}.npy")
    y_val = np.load(features_dir / f"y_val_{descriptor_key}.npy")

    mean, std = fit_standardizer(X_train)
    X_train_scaled = transform_standardizer(X_train, mean, std)
    X_val_scaled = transform_standardizer(X_val, mean, std)
    print(
        f"\n{display_name}: standardizer fitted on TRAIN; "
        "applied to TRAIN and VAL"
    )

    rows = []
    exact_results = []
    baseline_accuracy = None
    baseline_macro_f1 = None

    for distance in DISTANCES:
        print(f"  Finding {distance} neighbors in batches of {batch_size}...")
        nearest = nearest_indices_batched(
            X_train_scaled,
            X_val_scaled,
            distance=distance,
            max_k=max(K_VALUES),
            batch_size=batch_size,
        )

        # Reuse the Euclidean neighbor search for the 1-NN baseline.
        if distance == "euclidean":
            baseline_predictions = predict_knn(nearest, y_train, k=1)
            baseline_accuracy, baseline_macro_f1 = calculate_metrics(
                y_val, baseline_predictions
            )
            print(
                f"  1-NN VAL baseline: accuracy={baseline_accuracy:.6f} "
                f"({baseline_accuracy * 100:.4f}%), "
                f"macro-F1={baseline_macro_f1:.6f}"
            )

        for k in K_VALUES:
            predictions = predict_knn(nearest, y_train, k)
            accuracy, macro_f1 = calculate_metrics(y_val, predictions)
            exact_results.append((accuracy, macro_f1, distance, k))
            row = {
                "feature_set": descriptor_key,
                "distance": distance,
                "K": k,
                "VAL_accuracy": round(accuracy, 6),
                "VAL_macro_F1": round(macro_f1, 6),
            }
            rows.append(row)
            print(f"  {row}")

    destination = results_dir / f"knn_grid_{descriptor_key}_val.csv"
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    best_accuracy, best_macro_f1, best_distance, best_k = max(
        exact_results,
        key=lambda result: (result[0], result[1]),
    )
    best = {
        "feature_set": display_name,
        "distance": best_distance,
        "K": best_k,
        "accuracy": best_accuracy,
        "macro_f1": best_macro_f1,
    }
    print(
        f"\nBest {display_name} VAL: {best_distance}, K={best_k}, "
        f"accuracy={best_accuracy * 100:.4f}%, "
        f"macro-F1={best_macro_f1:.6f}"
    )
    print(f"Saved VAL grid: {destination}")
    return {
        "baseline_accuracy": baseline_accuracy,
        "baseline_macro_f1": baseline_macro_f1,
        "best": best,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run Standard and Pooled HOG K-NN grids on VAL only"
    )
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Number of validation queries per 2D distance batch",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")

    results_dir = args.project_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    experiment_results = {}
    for descriptor_key in ("hog", "hog_pooled"):
        print(f"\n{'=' * 72}")
        print(f"Running {DESCRIPTORS[descriptor_key]['display_name']}")
        print(f"{'=' * 72}")
        experiment_results[descriptor_key] = run_descriptor_experiment(
            args.project_dir,
            descriptor_key,
            args.batch_size,
        )

    all_best = [
        *PREVIOUS_BEST,
        experiment_results["hog"]["best"],
        experiment_results["hog_pooled"]["best"],
    ]
    print("\nBest validation results across all five descriptors")
    print("Feature      | Distance  | K  | Accuracy | Macro-F1")
    print("-------------|-----------|----|----------|---------")
    for result in all_best:
        print(
            f"{result['feature_set']:<12} | {result['distance']:<9} | "
            f"{result['K']:<2} | {result['accuracy'] * 100:>7.4f}% | "
            f"{result['macro_f1']:.6f}"
        )

    print("\nTEST received integrity checks only; no TEST metric was calculated.")


if __name__ == "__main__":
    main()

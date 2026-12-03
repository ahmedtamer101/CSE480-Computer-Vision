"""Validate saved SIFT-BoVW artifacts and run the VAL-only K-NN grid.

The saved visual vocabulary is loaded only for read-only integrity checks.  It
is never fitted or updated here.  TEST receives feature and label integrity
checks only; scaling, prediction, metrics, and model selection use TRAIN/VAL.
"""

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from cse480.knn import (
    fit_standardizer,
    nearest_indices,
    predict_knn,
    transform_standardizer,
)
from cse480.sift_bovw import (
    INPUT_SIZE,
    MAX_KEYPOINTS,
    MAX_TRAINING_DESCRIPTORS,
    RANDOM_STATE,
    SIFT_DESCRIPTOR_SIZE,
    VOCABULARY_SIZE,
)


EXPECTED_SHAPES = {
    "train": (2944, VOCABULARY_SIZE),
    "val": (736, VOCABULARY_SIZE),
    "test": (3669, VOCABULARY_SIZE),
}
REFERENCE_DESCRIPTORS = ("color", "lbp", "glcm", "hog", "hog_pooled")
K_VALUES = (3, 5, 9, 15)
DISTANCES = ("euclidean", "cosine")

PREVIOUS_BEST = (
    ("Color", 0.137228, 0.131761),
    ("LBP", 0.135870, 0.129693),
    ("Standard HOG", 0.127717, 0.120175),
    ("Pooled HOG", 0.095109, 0.092638),
    ("GLCM", 0.084239, 0.084114),
)


def load_json(path, description):
    """Load a required JSON object and give a simple error if it is invalid."""
    if not path.is_file():
        raise SystemExit(f"Missing {description}: {path}")
    try:
        with path.open("r", encoding="utf-8") as file:
            value = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"Could not read {description}: {error}") from error
    if not isinstance(value, dict):
        raise SystemExit(f"Expected a JSON object in {path}")
    return value


def validate_feature_dictionary(path):
    """Verify that the dictionary describes 64 ordered BoVW histogram bins."""
    dictionary = load_json(path, "SIFT-BoVW feature dictionary")
    entries = dictionary.get("features", [])
    indices = [entry.get("index") for entry in entries]
    names = [entry.get("name") for entry in entries]
    required_fields = {
        "index",
        "name",
        "method",
        "how_computed",
        "preprocessing",
        "resolution",
    }
    valid = (
        dictionary.get("feature_set") == "sift_bovw"
        and dictionary.get("number_of_features") == VOCABULARY_SIZE
        and len(entries) == VOCABULARY_SIZE
        and indices == list(range(VOCABULARY_SIZE))
        and len(set(names)) == VOCABULARY_SIZE
        and all(required_fields.issubset(entry) for entry in entries)
        and all(entry.get("resolution") == [INPUT_SIZE, INPUT_SIZE] for entry in entries)
    )
    if not valid:
        raise SystemExit(
            "SIFT-BoVW dictionary does not describe 64 ordered feature columns"
        )
    print("Dictionary: 64 ordered SIFT-BoVW feature entries")


def histograms_are_l1_normalized(matrix, tolerance=1e-5):
    """Accept an L1 sum of one, or zero for an image with no SIFT keypoints."""
    row_sums = np.asarray(matrix).sum(axis=1)
    return np.all(
        np.isclose(row_sums, 1.0, atol=tolerance)
        | np.isclose(row_sums, 0.0, atol=tolerance)
    )


def validate_split(features_dir, split_name):
    """Check one saved split without calculating a classification metric."""
    x_path = features_dir / f"X_{split_name}_sift_bovw.npy"
    y_path = features_dir / f"y_{split_name}_sift_bovw.npy"
    reference_paths = {
        descriptor: features_dir / f"y_{split_name}_{descriptor}.npy"
        for descriptor in REFERENCE_DESCRIPTORS
    }
    required_paths = (x_path, y_path, *reference_paths.values())
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing files needed for validation: {', '.join(missing)}")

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
        raise SystemExit(f"Non-finite feature found in {split_name.upper()}")
    if np.any(X < 0):
        raise SystemExit(f"Negative histogram value found in {split_name.upper()}")
    if not histograms_are_l1_normalized(X):
        raise SystemExit(
            f"SIFT-BoVW histograms are not L1-normalized in {split_name.upper()}"
        )
    if y.min() != 0 or y.max() != 36 or len(np.unique(y)) != 37:
        raise SystemExit(f"Expected all 37 classes in {split_name.upper()}")

    for descriptor, reference_path in reference_paths.items():
        reference_labels = np.load(reference_path, mmap_mode="r")
        if not np.array_equal(y, reference_labels):
            raise SystemExit(
                f"SIFT-BoVW and {descriptor} labels differ in "
                f"{split_name.upper()}"
            )

    print(
        f"{split_name.upper():5s}: X={X.shape} {X.dtype}, "
        f"y={y.shape} {y.dtype}, finite, non-negative, L1-normalized, "
        "37 classes, labels aligned"
    )


def validate_extraction_times(path):
    """Check split counts and return the vocabulary TRAIN fingerprint."""
    timings = load_json(path, "SIFT-BoVW extraction timing metadata")
    fingerprints = set()
    for split_name, expected_shape in EXPECTED_SHAPES.items():
        entry = timings.get(split_name)
        if not isinstance(entry, dict) or entry.get("images") != expected_shape[0]:
            raise SystemExit(f"Invalid extraction timing entry for {split_name.upper()}")
        fingerprint = entry.get("vocabulary_train_index_sha256")
        if not isinstance(fingerprint, str) or len(fingerprint) != 64:
            raise SystemExit(
                f"Invalid vocabulary TRAIN fingerprint for {split_name.upper()}"
            )
        fingerprints.add(fingerprint)
    if len(fingerprints) != 1:
        raise SystemExit("The three splits do not identify the same vocabulary")
    return fingerprints.pop()


def validate_vocabulary(models_dir, expected_train_fingerprint):
    """Load and inspect the saved vocabulary without fitting or modifying it."""
    vocabulary_path = models_dir / "sift_bovw_vocabulary_64.joblib"
    metadata_path = models_dir / "sift_bovw_vocabulary_64_metadata.json"
    missing = [
        str(path)
        for path in (vocabulary_path, metadata_path)
        if not path.is_file()
    ]
    if missing:
        raise SystemExit(
            "Missing saved visual-vocabulary artifact(s): " + ", ".join(missing)
        )

    external_metadata = load_json(metadata_path, "visual-vocabulary metadata")
    try:
        payload = joblib.load(vocabulary_path)
    except Exception as error:
        raise SystemExit(f"Could not load saved visual vocabulary: {error}") from error
    if not isinstance(payload, dict):
        raise SystemExit("Vocabulary joblib must contain model and metadata")
    if "vocabulary" not in payload or "metadata" not in payload:
        raise SystemExit("Vocabulary joblib is missing model or embedded metadata")
    vocabulary = payload["vocabulary"]
    embedded_metadata = payload["metadata"]
    if embedded_metadata != external_metadata:
        raise SystemExit("Embedded and JSON vocabulary metadata do not match")

    expected_metadata = {
        "vocabulary_size": VOCABULARY_SIZE,
        "random_state": RANDOM_STATE,
        "maximum_sampled_train_descriptors": MAX_TRAINING_DESCRIPTORS,
        "maximum_keypoints_per_image": MAX_KEYPOINTS,
        "sift_descriptor_size": SIFT_DESCRIPTOR_SIZE,
        "fit_split": "TRAIN only",
        "vocabulary_algorithm": "MiniBatchKMeans",
        "input_resolution": [INPUT_SIZE, INPUT_SIZE],
        "train_images": EXPECTED_SHAPES["train"][0],
        "train_index_sha256": expected_train_fingerprint,
    }
    for key, expected_value in expected_metadata.items():
        if external_metadata.get(key) != expected_value:
            raise SystemExit(
                f"Unexpected vocabulary metadata for {key}: "
                f"{external_metadata.get(key)!r} != {expected_value!r}"
            )

    if not hasattr(vocabulary, "cluster_centers_"):
        raise SystemExit("Saved vocabulary is not fitted")
    centers = np.asarray(vocabulary.cluster_centers_)
    if centers.shape != (VOCABULARY_SIZE, SIFT_DESCRIPTOR_SIZE):
        raise SystemExit(f"Unexpected vocabulary center shape: {centers.shape}")
    if not np.isfinite(centers).all():
        raise SystemExit("Vocabulary centers contain non-finite values")
    if getattr(vocabulary, "n_clusters", None) != VOCABULARY_SIZE:
        raise SystemExit("Vocabulary does not contain 64 visual words")
    if getattr(vocabulary, "random_state", None) != RANDOM_STATE:
        raise SystemExit("Vocabulary random seed is not 42")
    if getattr(vocabulary, "cse480_fitted_split_", None) != "train":
        raise SystemExit("Vocabulary is not marked as TRAIN-fitted")
    sampled = getattr(vocabulary, "cse480_sampled_descriptors_", None)
    if not isinstance(sampled, (int, np.integer)):
        raise SystemExit("Vocabulary sampled-descriptor count is missing")
    if sampled < VOCABULARY_SIZE or sampled > MAX_TRAINING_DESCRIPTORS:
        raise SystemExit("Vocabulary sampled-descriptor count is invalid")
    if external_metadata.get("sampled_train_descriptors") != int(sampled):
        raise SystemExit("Vocabulary sample count and metadata do not match")

    print(
        "Vocabulary: read-only validation passed; "
        f"centers={centers.shape}, sampled TRAIN descriptors={sampled}"
    )


def calculate_metrics(y_true, predicted):
    """Return unrounded validation accuracy and macro-F1."""
    return (
        float(accuracy_score(y_true, predicted)),
        float(f1_score(y_true, predicted, average="macro")),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run the SIFT-BoVW K-NN grid on the fixed VAL split"
    )
    parser.add_argument("--project-dir", type=Path, required=True)
    args = parser.parse_args()

    project = args.project_dir
    features_dir = project / "features"
    results_dir = project / "results"
    destination = results_dir / "knn_grid_sift_bovw_val.csv"

    if destination.exists():
        raise SystemExit(f"Refusing to overwrite existing result file: {destination}")

    validate_feature_dictionary(
        features_dir / "feature_dictionary_sift_bovw.json"
    )
    for split_name in ("train", "val", "test"):
        validate_split(features_dir, split_name)
    train_fingerprint = validate_extraction_times(
        features_dir / "sift_bovw_extraction_times.json"
    )
    validate_vocabulary(project / "models", train_fingerprint)

    # Only TRAIN and VAL are loaded for scaling, prediction, and metrics.
    X_train = np.load(features_dir / "X_train_sift_bovw.npy")
    y_train = np.load(features_dir / "y_train_sift_bovw.npy")
    X_val = np.load(features_dir / "X_val_sift_bovw.npy")
    y_val = np.load(features_dir / "y_val_sift_bovw.npy")

    mean, std = fit_standardizer(X_train)
    X_train_scaled = transform_standardizer(X_train, mean, std)
    X_val_scaled = transform_standardizer(X_val, mean, std)
    print("\nStandardizer: fitted on TRAIN; applied to TRAIN and VAL")

    rows = []
    exact_results = []
    baseline_accuracy = None
    baseline_macro_f1 = None
    for distance in DISTANCES:
        nearest = nearest_indices(
            X_train_scaled,
            X_val_scaled,
            distance=distance,
            max_k=max(K_VALUES),
        )
        if distance == "euclidean":
            baseline_predictions = predict_knn(nearest, y_train, k=1)
            baseline_accuracy, baseline_macro_f1 = calculate_metrics(
                y_val, baseline_predictions
            )
            print(
                "1-NN VAL baseline: "
                f"accuracy={baseline_accuracy:.6f} "
                f"({baseline_accuracy * 100:.4f}%), "
                f"macro-F1={baseline_macro_f1:.6f}"
            )

        for k in K_VALUES:
            predictions = predict_knn(nearest, y_train, k)
            accuracy, macro_f1 = calculate_metrics(y_val, predictions)
            exact_results.append((accuracy, macro_f1, distance, k))
            row = {
                "feature_set": "sift_bovw",
                "distance": distance,
                "K": k,
                "VAL_accuracy": round(accuracy, 6),
                "VAL_macro_F1": round(macro_f1, 6),
            }
            rows.append(row)
            print(row)

    best_accuracy, best_macro_f1, best_distance, best_k = max(
        exact_results,
        key=lambda result: (result[0], result[1]),
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    with destination.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(
        "\nBest SIFT-BoVW VAL: "
        f"{best_distance}, K={best_k}, "
        f"accuracy={best_accuracy * 100:.4f}%, "
        f"macro-F1={best_macro_f1:.6f}"
    )
    print("\nBest validation results across descriptors")
    print("Feature       | Accuracy | Macro-F1")
    print("--------------|----------|---------")
    for name, accuracy, macro_f1 in (
        *PREVIOUS_BEST,
        ("SIFT-BoVW", best_accuracy, best_macro_f1),
    ):
        print(f"{name:<13} | {accuracy * 100:>7.4f}% | {macro_f1:.6f}")

    print(f"\nSaved VAL grid: {destination}")
    print("The visual vocabulary was read only and was not retrained or modified.")
    print("TEST received integrity checks only; no TEST metric was calculated.")


if __name__ == "__main__":
    main()

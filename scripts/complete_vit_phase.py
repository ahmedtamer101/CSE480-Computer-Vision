"""Validate frozen ViT features and run the VAL-only NumPy K-NN grid.

The standardizer is fitted on TRAIN only and then applied to TRAIN and VAL.
TEST receives read-only integrity checks; it is never scaled, classified, or
used for model selection.
"""

import argparse
import csv
import hashlib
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


FEATURE_COUNT = 768
EXPECTED_ROWS = {"train": 2944, "val": 736, "test": 3669}
REFERENCE_DESCRIPTORS = (
    "color",
    "lbp",
    "glcm",
    "hog",
    "hog_pooled",
    "sift_bovw",
)
K_VALUES = (3, 5, 9, 15)
DISTANCES = ("euclidean", "cosine")

MODEL_CORE = {
    "architecture": "torchvision.models.vit_b_16",
    "pretrained_weights": "ViT_B_16_Weights.IMAGENET1K_V1",
    "extracted_representation": "pre-classifier CLS token",
    "classifier_head": "torch.nn.Identity",
    "output_dimension": FEATURE_COUNT,
    "input_resolution": [224, 224],
    "preprocessing": (
        "ViT_B_16_Weights.IMAGENET1K_V1.transforms(): resize 256, "
        "center crop 224, convert to float tensor, ImageNet normalization; "
        "no random augmentation"
    ),
    "inference_mode": True,
    "model_eval": True,
    "parameters_frozen": True,
}
MODEL_SIGNATURE = hashlib.sha256(
    json.dumps(MODEL_CORE, sort_keys=True).encode("utf-8")
).hexdigest()

PREVIOUS_BEST = (
    ("Color", 0.137228, 0.131761),
    ("LBP", 0.135870, 0.129693),
    ("Standard HOG", 0.127717, 0.120175),
    ("Pooled HOG", 0.095109, 0.092638),
    ("GLCM", 0.084239, 0.084114),
    ("SIFT-BoVW (64 words)", 0.081522, 0.078188),
)


def load_json(path, description):
    """Load a required JSON object and report a beginner-friendly error."""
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
    """Verify that the dictionary describes the 768 ordered CLS columns."""
    dictionary = load_json(path, "ViT feature dictionary")
    entries = dictionary.get("features", [])
    required_fields = {
        "index",
        "name",
        "method",
        "how_computed",
        "preprocessing",
        "resolution",
    }
    valid = (
        dictionary.get("feature_set") == "vit"
        and dictionary.get("number_of_features") == FEATURE_COUNT
        and len(entries) == FEATURE_COUNT
        and [entry.get("index") for entry in entries]
        == list(range(FEATURE_COUNT))
        and [entry.get("name") for entry in entries]
        == [f"ViT_CLS_dimension_{index}" for index in range(FEATURE_COUNT)]
        and all(required_fields.issubset(entry) for entry in entries)
        and all(
            entry.get("method") == "frozen_pretrained_vit_b_16"
            and entry.get("preprocessing") == MODEL_CORE["preprocessing"]
            and entry.get("resolution") == [224, 224]
            for entry in entries
        )
    )
    if not valid:
        raise SystemExit(
            "ViT dictionary does not describe 768 ordered CLS feature columns"
        )
    print("Dictionary: 768 ordered frozen ViT CLS feature entries")


def validate_model_metadata(path):
    """Check that saved features came from the required frozen ViT model."""
    metadata = load_json(path, "ViT model metadata")
    for key, expected_value in MODEL_CORE.items():
        if metadata.get(key) != expected_value:
            raise SystemExit(
                f"Unexpected ViT model metadata for {key}: "
                f"{metadata.get(key)!r} != {expected_value!r}"
            )
    if metadata.get("model_signature_sha256") != MODEL_SIGNATURE:
        raise SystemExit("ViT model signature is incompatible")
    train_fingerprint = metadata.get("train_index_sha256")
    if not isinstance(train_fingerprint, str) or len(train_fingerprint) != 64:
        raise SystemExit("ViT TRAIN-index fingerprint is missing or invalid")
    print(
        "Model metadata: frozen torchvision ViT-B/16, IMAGENET1K_V1, "
        "pre-classifier CLS token, 768 dimensions"
    )
    return metadata


def validate_extraction_times(path, model_signature):
    """Check image counts and model identity in extraction metadata."""
    timings = load_json(path, "ViT extraction timing metadata")
    for split_name, expected_rows in EXPECTED_ROWS.items():
        entry = timings.get(split_name)
        valid = (
            isinstance(entry, dict)
            and entry.get("images") == expected_rows
            and entry.get("model_signature_sha256") == model_signature
            and isinstance(entry.get("total_extraction_seconds"), (int, float))
            and entry["total_extraction_seconds"] > 0
            and isinstance(entry.get("mean_seconds_per_image"), (int, float))
            and entry["mean_seconds_per_image"] > 0
        )
        if not valid:
            raise SystemExit(
                f"Invalid ViT extraction timing entry for {split_name.upper()}"
            )
    print("Extraction metadata: TRAIN/VAL/TEST counts and model signatures match")


def validate_split(features_dir, split_name):
    """Perform read-only integrity checks for one saved ViT split."""
    expected_rows = EXPECTED_ROWS[split_name]
    x_path = features_dir / f"X_{split_name}_vit.npy"
    y_path = features_dir / f"y_{split_name}_vit.npy"
    reference_paths = {
        descriptor: features_dir / f"y_{split_name}_{descriptor}.npy"
        for descriptor in REFERENCE_DESCRIPTORS
    }
    required_paths = (x_path, y_path, *reference_paths.values())
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise SystemExit(
            "Missing files needed for ViT validation: " + ", ".join(missing)
        )

    X = np.load(x_path, mmap_mode="r")
    y = np.load(y_path, mmap_mode="r")
    expected_x_shape = (expected_rows, FEATURE_COUNT)
    expected_y_shape = (expected_rows,)
    if X.shape != expected_x_shape or y.shape != expected_y_shape:
        raise SystemExit(
            f"Unexpected ViT {split_name.upper()} shapes: "
            f"X={X.shape}, y={y.shape}"
        )
    if X.dtype != np.float32 or y.dtype != np.int64:
        raise SystemExit(
            f"Unexpected ViT {split_name.upper()} dtypes: "
            f"X={X.dtype}, y={y.dtype}"
        )
    if not np.isfinite(X).all():
        raise SystemExit(
            f"Non-finite ViT feature found in {split_name.upper()}"
        )
    if y.min() != 0 or y.max() != 36 or len(np.unique(y)) != 37:
        raise SystemExit(f"Expected all 37 classes in {split_name.upper()}")

    for descriptor, reference_path in reference_paths.items():
        reference_labels = np.load(reference_path, mmap_mode="r")
        if reference_labels.shape != expected_y_shape:
            raise SystemExit(
                f"Unexpected label shape in reference file {reference_path.name}"
            )
        if not np.array_equal(y, reference_labels):
            raise SystemExit(
                f"ViT and {descriptor} labels differ in {split_name.upper()}"
            )

    print(
        f"{split_name.upper():5s}: X={X.shape} {X.dtype}, "
        f"y={y.shape} {y.dtype}, finite, 37 classes, labels aligned"
    )


def nearest_indices_batched(X_train, X_query, distance, max_k, batch_size):
    """Reuse the existing NumPy distance function on query batches."""
    batches = []
    number_of_batches = (len(X_query) + batch_size - 1) // batch_size
    for batch_number, start in enumerate(
        range(0, len(X_query), batch_size), start=1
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
            f"  {distance} batch {batch_number}/{number_of_batches}: "
            f"VAL rows {start}-{stop - 1}"
        )
    return np.concatenate(batches, axis=0)


def calculate_metrics(y_true, predicted):
    """Return unrounded validation accuracy and macro-F1."""
    return (
        float(accuracy_score(y_true, predicted)),
        float(f1_score(y_true, predicted, average="macro")),
    )


def save_and_verify_results(destination, rows):
    """Create the eight-row CSV without overwriting an earlier experiment."""
    if destination.exists():
        raise SystemExit(f"Refusing to overwrite existing result file: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with destination.open("r", newline="", encoding="utf-8") as file:
        saved_rows = list(csv.DictReader(file))
    expected_grid = {
        (distance, str(k)) for distance in DISTANCES for k in K_VALUES
    }
    saved_grid = {(row["distance"], row["K"]) for row in saved_rows}
    if len(saved_rows) != 8 or saved_grid != expected_grid:
        raise RuntimeError("Saved ViT CSV does not contain the exact eight-row grid")


def main():
    parser = argparse.ArgumentParser(
        description="Run frozen ViT K-NN validation on the fixed VAL split"
    )
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Number of VAL queries in each 2D distance batch",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")

    project = args.project_dir
    features_dir = project / "features"
    destination = project / "results" / "knn_grid_vit_val.csv"
    if destination.exists():
        raise SystemExit(f"Refusing to overwrite existing result file: {destination}")

    validate_feature_dictionary(features_dir / "feature_dictionary_vit.json")
    metadata = validate_model_metadata(features_dir / "vit_model_metadata.json")
    validate_extraction_times(
        features_dir / "vit_extraction_times.json",
        metadata["model_signature_sha256"],
    )
    for split_name in ("train", "val", "test"):
        validate_split(features_dir, split_name)

    # TEST is intentionally not loaded below this point.
    X_train = np.load(features_dir / "X_train_vit.npy")
    y_train = np.load(features_dir / "y_train_vit.npy")
    X_val = np.load(features_dir / "X_val_vit.npy")
    y_val = np.load(features_dir / "y_val_vit.npy")

    mean, std = fit_standardizer(X_train)
    X_train_scaled = transform_standardizer(X_train, mean, std)
    X_val_scaled = transform_standardizer(X_val, mean, std)
    print("\nStandardizer: fitted on TRAIN; applied to TRAIN and VAL")

    rows = []
    exact_results = []
    baseline_accuracy = None
    baseline_macro_f1 = None
    for distance in DISTANCES:
        print(f"\nFinding {distance} neighbors in batches of {args.batch_size}...")
        nearest = nearest_indices_batched(
            X_train_scaled,
            X_val_scaled,
            distance=distance,
            max_k=max(K_VALUES),
            batch_size=args.batch_size,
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
                "feature_set": "vit",
                "distance": distance,
                "K": k,
                "VAL_accuracy": round(accuracy, 6),
                "VAL_macro_F1": round(macro_f1, 6),
            }
            rows.append(row)
            print(row)

    best_accuracy, best_macro_f1, best_distance, best_k = max(
        exact_results, key=lambda result: (result[0], result[1])
    )
    save_and_verify_results(destination, rows)

    print(
        "\nBest ViT VAL: "
        f"{best_distance}, K={best_k}, "
        f"accuracy={best_accuracy * 100:.4f}%, "
        f"macro-F1={best_macro_f1:.6f}"
    )
    print("\nBest validation results across descriptors")
    print("Feature                  | Accuracy | Macro-F1")
    print("-------------------------|----------|---------")
    for name, accuracy, macro_f1 in (
        *PREVIOUS_BEST,
        ("Frozen ViT-B/16 CLS", best_accuracy, best_macro_f1),
    ):
        print(f"{name:<24} | {accuracy * 100:>7.4f}% | {macro_f1:.6f}")

    print(f"\nSaved exactly eight VAL grid rows: {destination}")
    print("TEST received read-only integrity checks only; no TEST metric was calculated.")
    print("The ViT model was not loaded, retrained, fine-tuned, or downloaded.")


if __name__ == "__main__":
    main()

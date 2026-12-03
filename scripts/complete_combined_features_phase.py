"""Create combined feature sets and run VAL-only NumPy KNN experiments.

Original descriptor matrices are read only. TEST is combined and validated but
is never standardized, classified, scored, or used for model selection.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from cse480.feature_combination import (
    ALL_FEATURE_ORDER,
    ALL_FEATURES_DIMENSION,
    ALL_HANDCRAFTED_DIMENSION,
    DISPLAY_NAMES,
    EXPECTED_ROWS,
    FEATURE_COUNTS,
    HANDCRAFTED_ORDER,
    build_combined_dictionary,
    concatenate_feature_blocks,
    load_source_dictionary,
    save_json_safely,
    save_npy_safely,
    sha256_file,
    source_paths,
    standardize_train_and_val,
    validate_source_split,
)
from cse480.knn import nearest_indices, predict_knn


K_VALUES = (3, 5, 9, 15)
DISTANCES = ("euclidean", "cosine")
COMBINED_SETS = {
    "all_handcrafted": {
        "display_name": "ALL Handcrafted",
        "dimension": ALL_HANDCRAFTED_DIMENSION,
        "order": HANDCRAFTED_ORDER,
    },
    "all_features": {
        "display_name": "ALL Features",
        "dimension": ALL_FEATURES_DIMENSION,
        "order": ALL_FEATURE_ORDER,
    },
}


def combined_paths(features_dir, split_name, combined_key):
    return (
        features_dir / f"X_{split_name}_{combined_key}.npy",
        features_dir / f"y_{split_name}_{combined_key}.npy",
    )


def original_source_files(features_dir):
    files = []
    for split_name in EXPECTED_ROWS:
        for descriptor_key in ALL_FEATURE_ORDER:
            files.extend(source_paths(features_dir, split_name, descriptor_key))
    for descriptor_key in ALL_FEATURE_ORDER:
        dictionary_path = features_dir / f"feature_dictionary_{descriptor_key}.json"
        if dictionary_path.is_file():
            files.append(dictionary_path)
    return tuple(files)


def checksum_files(paths):
    return {str(path.name): sha256_file(path) for path in paths}


def validate_combined_split(features_dir, split_name, combined_key):
    specification = COMBINED_SETS[combined_key]
    x_path, y_path = combined_paths(features_dir, split_name, combined_key)
    X = np.load(x_path, mmap_mode="r")
    y = np.load(y_path, mmap_mode="r")
    expected_rows = EXPECTED_ROWS[split_name]
    if X.shape != (expected_rows, specification["dimension"]):
        raise RuntimeError(f"Unexpected combined shape in {x_path.name}: {X.shape}")
    if y.shape != (expected_rows,) or X.dtype != np.float32 or y.dtype != np.int64:
        raise RuntimeError(f"Unexpected combined dtype or label shape for {split_name}")
    if not np.isfinite(X).all():
        raise RuntimeError(f"Non-finite combined value in {x_path.name}")
    color_labels = np.load(features_dir / f"y_{split_name}_color.npy", mmap_mode="r")
    if not np.array_equal(y, color_labels):
        raise RuntimeError(f"Combined labels do not match source rows for {split_name}")
    return X, y


def create_combined_arrays(features_dir):
    """Validate sources and create both combined matrices for every split."""
    for split_name in ("train", "val", "test"):
        matrices, labels = validate_source_split(features_dir, split_name)
        all_handcrafted = concatenate_feature_blocks(
            matrices, HANDCRAFTED_ORDER
        )
        all_features = np.concatenate(
            [all_handcrafted, matrices["vit"], matrices["sift_bovw_200"]],
            axis=1,
        ).astype(np.float32, copy=False)
        if all_handcrafted.shape != (
            EXPECTED_ROWS[split_name], ALL_HANDCRAFTED_DIMENSION
        ):
            raise RuntimeError("ALL Handcrafted dimension check failed")
        if all_features.shape != (
            EXPECTED_ROWS[split_name], ALL_FEATURES_DIMENSION
        ):
            raise RuntimeError("ALL Features dimension check failed")
        if not np.array_equal(
            all_features[:, :ALL_HANDCRAFTED_DIMENSION], all_handcrafted
        ):
            raise RuntimeError("ALL Features does not start with ALL Handcrafted")

        labels_copy = np.asarray(labels, dtype=np.int64).copy()
        for combined_key, X in (
            ("all_handcrafted", all_handcrafted),
            ("all_features", all_features),
        ):
            x_path, y_path = combined_paths(
                features_dir, split_name, combined_key
            )
            save_npy_safely(x_path, X)
            save_npy_safely(y_path, labels_copy)
            validate_combined_split(features_dir, split_name, combined_key)
            print(
                f"Saved {combined_key:<16} {split_name.upper():5s}: "
                f"X={X.shape} {X.dtype}, y={labels_copy.shape} {labels_copy.dtype}"
            )


def create_combined_dictionaries(features_dir):
    source_dictionaries = {}
    dictionary_origins = {}
    for descriptor_key in ALL_FEATURE_ORDER:
        dictionary, origin = load_source_dictionary(features_dir, descriptor_key)
        source_dictionaries[descriptor_key] = dictionary
        dictionary_origins[descriptor_key] = origin

    dictionaries = {
        "all_handcrafted": build_combined_dictionary(
            "all_handcrafted", HANDCRAFTED_ORDER, source_dictionaries
        ),
        "all_features": build_combined_dictionary(
            "all_features", ALL_FEATURE_ORDER, source_dictionaries
        ),
    }
    for combined_key, dictionary in dictionaries.items():
        expected_dimension = COMBINED_SETS[combined_key]["dimension"]
        if dictionary["number_of_features"] != expected_dimension:
            raise RuntimeError(f"Wrong dictionary size for {combined_key}")
        if [entry["index"] for entry in dictionary["features"]] != list(
            range(expected_dimension)
        ):
            raise RuntimeError(f"Wrong dictionary indexing for {combined_key}")
        destination = features_dir / f"feature_dictionary_{combined_key}.json"
        save_json_safely(destination, dictionary)
        print(f"Saved {destination.name}: {expected_dimension} ordered entries")
    return dictionary_origins


def nearest_indices_batched(X_train, X_query, distance, max_k, batch_size):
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
            f"    {distance} batch {batch_number}/{number_of_batches}: "
            f"VAL rows {start}-{stop - 1}"
        )
    return np.concatenate(batches, axis=0)


def calculate_metrics(y_true, predictions):
    return (
        float(accuracy_score(y_true, predictions)),
        float(f1_score(y_true, predictions, average="macro")),
    )


def save_grid(destination, rows):
    if destination.exists():
        raise SystemExit(f"Refusing to overwrite previous result: {destination}")
    temporary = destination.with_name(destination.stem + "_in_progress.csv")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)
    with destination.open("r", newline="", encoding="utf-8") as file:
        saved = list(csv.DictReader(file))
    expected = {(distance, str(k)) for distance in DISTANCES for k in K_VALUES}
    actual = {(row["distance"], row["K"]) for row in saved}
    if len(saved) != 8 or actual != expected:
        raise RuntimeError(f"Saved grid is incomplete: {destination}")


def run_knn_experiment(project, combined_key, batch_size):
    features_dir = project / "features"
    results_dir = project / "results"
    display_name = COMBINED_SETS[combined_key]["display_name"]

    # Only TRAIN and VAL are loaded here. TEST never enters this function.
    X_train, y_train = validate_combined_split(
        features_dir, "train", combined_key
    )
    X_val, y_val = validate_combined_split(features_dir, "val", combined_key)
    X_train_scaled, X_val_scaled, _, _ = standardize_train_and_val(
        np.asarray(X_train), np.asarray(X_val)
    )
    print(f"\n{display_name}: standardizer fitted on TRAIN only")

    rows = []
    exact_results = []
    baseline = None
    for distance in DISTANCES:
        print(f"  Finding {distance} neighbors...")
        nearest = nearest_indices_batched(
            X_train_scaled,
            X_val_scaled,
            distance=distance,
            max_k=max(K_VALUES),
            batch_size=batch_size,
        )
        if distance == "euclidean":
            predictions = predict_knn(nearest, np.asarray(y_train), k=1)
            baseline = calculate_metrics(np.asarray(y_val), predictions)
            print(
                f"  1-NN baseline: accuracy={baseline[0] * 100:.4f}%, "
                f"macro-F1={baseline[1]:.6f}"
            )
        for k in K_VALUES:
            predictions = predict_knn(nearest, np.asarray(y_train), k=k)
            accuracy, macro_f1 = calculate_metrics(np.asarray(y_val), predictions)
            exact_results.append((accuracy, macro_f1, distance, k))
            row = {
                "feature_set": combined_key,
                "distance": distance,
                "K": k,
                "VAL_accuracy": round(accuracy, 6),
                "VAL_macro_F1": round(macro_f1, 6),
            }
            rows.append(row)
            print(f"  {row}")

    destination = results_dir / f"knn_grid_{combined_key}_val.csv"
    save_grid(destination, rows)
    best_accuracy, best_macro_f1, best_distance, best_k = max(
        exact_results, key=lambda result: (result[0], result[1])
    )
    print(
        f"Best {display_name}: {best_distance}, K={best_k}, "
        f"accuracy={best_accuracy * 100:.4f}%, macro-F1={best_macro_f1:.6f}"
    )
    return {
        "baseline_accuracy": baseline[0],
        "baseline_macro_f1": baseline[1],
        "best_accuracy": best_accuracy,
        "best_macro_f1": best_macro_f1,
        "best_distance": best_distance,
        "best_k": best_k,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Create combined CSE480 features and run VAL-only KNN"
    )
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")

    project = args.project_dir
    features_dir = project / "features"
    results_dir = project / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    for combined_key in COMBINED_SETS:
        destination = results_dir / f"knn_grid_{combined_key}_val.csv"
        if destination.exists():
            raise SystemExit(f"Refusing to overwrite previous result: {destination}")

    source_files = original_source_files(features_dir)
    before_hashes = checksum_files(source_files)
    create_combined_arrays(features_dir)
    dictionary_origins = create_combined_dictionaries(features_dir)
    after_hashes = checksum_files(source_files)
    if before_hashes != after_hashes:
        raise RuntimeError("An original source artifact changed during combination")

    provenance = {
        "fixed_split_rows": EXPECTED_ROWS,
        "source_order_all_handcrafted": list(HANDCRAFTED_ORDER),
        "source_order_all_features": list(ALL_FEATURE_ORDER),
        "source_feature_counts": FEATURE_COUNTS,
        "source_dictionary_origins": dictionary_origins,
        "source_file_sha256": before_hashes,
        "alignment_checks": {
            "same_row_counts": True,
            "labels_equal_row_by_row": True,
            "source_notebooks_iterate_fixed_indices_in_saved_order": True,
            "cryptographic_per_row_image_ids_available_locally": False,
        },
        "alignment_limitation": (
            "Exact label arrays and extraction code strongly support alignment, "
            "but local artifacts do not include per-row image-index manifests. "
            "Within-class row permutations therefore cannot be disproved from "
            "the copied matrices alone."
        ),
        "original_source_files_unchanged_after_combination": True,
    }
    save_json_safely(
        features_dir / "combined_feature_provenance.json", provenance
    )
    print("Original source SHA-256 checks passed before and after combination.")

    experiment_results = {
        key: run_knn_experiment(project, key, args.batch_size)
        for key in COMBINED_SETS
    }
    print("\nComparison with the previous best frozen ViT result")
    print("Feature set       | Best VAL accuracy | Difference from ViT")
    print("------------------|-------------------|--------------------")
    vit_accuracy = 0.925272
    for key, result in experiment_results.items():
        difference = result["best_accuracy"] - vit_accuracy
        print(
            f"{COMBINED_SETS[key]['display_name']:<17} | "
            f"{result['best_accuracy'] * 100:>16.4f}% | "
            f"{difference * 100:>+18.4f} points"
        )
    print("Frozen ViT        |          92.5272% |            baseline")
    print("\nTEST received integrity checks and concatenation only; no TEST metric was calculated.")


if __name__ == "__main__":
    main()

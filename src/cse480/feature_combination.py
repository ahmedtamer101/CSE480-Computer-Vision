"""Validation and concatenation helpers for the CSE480 combined features."""

import hashlib
import json
from pathlib import Path

import numpy as np

from cse480.knn import fit_standardizer, transform_standardizer
from cse480.sift_bovw import make_sift_bovw_feature_dictionary


EXPECTED_ROWS = {"train": 2944, "val": 736, "test": 3669}
FEATURE_COUNTS = {
    "color": 90,
    "lbp": 170,
    "glcm": 40,
    "hog": 1764,
    "hog_pooled": 144,
    "vit": 768,
    "sift_bovw_200": 200,
}
DISPLAY_NAMES = {
    "color": "Color",
    "lbp": "LBP",
    "glcm": "GLCM",
    "hog": "Standard HOG",
    "hog_pooled": "Pooled HOG",
    "vit": "Frozen ViT-B/16 CLS",
    "sift_bovw_200": "Corrected SIFT-BoVW (200 words)",
}
HANDCRAFTED_ORDER = ("color", "lbp", "glcm", "hog", "hog_pooled")
ALL_FEATURE_ORDER = (*HANDCRAFTED_ORDER, "vit", "sift_bovw_200")
ALL_HANDCRAFTED_DIMENSION = sum(FEATURE_COUNTS[key] for key in HANDCRAFTED_ORDER)
ALL_FEATURES_DIMENSION = sum(FEATURE_COUNTS[key] for key in ALL_FEATURE_ORDER)


def sha256_file(path, chunk_size=1024 * 1024):
    """Return a file checksum without loading the whole file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def source_paths(features_dir, split_name, descriptor_key):
    """Return the original X/y paths for one descriptor and split."""
    features_dir = Path(features_dir)
    return (
        features_dir / f"X_{split_name}_{descriptor_key}.npy",
        features_dir / f"y_{split_name}_{descriptor_key}.npy",
    )


def validate_labels_equal(label_arrays):
    """Require exact row-by-row equality across named label arrays."""
    items = list(label_arrays.items())
    if not items:
        raise ValueError("At least one label array is required")
    reference_name, reference = items[0]
    reference = np.asarray(reference)
    for name, labels in items[1:]:
        if not np.array_equal(reference, np.asarray(labels)):
            raise ValueError(
                f"Labels for {name} do not match {reference_name} row by row"
            )
    return reference


def validate_source_split(features_dir, split_name, descriptor_keys=ALL_FEATURE_ORDER):
    """Read and validate source arrays without modifying them."""
    if split_name not in EXPECTED_ROWS:
        raise ValueError(f"Unknown split: {split_name}")
    expected_rows = EXPECTED_ROWS[split_name]
    matrices = {}
    labels = {}
    for key in descriptor_keys:
        x_path, y_path = source_paths(features_dir, split_name, key)
        if not x_path.is_file() or not y_path.is_file():
            raise FileNotFoundError(f"Missing source files: {x_path}, {y_path}")
        X = np.load(x_path, mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")
        expected_shape = (expected_rows, FEATURE_COUNTS[key])
        if X.shape != expected_shape or y.shape != (expected_rows,):
            raise ValueError(
                f"Unexpected {key} {split_name} shapes: X={X.shape}, y={y.shape}"
            )
        if X.dtype != np.float32 or y.dtype != np.int64:
            raise ValueError(
                f"Unexpected {key} {split_name} dtypes: X={X.dtype}, y={y.dtype}"
            )
        if not np.isfinite(X).all():
            raise ValueError(f"Non-finite value in {key} {split_name}")
        if y.min() != 0 or y.max() != 36 or len(np.unique(y)) != 37:
            raise ValueError(f"Expected all 37 labels in {key} {split_name}")
        matrices[key] = X
        labels[key] = y
    reference_labels = validate_labels_equal(labels)
    return matrices, reference_labels


def concatenate_feature_blocks(blocks, descriptor_order, expected_counts=None):
    """Concatenate feature blocks in an explicit, testable order."""
    expected_counts = FEATURE_COUNTS if expected_counts is None else expected_counts
    if not descriptor_order:
        raise ValueError("descriptor_order must not be empty")
    arrays = []
    row_count = None
    for key in descriptor_order:
        if key not in blocks:
            raise KeyError(f"Missing feature block: {key}")
        array = np.asarray(blocks[key])
        if array.ndim != 2:
            raise ValueError(f"Feature block {key} must be two-dimensional")
        if key in expected_counts and array.shape[1] != expected_counts[key]:
            raise ValueError(
                f"Feature block {key} has {array.shape[1]} columns; "
                f"expected {expected_counts[key]}"
            )
        if array.dtype != np.float32:
            raise ValueError(f"Feature block {key} must use float32")
        if not np.isfinite(array).all():
            raise ValueError(f"Feature block {key} contains non-finite values")
        if row_count is None:
            row_count = len(array)
        elif len(array) != row_count:
            raise ValueError("Feature blocks do not have the same row count")
        arrays.append(array)
    return np.concatenate(arrays, axis=1).astype(np.float32, copy=False)


def corrected_sift_dictionary():
    """Reconstruct the missing corrected-SIFT dictionary from tested settings."""
    return make_sift_bovw_feature_dictionary(
        vocabulary_size=200,
        input_size=224,
        max_keypoints=200,
    )


def load_source_dictionary(features_dir, descriptor_key):
    """Load one source dictionary, with a documented corrected-SIFT fallback."""
    features_dir = Path(features_dir)
    path = features_dir / f"feature_dictionary_{descriptor_key}.json"
    if descriptor_key == "sift_bovw_200" and not path.is_file():
        dictionary = corrected_sift_dictionary()
        origin = "reconstructed_from_tested_sift_bovw_module"
    else:
        if not path.is_file():
            raise FileNotFoundError(f"Missing feature dictionary: {path}")
        with path.open("r", encoding="utf-8") as file:
            dictionary = json.load(file)
        origin = str(path.name)

    expected_count = FEATURE_COUNTS[descriptor_key]
    entries = dictionary.get("features", [])
    required = {
        "index", "name", "method", "how_computed", "preprocessing", "resolution"
    }
    valid = (
        dictionary.get("number_of_features") == expected_count
        and len(entries) == expected_count
        and [entry.get("index") for entry in entries] == list(range(expected_count))
        and all(required.issubset(entry) for entry in entries)
    )
    if not valid:
        raise ValueError(
            f"Dictionary for {descriptor_key} does not describe {expected_count} columns"
        )
    return dictionary, origin


def build_combined_dictionary(feature_set, descriptor_order, source_dictionaries):
    """Build a globally indexed dictionary while retaining source provenance."""
    combined_entries = []
    sources = []
    global_index = 0
    for key in descriptor_order:
        dictionary = source_dictionaries[key]
        start_index = global_index
        for source_entry in dictionary["features"]:
            combined_entries.append({
                "index": global_index,
                "name": f"{key}__{source_entry['name']}",
                "source_descriptor": key,
                "source_descriptor_name": DISPLAY_NAMES[key],
                "source_method": source_entry["method"],
                "source_feature_index": source_entry["index"],
                "source_feature_name": source_entry["name"],
                "how_computed": source_entry["how_computed"],
                "preprocessing": source_entry["preprocessing"],
                "resolution": source_entry["resolution"],
            })
            global_index += 1
        sources.append({
            "descriptor": key,
            "display_name": DISPLAY_NAMES[key],
            "start_index": start_index,
            "stop_index_exclusive": global_index,
            "number_of_features": FEATURE_COUNTS[key],
        })

    return {
        "feature_set": feature_set,
        "number_of_features": global_index,
        "concatenation_order": list(descriptor_order),
        "sources": sources,
        "features": combined_entries,
    }


def standardize_train_and_val(X_train, X_val):
    """Fit scaling statistics on TRAIN only, then transform TRAIN and VAL."""
    mean, std = fit_standardizer(X_train)
    return (
        transform_standardizer(X_train, mean, std),
        transform_standardizer(X_val, mean, std),
        mean,
        std,
    )


def save_npy_safely(destination, value):
    """Atomically replace one NumPy destination through a temporary file."""
    destination = Path(destination)
    temporary = destination.with_name(destination.stem + "_in_progress.npy")
    np.save(temporary, value)
    temporary.replace(destination)


def save_json_safely(destination, value):
    """Atomically replace one JSON destination through a temporary file."""
    destination = Path(destination)
    temporary = destination.with_name(destination.stem + "_in_progress.json")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False)
    temporary.replace(destination)

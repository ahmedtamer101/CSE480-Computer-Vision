"""TRAIN-only mRMR feature selection helpers for the CSE480 project.

This module deliberately delegates feature ranking to the external
``mrmr-selection`` package. It does not contain a custom mRMR algorithm.
"""

from importlib.metadata import version
import json
import time

import numpy as np
import pandas as pd
from mrmr import mrmr_classif

from cse480.knn import fit_standardizer, transform_standardizer


MRMR_PACKAGE = "mrmr-selection"
MRMR_PACKAGE_VERSION = version(MRMR_PACKAGE)
MRMR_RELEVANCE = "f"
MRMR_RELEVANCE_DESCRIPTION = "ANOVA F-statistic (sklearn f_classif)"
MRMR_REDUNDANCY = "c"
MRMR_REDUNDANCY_DESCRIPTION = "absolute Pearson correlation"
MRMR_DENOMINATOR = "mean"
MRMR_CRITERION = "quotient: relevance / mean absolute redundancy"
DESCRIPTOR_ORDER = (
    "color",
    "lbp",
    "glcm",
    "hog",
    "hog_pooled",
    "vit",
    "sift_bovw_200",
)


def validate_ranking(indices, number_of_columns, expected_length):
    """Validate that a ranked selection contains unique, valid columns."""
    ranking = np.asarray(indices, dtype=np.int64)
    if ranking.shape != (expected_length,):
        raise ValueError(
            f"Expected {expected_length} selected indices, got {ranking.shape}"
        )
    if len(np.unique(ranking)) != expected_length:
        raise ValueError("Selected feature indices are not unique")
    if np.any(ranking < 0) or np.any(ranking >= number_of_columns):
        raise ValueError("Selected feature index is out of range")
    return ranking


def select_mrmr_ranking(
    X_train,
    y_train,
    max_features=100,
    n_jobs=1,
    show_progress=True,
):
    """Run real library mRMR once on TRAIN and return its greedy ranking.

    The official package documents the returned list as a ranking, so its
    first 20 and 50 entries are valid prefixes of a single 100-feature run.
    This function has no VAL or TEST arguments, which prevents label leakage.
    """
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    if X_train.ndim != 2 or y_train.ndim != 1 or len(X_train) != len(y_train):
        raise ValueError("TRAIN features and labels have incompatible shapes")
    if X_train.dtype != np.float32 or y_train.dtype != np.int64:
        raise ValueError("Expected float32 TRAIN features and int64 labels")
    if not np.isfinite(X_train).all():
        raise ValueError("TRAIN features contain non-finite values")
    if max_features < 1 or max_features > X_train.shape[1]:
        raise ValueError("Invalid number of mRMR features")

    column_names = [f"feature_{index}" for index in range(X_train.shape[1])]
    frame = pd.DataFrame(X_train, columns=column_names, copy=False)
    target = pd.Series(y_train, name="class_label", copy=False)
    start = time.perf_counter()
    selected_names = mrmr_classif(
        X=frame,
        y=target,
        K=max_features,
        relevance=MRMR_RELEVANCE,
        redundancy=MRMR_REDUNDANCY,
        denominator=MRMR_DENOMINATOR,
        only_same_domain=False,
        return_scores=False,
        n_jobs=n_jobs,
        show_progress=show_progress,
    )
    elapsed = time.perf_counter() - start
    indices = [int(name.removeprefix("feature_")) for name in selected_names]
    ranking = validate_ranking(indices, X_train.shape[1], max_features)
    return ranking, float(elapsed)


def select_original_columns(matrix, selected_indices):
    """Copy the original values from selected columns; never use mRMR scores."""
    matrix = np.asarray(matrix)
    indices = np.asarray(selected_indices, dtype=np.int64)
    if matrix.ndim != 2:
        raise ValueError("Feature matrix must be two-dimensional")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Selected indices must be unique")
    if np.any(indices < 0) or np.any(indices >= matrix.shape[1]):
        raise ValueError("Selected index is out of range")
    selected = matrix[:, indices].astype(np.float32, copy=True)
    if not np.array_equal(selected, matrix[:, indices]):
        raise RuntimeError("Selected values differ from the source matrix")
    return selected


def select_and_standardize_train_val(X_train, X_val, selected_indices):
    """Select identical columns, then fit standardization on TRAIN only."""
    train_selected = select_original_columns(X_train, selected_indices)
    val_selected = select_original_columns(X_val, selected_indices)
    mean, std = fit_standardizer(train_selected)
    return (
        transform_standardizer(train_selected, mean, std),
        transform_standardizer(val_selected, mean, std),
        train_selected,
        val_selected,
        mean,
        std,
    )


def load_and_validate_feature_dictionary(path, expected_count):
    """Load the globally indexed ALL Features dictionary."""
    with open(path, "r", encoding="utf-8") as file:
        dictionary = json.load(file)
    entries = dictionary.get("features", [])
    if dictionary.get("number_of_features") != expected_count:
        raise ValueError("Feature dictionary count mismatch")
    if len(entries) != expected_count:
        raise ValueError("Feature dictionary entry count mismatch")
    if [entry.get("index") for entry in entries] != list(range(expected_count)):
        raise ValueError("Feature dictionary indices are not globally ordered")
    return dictionary


def map_selected_features(selected_indices, dictionary):
    """Map a ranked index list to reusable names and descriptor provenance."""
    entries = dictionary["features"]
    mapped = []
    for rank, index in enumerate(np.asarray(selected_indices, dtype=np.int64), start=1):
        entry = entries[int(index)]
        if entry["index"] != int(index):
            raise ValueError("Dictionary index does not match its list position")
        mapped.append({
            "rank": rank,
            "global_index": int(index),
            "feature_name": entry["name"],
            "source_descriptor": entry["source_descriptor"],
            "source_descriptor_name": entry["source_descriptor_name"],
            "source_method": entry["source_method"],
            "source_feature_index": entry["source_feature_index"],
            "source_feature_name": entry["source_feature_name"],
        })
    return mapped


def map_independent_selected_features(
    selected_local_indices,
    all_features_dictionary,
    *,
    global_offset,
    expected_descriptor,
):
    """Map one method's local ranking to local and legacy-global indices.

    Independent mRMR is run against a method-specific matrix, so the index used
    to select a column is always ``local_index``.  ``global_all_features_index``
    is recorded only as a provenance aid for the pre-existing 3,176-column
    dictionary; it is never used to fit the corrected selector.
    """
    entries = all_features_dictionary["features"]
    mapped = []
    for rank, local_index in enumerate(
        np.asarray(selected_local_indices, dtype=np.int64), start=1
    ):
        global_index = global_offset + int(local_index)
        if global_index < 0 or global_index >= len(entries):
            raise ValueError("Mapped global feature index is out of range")
        entry = entries[global_index]
        if entry.get("index") != global_index:
            raise ValueError("Dictionary index does not match its list position")
        if entry.get("source_descriptor") != expected_descriptor:
            raise ValueError(
                "Mapped feature belongs to the wrong source descriptor: "
                f"{entry.get('source_descriptor')} != {expected_descriptor}"
            )
        if entry.get("source_feature_index") != int(local_index):
            raise ValueError("Local feature index does not match dictionary mapping")
        mapped.append({
            "rank": rank,
            "local_index": int(local_index),
            "global_all_features_index": global_index,
            "feature_name": entry["source_feature_name"],
            "combined_feature_name": entry["name"],
            "source_descriptor": entry["source_descriptor"],
            "source_descriptor_name": entry["source_descriptor_name"],
            "source_method": entry["source_method"],
            "source_feature_index": entry["source_feature_index"],
            "how_computed": entry.get("how_computed"),
            "preprocessing": entry.get("preprocessing"),
            "resolution": entry.get("resolution"),
        })
    return mapped


def count_selected_descriptors(mapped_features):
    """Count selected features from each descriptor in a fixed table order."""
    counts = {descriptor: 0 for descriptor in DESCRIPTOR_ORDER}
    for feature in mapped_features:
        descriptor = feature["source_descriptor"]
        if descriptor not in counts:
            raise ValueError(f"Unknown source descriptor: {descriptor}")
        counts[descriptor] += 1
    return counts


def mrmr_metadata():
    """Return explicit settings required to reproduce the library call."""
    return {
        "package": MRMR_PACKAGE,
        "package_version": MRMR_PACKAGE_VERSION,
        "function": "mrmr.mrmr_classif",
        "fit_split": "TRAIN only",
        "relevance": MRMR_RELEVANCE,
        "relevance_description": MRMR_RELEVANCE_DESCRIPTION,
        "redundancy": MRMR_REDUNDANCY,
        "redundancy_description": MRMR_REDUNDANCY_DESCRIPTION,
        "denominator": MRMR_DENOMINATOR,
        "criterion": MRMR_CRITERION,
        "only_same_domain": False,
        "ranking_prefix_reuse": True,
        "ranking_prefix_explanation": (
            "The package documents its output as a greedy ranking; the first "
            "20 and 50 entries of the 100-feature ranking are reused."
        ),
    }

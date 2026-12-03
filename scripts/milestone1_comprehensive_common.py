"""Paths and artifact checks for the comprehensive Milestone 1 revision."""

import sys

import numpy as np

from milestone1_revision_common import (
    FEATURES, RESULTS, REVISION, ROOT, ROWS, SETS, digest, load_feature, read_json, require_cached_labels,
)

sys.path.insert(0, str(ROOT / "src"))

V3 = "milestone1_comprehensive_v3"
FEATURE_OUT = FEATURES / V3
VAL_OUT = RESULTS / V3
TEST_OUT = RESULTS / "milestone1_supplementary_test_v3"
WIDTHS = {**SETS, "glcm": 48, "all_handcrafted": 2216, "all_features": 3184}
REBUILT = {"glcm", "all_handcrafted", "all_features"}
RANKED = ("all_handcrafted", "vit", "sift_bovw_200", "all_features")
SPLITS = ("train", "val", "test")
ORIGINAL_FILES = ROOT / "docs/milestone1_original_artifact_sha256.json"
V2_LOCK_SHA = "cb2dd5504dd308f005137baabfe9f9d355805439f06137c9d5159342af0c4fa8"
FEATURE_VERSION = {key: V3 if key in REBUILT else REVISION if key == "lbp" else "original" for key in WIDTHS}


def check_hashes(directory, expected):
    for relative, sha256 in expected.items():
        if digest(directory / relative) != sha256:
            raise ValueError(f"Checksum mismatch: {directory / relative}")


def v2_val_lock():
    path = RESULTS / REVISION / "validation_lock.json"
    if digest(path) != V2_LOCK_SHA:
        raise ValueError("Previous VAL lock does not match the audited revision")
    lock = read_json(path)
    check_hashes(path.parent, lock["result_sha256"])
    check_hashes(ROOT, lock["source_sha256"])
    return lock


def paths_for(split, key):
    source = FEATURE_VERSION[key]
    if source == "original":
        return tuple(FEATURES / f"{prefix}_{split}_{key}.npy" for prefix in ("X", "y"))
    directory = FEATURES / source
    if source == REVISION and split == "test":
        directory /= "test_only"
    return directory / f"X_{split}_{key}.npy", directory / f"y_{split}.npy"


def source_hashes(path):
    if path.parent == FEATURES:
        return read_json(ORIGINAL_FILES)[path.relative_to(ROOT).as_posix()]
    manifest = read_json(path.parent / "feature_manifest.json")
    return manifest["files_sha256"][path.name]


def verified_input(split, key, labels):
    x, y = paths_for(split, key)
    hashes = {path.relative_to(ROOT).as_posix(): source_hashes(path) for path in (x, y)}
    check_hashes(ROOT, hashes)
    require_cached_labels(y, labels)
    return load_feature(x, split, WIDTHS[key]), hashes


def label_vectors(ordered):
    return {split: np.asarray([label for _, label in rows], dtype=np.int64) for split, rows in ordered.items()}

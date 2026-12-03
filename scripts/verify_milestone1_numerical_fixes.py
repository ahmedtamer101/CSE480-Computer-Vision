"""Audit Color on original images and compare both scalers on fixed VAL cases."""

import argparse
from collections import Counter
import importlib.util
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from build_milestone1_lbp_v2 import image_stream
from milestone1_revision_common import FEATURES, RESULTS, ROOT, digest, official_rows, read_json
from run_milestone1_val_v2 import read_csv
from cse480 import color, knn


STAGE_A = RESULTS / "milestone1_comprehensive_v3"
REVISION = FEATURES / "milestone1_revision_v2"


def published_module(name):
    relative = Path(f"src/cse480/{name}.py")
    path = ROOT / "docs/milestone1_locked_sources" / relative
    originals = read_json(ROOT / "docs/milestone1_original_artifact_sha256.json")
    if digest(path) != originals[relative.as_posix()]:
        raise ValueError(f"Historical source checksum mismatch: {relative}")
    spec = importlib.util.spec_from_file_location(f"published_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_color(images, ordered):
    if digest(images, "md5") != "5c4f3ee8e5d25df40f4fd59a7f44e54c":
        raise ValueError("Expected the complete original Oxford JPEG archive")
    original = published_module("color")
    rows = {image: (split, index) for split, records in ordered.items()
            for index, (image, _) in enumerate(records)}
    caches = {split: np.load(FEATURES / f"X_{split}_color.npy", mmap_mode="r") for split in ordered}
    preexisting = Counter()
    maximum = Counter()
    cv2.setNumThreads(1)
    for image, rgb in image_stream(images, rows):
        split, index = rows[image]
        old = original.extract_color_features(rgb)
        new = color.extract_color_features(rgb)
        if not np.array_equal(old.view(np.uint32), new.view(np.uint32)):
            raise ValueError(f"Color fix changes {split} row {index} ({image})")
        cached = caches[split][index]
        preexisting[split] += int(not np.array_equal(old, cached))
        maximum[split] = max(maximum[split], float(np.max(np.abs(old - cached))))
        np.testing.assert_allclose(new, cached, rtol=1e-5, atol=2e-6)
    print(f"Color: {len(rows)} bit-exact old/new rows. Pre-existing raw/cache differences:")
    for split in ordered:
        print(f"  {split}: {preexisting[split]} rows, maximum absolute difference {maximum[split]:.9g}")


def neighbor_labels(train, val, labels, distance):
    metric = "sqeuclidean" if distance == "euclidean" else "cosine"
    distances = cdist(val, train, metric=metric)
    if metric == "cosine":
        distances[np.isnan(distances)] = 1.0  # Published zero-vector convention.
    return labels[np.argsort(distances, kind="stable", axis=1)[:, :15]]


def fixed_vote(labels, count):
    # Counter resolves equal counts in first-occurrence (nearest) order.
    return np.array([Counter(row[:count].tolist()).most_common(1)[0][0] for row in labels])


def check_val(ordered):
    old = published_module("knn")
    train_labels, val_labels = (np.array([y for _, y in ordered[s]]) for s in ("train", "val"))
    lock = read_json(STAGE_A / "validation_lock.json")
    cases = {r["case_id"]: r for r in lock["cases"]}
    grid = read_csv(STAGE_A / "knn_grid_val.csv")
    checked = 0
    max_change = 0.0
    max_reference_error = 0.0

    def load_pair(key):
        paths = cases[f"{key}__1nn"]["paths"]
        return [np.load(ROOT / paths[s][0], mmap_mode="r") for s in ("train", "val")]

    def compare(train, val, settings):
        nonlocal checked, max_change, max_reference_error
        previous_fit = old.fit_standardizer(train)
        current_fit = knn.fit_standardizer(train)
        ref_mean = train.mean(axis=0, dtype=np.float64)
        ref_std = train.std(axis=0, dtype=np.float64)
        if np.any(np.ptp(train, axis=0) == 0):
            raise ValueError("Unexpected constant column in published TRAIN features")
        previous = []
        current = []
        for raw in (train, val):
            before = old.transform_standardizer(raw, *previous_fit)
            after = knn.transform_standardizer(raw, *current_fit)
            reference = (raw - ref_mean) / ref_std
            np.testing.assert_allclose(after, reference, rtol=1.5e-7, atol=1e-10)
            max_change = max(max_change, float(np.max(np.abs(after - before))))
            max_reference_error = max(max_reference_error, float(np.max(np.abs(after - reference))))
            previous.append(before)
            current.append(after)
        for distance in sorted({d for d, _, _ in settings}):
            old_neighbors = neighbor_labels(*previous, train_labels, distance)
            new_neighbors = neighbor_labels(*current, train_labels, distance)
            for metric, count, record in settings:
                if metric != distance:
                    continue
                predicted = fixed_vote(new_neighbors, count)
                np.testing.assert_array_equal(predicted, fixed_vote(old_neighbors, count))
                f1 = f1_score(val_labels, predicted, labels=np.arange(37), average="macro", zero_division=0)
                np.testing.assert_allclose([np.mean(val_labels == predicted), f1],
                                           [float(record["VAL_accuracy"]), float(record["VAL_macro_F1"])],
                                           rtol=0, atol=2e-15)
                checked += 1

    for baseline in read_csv(STAGE_A / "one_nn_val.csv"):
        key = baseline["feature_key"]
        settings = [(r["distance"], int(r["K"]), r) for r in grid if r["feature_key"] == key]
        compare(*load_pair(key), [("euclidean", 1, baseline), *settings])
    for row in read_csv(STAGE_A / "mrmr_val.csv"):
        key = row["feature_key"]
        train, val = load_pair(key)
        columns = cases[f"{key}__mrmr_{row['selected_features']}"]["columns"]
        compare(train[:, columns], val[:, columns], [(row["distance"], int(row["K"]), row)])
    for row in read_csv(STAGE_A / "submission_evidence/table_1_1_preprocessing.csv"):
        pair = load_pair("lbp") if row["selected_on_VAL"] == "True" else [
            np.load(REVISION / "preprocessing" / f"X_{s}_lbp_{row['configuration_key']}.npy", mmap_mode="r")
            for s in ("train", "val")]
        compare(*pair, [("euclidean", 1, row)])
    if checked != 102:
        raise ValueError(f"Expected 102 locked VAL rows, found {checked}")
    print(f"VAL: {checked} score pairs matched, {checked * len(val_labels):,} identical decisions.")
    print(f"Maximum absolute coordinate differences: old/new {max_change:.9g}, new/reference {max_reference_error:.9g}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    args = parser.parse_args()
    splits = official_rows(args.annotations, ("train", "val", "test"))
    check_color(args.images, splits)
    with threadpool_limits(limits=1):
        check_val({name: splits[name] for name in ("train", "val")})

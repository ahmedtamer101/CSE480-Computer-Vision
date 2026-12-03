"""Read-only comparison of the published Color and corrected LBP image caches."""

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import tarfile

import cv2
import numpy as np
from PIL import Image, __version__ as pillow_version
from threadpoolctl import threadpool_limits

from milestone1_comprehensive_common import FEATURE_OUT, VAL_OUT, paths_for, verified_input
from milestone1_revision_common import IMAGES_MD5, digest, official_rows, read_json
from run_milestone1_val_v2 import read_csv
from verify_milestone1_numerical_fixes import fixed_vote, neighbor_labels, published_module
from cse480.color import extract_color_features, make_color_feature_dictionary
from cse480.hog import preprocess_rgb_image
from cse480.knn import fit_standardizer, transform_standardizer
from cse480.lbp_v2 import extract_lbp_features_v2
from cse480.preprocessing import histogram_equalization


def compare_color_decisions(cached, fresh, labels):
    train_y, val_y = (labels[s] for s in ("train", "val"))
    lock = read_json(VAL_OUT / "validation_lock.json")
    grid = read_csv(VAL_OUT / "knn_grid_val.csv")
    ranking_rows = read_csv(VAL_OUT / "mrmr_val.csv")
    output = {}
    for key in ("color", "all_handcrafted", "all_features"):
        matrices = [np.load(paths_for(s, key)[0], mmap_mode="r") for s in ("train", "val")]
        updated = [x.copy() for x in matrices]
        for split, before, after in zip(("train", "val"), matrices, updated):
            np.testing.assert_array_equal(before[:, :90], cached[split])
            after[:, :90] = fresh[split]

        case_counts = {}

        def compare(old, new, settings, label):
            distances = {distance for distance, _ in settings}
            neighbors = {}
            for name, matrices_pair in (("cached", old), ("fresh", new)):
                fit = fit_standardizer(matrices_pair[0])
                pair = [transform_standardizer(matrix, *fit) for matrix in matrices_pair]
                for distance in distances:
                    neighbors[name, distance] = neighbor_labels(*pair, train_y, distance)
            for metric, count in settings:
                before = fixed_vote(neighbors["cached", metric], count)
                after = fixed_vote(neighbors["fresh", metric], count)
                assert before.shape == after.shape == val_y.shape
                case_counts[f"{label}:{metric}:{count}"] = int(np.count_nonzero(before != after))

        settings = [("euclidean", 1)]
        settings += [(row["distance"], int(row["K"])) for row in grid if row["feature_key"] == key]
        compare(matrices, updated, settings, "full")
        for row in ranking_rows:
            if row["feature_key"] != key:
                continue
            count = row["selected_features"]
            case = next(c for c in lock["cases"] if c["case_id"] == f"{key}__mrmr_{count}")
            columns = case["columns"]
            compare([x[:, columns] for x in matrices], [x[:, columns] for x in updated],
                    [(row["distance"], int(row["K"]))], f"mrmr_{count}")
        output[key] = case_counts
    return output


def audit(images, annotations, color_only):
    if digest(images, "md5") != IMAGES_MD5:
        raise ValueError("Expected the complete original Oxford JPEG archive")
    records = official_rows(annotations, ("train", "val", "test"))
    labels = {s: np.asarray([label for _, label in rows]) for s, rows in records.items()}
    locations = {image: (s, i) for s, rows in records.items() for i, (image, _) in enumerate(rows)}
    color = {s: verified_input(s, "color", labels[s])[0] for s in records}
    lbp = {} if color_only else {s: verified_input(s, "lbp", labels[s])[0] for s in records}
    regenerated = {s: np.empty_like(x) for s, x in color.items() if s != "test"}
    names = [entry["name"] for entry in make_color_feature_dictionary()["features"]]
    old = published_module("color")
    rows = {s: [] for s in records}
    counters = {s: Counter() for s in records}
    seen = set()
    cv2.setNumThreads(1)
    with tarfile.open(images, "r|gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if not member.isfile() or name.suffix != ".jpg" or name.stem not in locations:
                continue
            if name.stem in seen:
                raise ValueError(f"Duplicate image {name.stem}")
            seen.add(name.stem)
            split, row = locations[name.stem]
            count = counters[split]
            with archive.extractfile(member) as stream:
                encoded = stream.read()
            with Image.open(BytesIO(encoded)) as image:
                rgb = np.asarray(image.convert("RGB"))
            actual = extract_color_features(rgb)
            np.testing.assert_array_equal(actual.view(np.uint32),
                                          old.extract_color_features(rgb).view(np.uint32))
            expected = color[split][row]
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-6)
            if split in regenerated:
                regenerated[split][row] = actual
            decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8),
                                  cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
            same_decode = np.array_equal(decoded, rgb)
            count["decode_exact"] += int(same_decode)
            for column in np.flatnonzero(actual != expected):
                reference, value = float(expected[column]), float(actual[column])
                error = abs(value - reference)
                rows[split].append({
                    "index": row, "image": name.stem, "column": int(column), "name": names[column],
                    "cached": reference, "extracted": value, "absolute_error": error,
                    "relative_error": error / abs(reference) if reference else None,
                })
            if not np.array_equal(actual, expected):
                count["different_rows"] += 1
                cv2.setUseOptimized(False)
                try:
                    unoptimized = extract_color_features(rgb)
                finally:
                    cv2.setUseOptimized(True)
                count["resolved_without_optimization"] += int(np.array_equal(unoptimized, expected))
                alternative = actual if same_decode else extract_color_features(decoded)
                count["resolved_with_opencv_decoder"] += int(np.array_equal(alternative, expected))
            if lbp:
                actual_lbp = extract_lbp_features_v2(histogram_equalization(preprocess_rgb_image(rgb)))
                if not np.array_equal(actual_lbp, lbp[split][row]):
                    raise ValueError(f"Corrected LBP cache mismatch for {split} {row}: {name.stem}")
                count["corrected_lbp_exact"] += 1
    if seen != set(locations):
        raise ValueError("Missing original images")
    with threadpool_limits(limits=1):
        decisions = compare_color_decisions(color, regenerated, labels)
    return {
        "versions": {"opencv": cv2.__version__, "numpy": np.__version__, "pillow": pillow_version},
        "counts": counters, "color_different_cells": rows, "color_val_decision_changes": decisions,
        "row_manifests": str(FEATURE_OUT.relative_to(FEATURE_OUT.parents[1])),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--color-only", action="store_true", help="Skip corrected LBP extraction")
    args = parser.parse_args()
    print(json.dumps(audit(args.images, args.annotations, args.color_only), indent=2))

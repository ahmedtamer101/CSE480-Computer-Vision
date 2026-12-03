"""Verify published revision inputs and read archived TEST evidence without predicting."""

import argparse
import ast
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from milestone1_revision_common import (
    CHANGED, FEATURES, RESULTS, REVISION, ROOT, ROWS, SETS, digest, load_feature, official_rows,
    read_json, require_cached_labels, verified_lock,
)

sys.path.insert(0, str(ROOT / "src"))
from cse480.feature_combination import ALL_FEATURE_ORDER, HANDCRAFTED_ORDER

ARCHIVED = {
    "handcrafted_full": ("15.2174", "11.0112", "0.108777"),
    "handcrafted_mrmr": ("18.3424", "14.0093", "0.137858"),
    "vit_full": ("92.5272", "90.5151", "0.903743"),
    "vit_mrmr": ("90.3533", "89.7247", "0.895276"),
    "sift_bovw_full": ("12.2283", "10.0845", "0.091176"),
    "sift_bovw_mrmr": ("9.1033", "8.7490", "0.079204"),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def files_match(directory, hashes):
    for name, expected in hashes.items():
        check(digest(directory / name) == expected, f"Checksum mismatch: {directory / name}")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def archived_evidence(classes, lock):
    final = RESULTS / "final_test_evaluation"
    rows = read_rows(final / "final_val_vs_test.csv")
    methods = {row["method"] for row in rows}
    check(len(rows) == 6 and methods == set(ARCHIVED) == set(lock["methods"]), "Archived method set")
    supports = np.bincount(classes, minlength=37)
    for row in rows:
        key = row["method"]
        archived = read_json(final / f"{key}.json")
        settings = lock["methods"][key]
        check(all(str(archived[name]) == value for name, value in row.items()), f"CSV/JSON mismatch: {key}")
        check(all(archived[name] == settings[name] for name in ("feature_count", "K", "distance", "VAL_accuracy",
                  "VAL_macro_F1")), f"Archived configuration mismatch: {key}")
        display = (f"{100 * archived['VAL_accuracy']:.4f}", f"{100 * archived['TEST_accuracy']:.4f}",
                   f"{archived['TEST_macro_F1']:.6f}")
        check(display == ARCHIVED[key], f"Published score mismatch: {key}")
        confusion = np.load(final / f"confusion_matrix_{key}.npy", allow_pickle=False)
        check(confusion.shape == (37, 37) and np.issubdtype(confusion.dtype, np.integer)
              and np.all(confusion >= 0) and np.array_equal(confusion.sum(axis=1), supports), f"Confusion: {key}")
    figures = sorted(final.rglob("*.png"))
    for path in figures:
        with Image.open(path) as image:
            image.verify()
    return len(figures)


def inspect_features(ordered, feature_root):
    for key in (*sorted(CHANGED), "hog", "hog_pooled"):
        entries = read_json(feature_root / f"feature_dictionary_{key}.json")["features"]
        check([entry["index"] for entry in entries] == list(range(SETS[key])), f"Dictionary indices: {key}")
    for split, rows in ordered.items():
        folder = feature_root / "test_only" if split == "test" else feature_root
        manifest = read_rows(folder / f"{split}_row_manifest.csv")
        verified = [(str(i), image, str(label)) for i, (image, label) in enumerate(rows)]
        saved = [(r["matrix_row"], r["oxford_image_id"], r["class_id"]) for r in manifest]
        check(saved == verified, f"Image row manifest differs: {split}")
        require_cached_labels(folder / f"y_{split}.npy", np.asarray([label for _, label in rows]))
        parts = {key: load_feature((folder if key in CHANGED else FEATURES) / f"X_{split}_{key}.npy", split, SETS[key])
                 for key in SETS}
        for target, order in (("all_handcrafted", HANDCRAFTED_ORDER), ("all_features", ALL_FEATURE_ORDER)):
            offset = 0
            for key in order:
                width = SETS[key]
                check(np.array_equal(parts[target][:, offset:offset + width], parts[key]),
                      f"Feature block mismatch: {target} {split} {key}")
                offset += width
            check(offset == parts[target].shape[1], f"Unexpected feature width: {target}")
        lbp = parts["lbp"].reshape(ROWS[split], 17, 10)
        check(np.all(lbp >= 0) and np.allclose(lbp.sum(axis=-1), 1), f"LBP histograms: {split}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    args = parser.parse_args()
    lock = verified_lock()
    hashes = read_json(ROOT / "docs/milestone1_original_artifact_sha256.json")
    files_match(ROOT, hashes)
    ordered = official_rows(args.annotations, ("train", "val", "test"))
    figures = archived_evidence([label for _, label in ordered["test"]], lock)
    tree = ast.parse((ROOT / "scripts/final_test_evaluation.py").read_text(encoding="utf-8"))
    switch = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "FINAL_EVALUATION_ENABLED" for t in node.targets))
    check(ast.literal_eval(switch) is False, "Final TEST switch must be disabled")
    revision = FEATURES / REVISION
    trainval_manifest = revision / "feature_manifest.json"
    trainval = read_json(trainval_manifest)
    files_match(revision, trainval["files_sha256"])
    files_match(ROOT, trainval["source_sha256"])
    test = read_json(revision / "test_only/feature_manifest.json")
    files_match(revision / "test_only", test["files_sha256"])
    files_match(ROOT, test["source_sha256"])
    check(test["preprocessing_VAL_scores"] is None and set(test["timing"]) == {"test"}, "TEST cache scope")
    inspect_features(ordered, revision)
    for bundle in ("milestone1_knn_numeric_v2", REVISION):
        folder = RESULTS / bundle
        val = read_json(folder / "validation_lock.json")
        check(val["test_inputs_loaded"] is False and val["test_predictions_executed"] is False, "VAL scope")
        files_match(ROOT, val["input_sha256"])
        files_match(ROOT, val["source_sha256"])
        files_match(folder, val["result_sha256"])
        check(len(read_rows(folder / "one_nn_val.csv")) == 9
              and len(read_rows(folder / "knn_grid_val.csv")) == 72
              and len(read_rows(folder / "independent_mrmr_val.csv")) == 9, f"VAL table coverage: {bundle}")
    check(val["revision_feature_manifest_sha256"] == digest(trainval_manifest), "Feature lock mismatch")
    check(test["preprocessing_selected_on_VAL"] == trainval["preprocessing_selected_on_VAL"],
          "Frozen preprocessing differs in feature-only TEST bundle")
    print(f"Verified {len(hashes)} original files, 6 archived configurations, {figures} archived figures, "
          "37 breed IDs, 3 ordered splits, revised caches and both VAL locks. TEST execution disabled.")


if __name__ == "__main__":
    main()

"""Verify the package manifest, authoritative caches and saved-artifact notebook."""

import argparse
import csv
from pathlib import Path

import numpy as np

from milestone1_comprehensive_common import (
    FEATURE_OUT, FEATURES, ROOT, ROWS, SPLITS, VAL_OUT, WIDTHS, digest, read_json, verified_input,
)


MODEL = "models/sift_bovw_vocabulary_200_required_224_max200.joblib"
MODEL_SHA256 = "a0d1b88987cd9482f6eaa7f3b454ef58632515cdc01792bac7a01126051d4680"
VAL_LOCK_SHA256 = "3e504421dedeb1a4571f105ac2f1620d737ff9985391525df9656fd82f687689"
BLOCKS = {
    "all_handcrafted": ("color", "lbp", "glcm", "hog", "hog_pooled"),
    "all_features": ("color", "lbp", "glcm", "hog", "hog_pooled", "vit", "sift_bovw_200"),
}
DICTIONARY_ROOTS = {
    **dict.fromkeys(("glcm", *BLOCKS), FEATURE_OUT),
    **dict.fromkeys(("lbp", "hog", "hog_pooled"), FEATURES / "milestone1_revision_v2"),
}


def verify_packaged_files():
    paths = set()
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or name in paths or digest(path) != expected:
            raise ValueError(f"Invalid manifest path or checksum: {name}")
        paths.add(name)
    if MODEL not in paths or not paths:
        raise ValueError("Package manifest is missing required files")
    print(f"SHA-256 manifest passed for {len(paths)} packaged files")


def verify_authoritative_caches():
    if digest(VAL_OUT / "validation_lock.json") != VAL_LOCK_SHA256 or digest(ROOT / MODEL) != MODEL_SHA256:
        raise ValueError("SIFT-200 or VAL-lock checksum failure")
    lock = read_json(VAL_OUT / "validation_lock.json")
    dictionaries = {}
    for key, width in WIDTHS.items():
        directory = DICTIONARY_ROOTS.get(key, FEATURES)
        dictionary = read_json(directory / f"feature_dictionary_{key}.json")
        entries = dictionary["features"]
        assert dictionary["number_of_features"] == len(entries) == len({r["name"] for r in entries}) == width
        for index, entry in enumerate(entries):
            assert entry["index"] == index and (entry.get("method") or entry.get("source_method"))
            assert all(entry.get(field) for field in ("name", "how_computed", "preprocessing", "resolution"))
        dictionaries[key] = entries

    seen = set()
    for split in SPLITS:
        with (FEATURE_OUT / f"{split}_row_manifest.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [int(row["matrix_row"]) for row in rows] == list(range(ROWS[split]))
        names = {row["oxford_image_id"] for row in rows}
        assert len(names) == ROWS[split] and not seen.intersection(names)
        seen.update(names)
        labels = np.array([int(row["class_id"]) for row in rows], dtype=np.int64)
        assert set(labels) == set(range(37))
        matrices = {}
        for key in WIDTHS:
            matrices[key], hashes = verified_input(split, key, labels)
            protected = lock["test_input_sha256"] if split == "test" else lock["train_val_sha256"]
            assert all(protected[path] == checksum for path, checksum in hashes.items())
        for composite, keys in BLOCKS.items():
            offset = 0
            for key in keys:
                stop = offset + WIDTHS[key]
                np.testing.assert_array_equal(matrices[composite][:, offset:stop], matrices[key])
                for index, entry in enumerate(dictionaries[composite][offset:stop]):
                    original = dictionaries[key][index]
                    assert (entry["source_descriptor"], entry["source_feature_index"]) == (key, index)
                    assert entry["source_feature_name"] == original["name"]
                    for field in ("how_computed", "preprocessing", "resolution"):
                        assert entry[field] == original[field]
                offset = stop
            assert offset == WIDTHS[composite]
    print("27 authoritative matrices, ordered labels, dictionaries, composite blocks and SIFT-200 SHA-256 passed")


def run_demo():
    notebook = ROOT / "notebooks/CSE480_10_Milestone1_Cached_Demo.ipynb"
    namespace = {"__name__": "__main__"}
    count = 0
    for cell in read_json(notebook)["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            exec(compile(source, f"{notebook.name} cell {count + 1}", "exec"), namespace)
            count += 1
    print(f"Cached demo executed all {count} code cells")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="store_true", help="Verify the extracted ZIP's file manifest")
    parser.add_argument("--demo", action="store_true", help="Execute this team's saved-artifact demonstration")
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error("Run this command from the project root")
    if args.manifest:
        verify_packaged_files()
    verify_authoritative_caches()
    if args.demo:
        run_demo()

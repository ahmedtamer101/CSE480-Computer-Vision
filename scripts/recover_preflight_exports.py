"""Verify original Notebook 01/08/09 exports before copying them into CSE480.

Pass an extracted Drive download folder. Dry run is the default. The SIFT
dictionary can be recovered independently. The other exports are validated
together because their provenance records cross-reference each other.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from cse480.feature_combination import corrected_sift_dictionary
from cse480.final_evaluation import index_sha256, load_locked_config, sha256_file
from cse480.preprocessing_ablation import ablation_metadata


SPLITS = {"train": 2944, "val": 736, "test": 3669}
INDEX_FILES = {split: f"splits/{split}_indices.npy" for split in SPLITS}
DICTIONARY = "features/feature_dictionary_sift_bovw_200.json"
SIFT_TIMES = "features/sift_bovw_required_times.json"
SIFT_MODEL = "models/sift_bovw_vocabulary_200_required_224_max200_metadata.json"
SIFT_GRID = "results/knn_grid_sift_bovw_required_val.csv"
SIFT_SELECTION = "results/sift_bovw_required_selection.json"
ABLATION_GRID = "results/preprocessing_ablation_lbp_val.csv"
ABLATION_METADATA = "results/preprocessing_ablation_lbp_metadata.json"
ABLATION_TIMES = "features/lbp_preprocessing_ablation_times.json"
FIGURES = tuple(
    f"results/preprocessing_ablation_visualizations/preprocessing_{name}.png"
    for name in ("examples", "histograms", "val_accuracy", "results_table")
)
BUNDLE = (
    *INDEX_FILES.values(), SIFT_TIMES, SIFT_MODEL, SIFT_GRID, SIFT_SELECTION,
    ABLATION_GRID, ABLATION_METADATA, ABLATION_TIMES, *FIGURES,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames and set(reader.fieldnames) == set(columns)
                and len(reader.fieldnames) == len(columns), f"{path.name}: unexpected columns")
        rows = list(reader)
    require(all(None not in row and None not in row.values() for row in rows),
            f"{path.name}: malformed CSV row")
    return rows


def require_fields(actual, expected, description):
    for key, value in expected.items():
        require(actual.get(key) == value, f"{description}: mismatch in {key}")


def valid_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def nonnegative(value):
    return math.isfinite(float(value)) and float(value) >= 0


def scores(row):
    pair = (float(row["VAL_accuracy"]), float(row["VAL_macro_F1"]))
    require(all(0 <= value <= 1 for value in pair), "VAL metric outside [0, 1]")
    return pair


def match_scores(row, locked, description):
    require(all(math.isclose(a, b, rel_tol=0, abs_tol=5.1e-7)
                for a, b in zip(scores(row), scores(locked))),
            f"{description}: VAL metrics differ from the locked record")


def check_splits(files, train_hash):
    arrays = {}
    for split, rows in SPLITS.items():
        indices = np.load(files[INDEX_FILES[split]], allow_pickle=False)
        require(indices.shape == (rows,) and np.issubdtype(indices.dtype, np.integer),
                f"{split}: expected {rows} integer split indices")
        limit = rows if split == "test" else 3680
        require(np.all((indices >= 0) & (indices < limit)) and len(np.unique(indices)) == rows,
                f"{split}: duplicate or out-of-range split indices")
        arrays[split] = indices
    require(not np.intersect1d(arrays["train"], arrays["val"]).size, "TRAIN/VAL split overlap")
    require(np.array_equal(arrays["test"], np.arange(SPLITS["test"])),
            "TEST index order differs from Notebook 01")
    hashes = {split: index_sha256(indices) for split, indices in arrays.items()}
    require(hashes["train"] == train_hash, "TRAIN index checksum differs from locked ViT metadata")
    return hashes


def check_sift(files, hashes, lock):
    model = read_json(files[SIFT_MODEL])
    require_fields(model, {
        "workflow": "required_100_200_500_comparison", "vocabulary_size": 200,
        "input_resolution": [224, 224], "maximum_descriptors_per_image": 200,
        "sift_descriptor_size": 128, "fit_split": "TRAIN only",
        "vocabulary_algorithm": "MiniBatchKMeans", "random_state": 42,
        "histogram_normalization": "L1", "maximum_sampled_train_descriptors": 100000,
        "train_images": SPLITS["train"], "train_index_sha256": hashes["train"],
        "preprocessing": "RGB to uint8 grayscale; OpenCV INTER_AREA resize to 224x224",
    }, SIFT_MODEL)
    sample = model["sample_sha256"]
    require(valid_sha256(sample) and 500 <= model["sampled_train_descriptors"] <= 100000,
            f"{SIFT_MODEL}: invalid descriptor sample provenance")
    require(nonnegative(model["training_seconds"]), f"{SIFT_MODEL}: invalid training time")

    timings = read_json(files[SIFT_TIMES])
    for size in (100, 200, 500):
        size_timings = timings[str(size)]
        required_splits = {"train", "val", "test"} if size == 200 else {"train", "val"}
        require(required_splits <= set(size_timings) <= set(SPLITS),
                f"{SIFT_TIMES}: missing or unexpected split for vocabulary {size}")
        for split, timing in size_timings.items():
            require_fields(timing, {
                "images": SPLITS[split], "vocabulary_size": size, "sample_sha256": sample,
                "split_index_sha256": hashes[split],
            }, f"{SIFT_TIMES} {size}/{split}")
            require(all(nonnegative(timing[key]) for key in
                        ("total_encoding_seconds", "mean_seconds_per_image")),
                    f"{SIFT_TIMES} {size}/{split}: invalid encoding time")

    rows = read_csv(files[SIFT_GRID], (
        "feature_set", "vocabulary_size", "K", "distance", "VAL_accuracy", "VAL_macro_F1",
    ))
    expected = {(str(size), distance, str(k)) for size in (100, 200, 500)
                for distance in ("cosine", "euclidean") for k in (3, 5, 9, 15)}
    actual = {(row["vocabulary_size"], row["distance"], row["K"]) for row in rows}
    require(len(rows) == 24 and actual == expected
            and all(row["feature_set"] == "sift_bovw_required" for row in rows),
            f"{SIFT_GRID}: unexpected set of grid rows")
    winner = max(rows, key=scores)
    fixed = lock["methods"]["sift_bovw_full"]
    require_fields(winner, {"vocabulary_size": "200", "distance": fixed["distance"],
                            "K": str(fixed["K"])}, SIFT_GRID)
    match_scores(winner, fixed, SIFT_GRID)
    selection = read_json(files[SIFT_SELECTION])
    require_fields(selection, {
        "vocabulary_size": 200, "distance": fixed["distance"], "K": fixed["K"],
        "selection_split": "VAL only", "primary_criterion": "VAL accuracy",
        "tie_breaker": "VAL macro-F1", "test_metrics_calculated": False,
    }, SIFT_SELECTION)
    require(scores(selection) == scores(winner), f"{SIFT_SELECTION}: grid winner metrics differ")


def check_ablation(files, hashes, lock):
    meta = read_json(files[ABLATION_METADATA])
    core = ablation_metadata()
    core["split_sha256"] = {split: hashes[split] for split in ("train", "val")}
    modules = meta["module_sha256"]
    expected_modules = {"preprocessing.py", "lbp.py", "knn.py", "preprocessing_ablation.py"}
    require(set(modules) == expected_modules and all(map(valid_sha256, modules.values())),
            f"{ABLATION_METADATA}: invalid notebook module fingerprints")
    for name, expected in modules.items():
        local = (PROJECT / "src/cse480" / name).read_bytes()
        lf = local.replace(b"\r\n", b"\n")
        variants = (local, lf, lf.replace(b"\n", b"\r\n"))
        require(expected in {hashlib.sha256(data).hexdigest() for data in variants},
                f"{ABLATION_METADATA}: {name} differs from notebook module fingerprint")
    for key in ("opencv_version", "numpy_version", "scikit_learn_version"):
        require(isinstance(meta[key], str) and meta[key].strip(), f"{ABLATION_METADATA}: missing {key}")
        core[key] = meta[key]
    core["module_sha256"] = modules
    require_fields(meta, core, ABLATION_METADATA)
    signature = hashlib.sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()
    fixed = lock["separate_preprocessing_ablation_result"]
    baseline = fixed["baseline_VAL_accuracy"]
    require_fields(meta, {
        "experiment_signature": signature, "test_loaded_or_evaluated": False,
        "previous_baseline_accuracy": baseline, "new_baseline_accuracy": baseline,
    }, ABLATION_METADATA)
    for split in ("train", "val"):
        require_fields(meta["baseline_matrix_checks"][split], {
            "exact_matrix_match": True, "maximum_absolute_difference": 0,
        }, f"{ABLATION_METADATA} baseline {split}")

    rows = read_csv(files[ABLATION_GRID], (
        "configuration_key", "configuration", "processing_order", "feature_count",
        "classifier", "VAL_accuracy", "VAL_macro_F1",
        "average_extraction_seconds_per_image", "experiment_signature",
    ))
    configs = {item["key"]: item for item in core["configurations"]}
    require(len(rows) == len(configs) and {row["configuration_key"] for row in rows} == set(configs),
            f"{ABLATION_GRID}: expected each of the nine configurations exactly once")
    timings = read_json(files[ABLATION_TIMES])
    require(set(timings) == set(configs), f"{ABLATION_TIMES}: configuration mismatch")
    for row in rows:
        key = row["configuration_key"]
        config = configs[key]
        require_fields(row, {"configuration": config["display_name"],
                             "processing_order": config["processing_order"],
                             "feature_count": "170", "classifier": "1-NN Euclidean",
                             "experiment_signature": signature}, f"{ABLATION_GRID} {key}")
        require(set(timings[key]) == {"train", "val"}, f"{ABLATION_TIMES} {key}: split mismatch")
        total = 0
        for split, timing in timings[key].items():
            require_fields(timing, {"images": SPLITS[split], "split_index_sha256": hashes[split],
                                    "experiment_signature": signature,
                                    "processing_order": config["processing_order"]},
                           f"{ABLATION_TIMES} {key}/{split}")
            require(all(nonnegative(timing[field]) for field in
                        ("total_extraction_seconds", "mean_seconds_per_image")),
                    f"{ABLATION_TIMES} {key}/{split}: invalid extraction time")
            total += float(timing["total_extraction_seconds"])
        require(math.isclose(float(row["average_extraction_seconds_per_image"]),
                             total / 3680, rel_tol=0, abs_tol=5.1e-10),
                f"{ABLATION_GRID} {key}: extraction time differs from timing export")
        if key == "baseline_128":
            require(scores(row)[0] == baseline, f"{ABLATION_GRID}: baseline accuracy mismatch")
    best = max(rows, key=scores)
    # The lock uses title case for the notebook's display label.
    require(best["configuration"].casefold() == fixed["configuration"].casefold(),
            f"{ABLATION_GRID}: winner mismatch")
    match_scores(best, fixed, ABLATION_GRID)
    require(meta["best_configuration"]["configuration_key"] == best["configuration_key"]
            and scores(meta["best_configuration"]) == scores(best),
            f"{ABLATION_METADATA}: grid winner mismatch")


def check_figures(files):
    from PIL import Image

    require(len({sha256_file(files[relative]) for relative in FIGURES}) == len(FIGURES),
            "The four preprocessing figures must be distinct")
    for relative in FIGURES:
        with Image.open(files[relative]) as figure:
            require(figure.format == "PNG" and min(figure.size) > 0, f"{relative}: invalid PNG")
            figure.verify()
        with Image.open(files[relative]) as figure:
            figure.load()


def candidate_paths(source, relative):
    destination = PROJECT / relative
    require(destination.resolve() == destination, f"Unsafe destination: {destination}")
    candidates = [path for path in source.rglob(destination.name)
                  if path.is_file() and path.resolve().is_relative_to(source)]
    if destination.is_file():
        candidates.insert(0, destination)
    hashes = {sha256_file(path) for path in candidates}
    require(len(hashes) <= 1, f"Conflicting copies for {relative}: {candidates}")
    return (candidates[0], hashes.pop()) if candidates else None


def restore(verified, apply):
    for relative, (source, digest) in verified.items():
        destination = PROJECT / relative
        if destination.is_file():
            require(sha256_file(destination) == digest, f"Destination changed during verification: {destination}")
            print(f"Already present: {relative} SHA-256 {digest}")
            continue
        data = source.read_bytes()
        require(hashlib.sha256(data).hexdigest() == digest, f"Source changed during verification: {source}")
        if apply:
            destination.parent.mkdir(parents=True, exist_ok=True)
            created = False
            try:
                with destination.open("xb") as stream:
                    created = True
                    stream.write(data)
            except BaseException:
                if created:
                    destination.unlink()
                raise
        print(f"{'Restored' if apply else 'Verified'}: {relative} SHA-256 {digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-dir", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Copy verified files to missing destinations")
    args = parser.parse_args()
    source = args.download_dir.resolve(strict=True)
    require(source.is_dir(), "Download path must be an extracted folder")

    dictionary = candidate_paths(source, DICTIONARY)
    if dictionary:
        require(read_json(dictionary[0]) == corrected_sift_dictionary(),
                f"{DICTIONARY}: differs from the exact Notebook 08 dictionary schema and contents")
        restore({DICTIONARY: dictionary}, args.apply)
    found = {relative: candidate_paths(source, relative) for relative in BUNDLE}
    missing = [relative for relative, match in found.items() if match is None]
    if dictionary is None:
        missing.insert(0, DICTIONARY)
    if missing:
        print("Still needed from My Drive/CSE480:")
        for relative in missing:
            print(f"  {relative}")
        return 2

    lock = load_locked_config(PROJECT / "results/final_locked_configurations.json")
    vit_path = "features/vit_model_metadata.json"
    require(sha256_file(PROJECT / vit_path) == lock["source_sha256"][vit_path],
            "ViT metadata differs from the locked checksum")
    files = {relative: match[0] for relative, match in found.items()}
    hashes = check_splits(files, read_json(PROJECT / vit_path)["train_index_sha256"])
    check_sift(files, hashes, lock)
    check_ablation(files, hashes, lock)
    check_figures(files)
    restore(found, args.apply)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"Recovery stopped: {error}") from None

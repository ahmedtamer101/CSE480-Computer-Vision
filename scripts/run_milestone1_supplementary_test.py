"""Validate the sealed comprehensive manifest, or execute it after explicit approval."""

import argparse
from importlib.metadata import version
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from milestone1_comprehensive_common import (
    FEATURE_OUT, ORIGINAL_FILES, ROOT, RANKED, ROWS, SPLITS, TEST_OUT, VAL_OUT, WIDTHS,
    check_hashes, digest, label_vectors, paths_for, read_json, verified_input, v2_val_lock,
)
from milestone1_revision_common import LOCK_SHA256, official_rows, verified_lock, write_json
from run_milestone1_comprehensive_val import CLASSIFIER, SCALING, TIES
from run_milestone1_val_v2 import BATCH, K_GRID, K_MRMR, fit_features, peak_resident_bytes, read_csv, write_csv
from cse480.feature_selection import mrmr_metadata, validate_ranking
from cse480.final_evaluation import _macro_f1, _save_confusion_png, confusion_matrix_fixed
from cse480.knn_v2 import Neighbors

CONFIRMATION = "I_AUTHORIZE_CSE480_SUPPLEMENTARY_TEST_V3"
IN_PROGRESS = TEST_OUT.with_name(TEST_OUT.name + "_in_progress")


def authorize(execute, specified_sha, confirmation, actual_sha):
    if execute and (not specified_sha or confirmation != CONFIRMATION):
        raise PermissionError("Stage B requires --execute, the published --lock-sha256 and the explicit confirmation")
    if specified_sha and specified_sha.lower() != actual_sha:
        raise ValueError("Manifest SHA-256 does not match the provided digest")
    if not execute and confirmation:
        raise ValueError("Confirmation is only accepted with --execute")


def exact_winner(grid):
    return max(grid, key=lambda row: (float(row["VAL_accuracy"]), float(row["VAL_macro_F1"])))


def expected_cases(lock):
    one = read_csv(VAL_OUT / "one_nn_val.csv")
    grid = read_csv(VAL_OUT / "knn_grid_val.csv")
    mrmr = read_csv(VAL_OUT / "mrmr_val.csv")
    rankings = read_json(VAL_OUT / "rankings.json")
    if len(one) != 9 or len(grid) != 72 or len(mrmr) != 12 or set(rankings) != set(RANKED):
        raise ValueError("The VAL tables do not cover the locked experiment roster")
    expected = {}
    for key, width in WIDTHS.items():
        base = [row for row in one if row["feature_key"] == key]
        settings = [row for row in grid if row["feature_key"] == key]
        if len(base) != 1 or {(row["distance"], int(row["K"])) for row in settings} != {
            (d, k) for d in ("euclidean", "cosine") for k in K_GRID
        } or len(settings) != 8:
            raise ValueError(f"Wrong grid setup for {key}")
        winner = exact_winner(settings)
        selected_k, selected_distance = int(winner["K"]), winner["distance"]
        rows = [("1nn", 1, "euclidean", [], base[0]), ("knn", selected_k, selected_distance, [], winner)]
        if key in RANKED:
            ranking = rankings[key]
            indices = validate_ranking(ranking["indices"], width, 100).tolist()
            sweep = [row for row in mrmr if row["feature_key"] == key]
            if ([int(row["selected_features"]) for row in sweep] != list(K_MRMR)
                    or ranking["fit_split"] != "TRAIN only" or ranking["feature_count"] != width
                    or ranking["settings"] != mrmr_metadata()
                    or int(exact_winner(sweep)["selected_features"]) != ranking["best_k_on_VAL"]):
                raise ValueError(f"mRMR provenance or subset size mismatch for {key}")
            if "source" in ranking:
                check_hashes(ROOT, {ranking["source"]: ranking["source_sha256"]})
            for k, row in zip(K_MRMR, sweep, strict=True):
                if ([record["index"] for record in ranking["subsets"][str(k)]] != indices[:k]
                        or (int(row["K"]), row["distance"]) != (selected_k, selected_distance)):
                    raise ValueError(f"mRMR prefix or KNN setting mismatch for {key}/{k}")
                rows.append((f"mrmr_{k}", selected_k, selected_distance, indices[:k], row))
        paths = {split: [p.relative_to(ROOT).as_posix() for p in paths_for(split, key)] for split in SPLITS}
        for variant, neighbors, distance, columns, val in rows:
            name = f"{key}__{variant}"
            expected[name] = {"case_id": name, "feature_key": key, "variant": variant,
                              "feature_count": len(columns) or width, "K": neighbors, "distance": distance,
                              "columns": columns, "paths": paths, "VAL_accuracy": float(val["VAL_accuracy"]),
                              "VAL_macro_F1": float(val["VAL_macro_F1"]), "VAL_prediction_s": float(val["prediction_s"]),
                              "archived_test_reused": False}
    sealed = {case["case_id"]: case for case in lock["cases"]}
    if len(lock["cases"]) != 30 or sealed != expected:
        raise ValueError("Manifest differs from the exact TRAIN/VAL-defined experiment roster")


def preflight(annotations, lock):
    if TEST_OUT.exists() or IN_PROGRESS.exists():
        raise FileExistsError("Supplementary outputs or a prior execution reservation already exist")
    if (lock["schema"] != 1 or lock["archived_lock_sha256"] != LOCK_SHA256 or lock["widths"] != WIDTHS
            or lock["shape_rows"] != ROWS or lock["classifier"] != CLASSIFIER or lock["batch"] != BATCH
            or lock["scaling"] != SCALING or lock["tie_breaking"] != TIES or lock["vote"] != "uniform"
            or lock["blas_threads"] != 1 or lock["class_ids"] != list(range(37))
            or lock["expected_new_test_predictions"] != 30 or lock["archived_test_reused"] != 0
            or lock["test_predictions_executed"] is not False):
        raise ValueError("Unexpected supplementary protocol or scope")
    installed = {"numpy": np.__version__, "scikit-learn": version("scikit-learn"),
                 "mrmr-selection": version("mrmr-selection"), "python": platform.python_version()}
    if lock["software"] != installed:
        raise ValueError("The evaluation environment does not match the VAL lock")
    original = verified_lock()
    if lock["class_names"] != original["class_names"] or lock["annotation_sha256"] != digest(annotations):
        raise ValueError("Annotation archive or breed order mismatch")
    check_hashes(ROOT, read_json(ORIGINAL_FILES))
    for field in ("source_sha256", "split_sha256", "train_val_sha256", "test_input_sha256"):
        check_hashes(ROOT, lock[field])
    check_hashes(VAL_OUT, lock["VAL_evidence_sha256"])
    v2_val_lock()
    current = FEATURE_OUT / "feature_manifest.json"
    if digest(current) != lock["feature_manifest_sha256"]:
        raise ValueError("Versioned feature manifest checksum mismatch")
    feature_manifest = read_json(current)
    check_hashes(FEATURE_OUT, feature_manifest["files_sha256"])
    check_hashes(ROOT, feature_manifest["source_code_sha256"])
    check_hashes(ROOT, feature_manifest["source_input_sha256"])

    expected_cases(lock)
    ordered = official_rows(annotations, SPLITS)
    labels = label_vectors(ordered)
    for split, rows in ordered.items():
        records = read_csv(FEATURE_OUT / f"{split}_row_manifest.csv")
        found = [(int(row["matrix_row"]), row["oxford_image_id"], int(row["class_id"])) for row in records]
        if found != [(i, image, label) for i, (image, label) in enumerate(rows)]:
            raise ValueError(f"Versioned row metadata mismatch for {split}")
        for key in WIDTHS:
            _, actual = verified_input(split, key, labels[split])
            locked = lock["test_input_sha256" if split == "test" else "train_val_sha256"]
            if any(locked.get(name) != sha for name, sha in actual.items()):
                raise ValueError(f"Unlocked feature or label input for {key}/{split}")
    return labels


def run_case(case, labels):
    key = case["feature_key"]
    x_train, _ = verified_input("train", key, labels["train"])
    x_test, _ = verified_input("test", key, labels["test"])
    columns = case["columns"]
    if columns:
        x_train, x_test = x_train[:, columns], x_test[:, columns]
    train, test, scaling_s = fit_features(x_train, x_test)
    start = perf_counter()
    neighbors = Neighbors(train, labels["train"], case["distance"])
    ready = perf_counter()
    predictions = np.concatenate([neighbors.predict(test[i:i+BATCH], case["K"]) for i in range(0, len(test), BATCH)])
    prediction_s = perf_counter() - ready
    matrix = confusion_matrix_fixed(labels["test"], predictions, list(range(37)))
    row = {name: case[name] for name in ("case_id", "feature_key", "variant", "feature_count", "K", "distance",
                                         "VAL_accuracy", "VAL_macro_F1", "VAL_prediction_s")}
    return {**row, "TEST_accuracy": float(matrix.trace() / matrix.sum()), "TEST_macro_F1": _macro_f1(matrix),
            "scaling_s": scaling_s, "neighbor_setup_s": ready - start, "TEST_prediction_s": prediction_s,
            "TEST_prediction_s_per_image": prediction_s / len(test)}, matrix


def execute_stage_b(lock, labels, lock_sha):
    import matplotlib

    matplotlib.use("Agg")
    IN_PROGRESS.mkdir()
    (IN_PROGRESS / "cases").mkdir()
    (IN_PROGRESS / "confusion").mkdir()
    write_json(IN_PROGRESS / "execution_manifest.json", {"lock_sha256": lock_sha, "cases": lock["cases"]})
    results = []
    with threadpool_limits(limits=lock["blas_threads"], user_api="blas"):
        for case in lock["cases"]:
            name = case["case_id"]
            write_json(IN_PROGRESS / "cases" / f"{name}.started.json", {"case_id": name})
            row, confusion = run_case(case, labels)
            np.save(IN_PROGRESS / "confusion" / f"{name}.npy", confusion, allow_pickle=False)
            write_json(IN_PROGRESS / "cases" / f"{name}.json", row)
            _save_confusion_png(IN_PROGRESS / "confusion" / f"{name}.png", confusion, lock["class_names"],
                                name.replace("__", " · "))
            results.append(row)
            print(f"Saved supplementary case {len(results)}/{len(lock['cases'])}: {name}", flush=True)
    write_csv(IN_PROGRESS / "val_vs_test.csv", results)
    write_csv(IN_PROGRESS / "table_1_2_full_test.csv", [r for r in results if r["variant"] in {"1nn", "knn"}])
    write_csv(IN_PROGRESS / "table_1_3_selected_knn_test.csv", [r for r in results if r["variant"] == "knn"])
    write_csv(IN_PROGRESS / "table_1_4_mrmr_test.csv", [r for r in results if r["variant"].startswith("mrmr_")])
    write_json(IN_PROGRESS / "reproducibility.json", {
        "lock_sha256": lock_sha, "count": len(results), "heldout_history": lock["protocol"],
        "fit_split": "TRAIN only", "hypers_selected_on": "VAL only", "class_names": lock["class_names"],
        "software": lock["software"], "platform": platform.platform(), "processor": platform.processor(),
        "peak_process_resident_bytes": peak_resident_bytes(),
        "prediction_timing_scope": "NumPy neighbor search and voting on scaled vectors; excludes fit and setup",
        "files_sha256": {p.relative_to(IN_PROGRESS).as_posix(): digest(p) for p in IN_PROGRESS.rglob("*") if p.is_file()},
    })
    IN_PROGRESS.rename(TEST_OUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--lock-sha256")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm")
    args = parser.parse_args()
    path = VAL_OUT / "validation_lock.json"
    sha = digest(path)
    authorize(args.execute, args.lock_sha256, args.confirm, sha)
    lock = read_json(path)
    labels = preflight(args.annotations, lock)
    if digest(path) != sha:
        raise ValueError("Manifest changed during preflight")
    if args.execute:
        execute_stage_b(lock, labels, sha)
        print(f"Saved {TEST_OUT}")
    else:
        print(f"Supplementary preflight passed: {len(lock['cases'])} locked cases, no TEST predictions.")
        print(f"VAL lock SHA-256: {sha}")


if __name__ == "__main__":
    main()

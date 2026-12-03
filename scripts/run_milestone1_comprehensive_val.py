"""Seal the comprehensive Milestone 1 experiment manifest using TRAIN/VAL only."""

import argparse
from importlib.metadata import version
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from milestone1_comprehensive_common import (
    FEATURES, FEATURE_OUT, ORIGINAL_FILES, RANKED, REBUILT, RESULTS, REVISION, ROOT, SPLITS, TEST_OUT, VAL_OUT,
    WIDTHS, check_hashes, digest, label_vectors, paths_for, read_json, source_hashes, verified_input, v2_val_lock,
)
from milestone1_revision_common import LOCK_SHA256, official_rows, verified_lock, write_json
from run_milestone1_val_v2 import (
    BATCH, K_GRID, K_MRMR, archived_ranking, best_grid, evaluate, fit_features, peak_resident_bytes,
    read_csv, saved_original_mrmr, write_csv,
)
from cse480.feature_selection import mrmr_metadata, select_mrmr_ranking, validate_ranking
from cse480.knn_v2 import Neighbors

CLASSIFIER = "cse480.knn_v2.Neighbors"
SCALING = "TRAIN mean and standard deviation, fit after slicing ranked features"
TIES = "Exact distance ties use TRAIN row order; class vote ties use nearest member"
NOT_SCORED = "Pending explicit Stage B authorization"
MEASUREMENT_V2 = f"{REVISION} measured on the same verified matrices and classifier"
MEASUREMENT_V3 = "measured in comprehensive Stage A"


def ranking_map(key, indices):
    folder = FEATURE_OUT if key in REBUILT else FEATURES
    dictionary = read_json(folder / f"feature_dictionary_{key}.json")["features"]
    entries = []
    for rank, i in enumerate(indices, start=1):
        entry = dictionary[i]
        if entry["index"] != i:
            raise ValueError(f"Feature dictionary indexing mismatch for {key}")
        entries.append({"rank": rank, "index": int(i), "name": entry["name"],
                        "source_descriptor": entry.get("source_descriptor", key),
                        "source_index": entry.get("source_feature_index", int(i))})
    return entries


def worker(args):
    key = args.worker
    ordered = official_rows(args.annotations, ("train", "val"))
    labels = label_vectors(ordered)
    a, b = [verified_input(split, key, labels[split]) for split in ("train", "val")]
    raw_train, raw_val = a[0], b[0]
    with threadpool_limits(limits=1, user_api="blas"):
        train, val, scaling_s = fit_features(raw_train, raw_val)
        base = {"feature_key": key, "feature_count": WIDTHS[key]}
        grid = []
        one = None
        for distance in ("euclidean", "cosine"):
            setup = perf_counter()
            classifier = Neighbors(train, labels["train"], distance)
            setup_s = perf_counter() - setup
            if distance == "euclidean":
                one = {**base, "scaling_s": scaling_s, **evaluate(classifier, val, labels["val"], 1)}
            for k in K_GRID:
                grid.append({**base, "K": k, "distance": distance, "neighbor_setup_s": setup_s,
                             **evaluate(classifier, val, labels["val"], k)})
        winner = best_grid(grid)
        selection = None
        sweeps = []
        if key in RANKED:
            indices, selection_s = select_mrmr_ranking(raw_train, labels["train"], n_jobs=1, show_progress=False)
            k_neighbors, distance = winner["K"], winner["distance"]
            for k in K_MRMR:
                prefix = indices[:k]
                train, val, elapsed = fit_features(raw_train[:, prefix], raw_val[:, prefix])
                classifier = Neighbors(train, labels["train"], distance)
                sweeps.append({"feature_key": key, "selected_features": k, "K": k_neighbors, "distance": distance,
                               "scaling_s": elapsed, "new_shared_train_ranking_s": selection_s,
                               **evaluate(classifier, val, labels["val"], k_neighbors)})
            selection = {"indices": indices.tolist(), "fit_split": "TRAIN only", "settings": mrmr_metadata(),
                         "ranking_seconds": selection_s, "status": "computed on comprehensive TRAIN matrix"}
    write_json(args.worker_output, {"one": one, "grid": grid, "mrmr": sweeps, "ranking": selection,
                                   "peak": peak_resident_bytes(), "input_sha256": {**a[1], **b[1]}})
    print(f"{key}: 1-NN {one['VAL_accuracy']:.4%}; KNN {winner['VAL_accuracy']:.4%}", flush=True)


def verified_prior_rows(key, folder, labels, original, old_lock):
    inputs = {}
    for split in ("train", "val"):
        _, hashes = verified_input(split, key, labels[split])
        check_hashes(ROOT, hashes)
        if any(old_lock["input_sha256"].get(name) != sha for name, sha in hashes.items()):
            raise ValueError(f"Unchanged VAL input differs for {key}/{split}")
        inputs.update(hashes)
    result = {}
    for name, table in (("one", "one_nn_val.csv"), ("grid", "knn_grid_val.csv"),
                        ("mrmr", "independent_mrmr_val.csv")):
        rows = [row for row in read_csv(folder / table) if row["feature_key"] == key]
        for row in rows:
            for field, value in row.items():
                if field not in {"feature_key", "distance"}:
                    row[field] = (float(value) if field not in {"feature_count", "K", "selected_features"} else int(value)) if value else None
        result[name] = rows[0] if name == "one" else rows
    result["ranking"] = None
    if key in RANKED:
        previous = read_json(folder / "independent_rankings.json")[key]
        family = {"vit": "vit", "sift_bovw_200": "sift_bovw"}[key]
        path, indices = archived_ranking(original, family)
        metadata = read_json(RESULTS / "mrmr_independent_metadata.json")
        for field, expected in mrmr_metadata().items():
            if field in metadata and metadata[field] != expected:
                raise ValueError(f"Archived mRMR parameter mismatch: {field}")
        if (previous["indices"] != indices.tolist() or previous["new_selection"]
                or previous["archived_ranking_sha256"] != digest(path)):
            raise ValueError(f"Changed reused ranking for {key}")
        result["ranking"] = {"indices": indices.tolist(), "fit_split": "TRAIN only", "settings": mrmr_metadata(),
                             "ranking_seconds": metadata["methods"][family]["feature_selection_seconds"],
                             "status": "reused authentic original TRAIN ranking", "source_sha256": digest(path),
                             "source": path.relative_to(ROOT).as_posix()}
    peaks = read_csv(folder / "cost_memory.csv")
    result["peak"] = int(next(row["peak_process_resident_bytes"] for row in peaks if row["feature_key"] == key))
    result["input_sha256"] = inputs
    return result


def cases_from_runs(runs):
    cases, rankings = [], {}
    required_grid = [(distance, k) for distance in ("euclidean", "cosine") for k in K_GRID]
    for key, run in runs.items():
        if [(row["distance"], row["K"]) for row in run["grid"]] != required_grid:
            raise ValueError(f"Incomplete or reordered VAL grid for {key}")
        winner = best_grid(run["grid"])
        measurements = [("1nn", 1, "euclidean", [], run["one"]),
                        ("knn", winner["K"], winner["distance"], [], winner)]
        if key in RANKED:
            ranking = run["ranking"]
            indices = validate_ranking(ranking["indices"], WIDTHS[key], 100).tolist()
            mapping = ranking_map(key, indices)
            if [row["selected_features"] for row in run["mrmr"]] != list(K_MRMR):
                raise ValueError(f"Incomplete mRMR sweep for {key}")
            ranking.update(feature_count=WIDTHS[key], subsets={str(k): mapping[:k] for k in K_MRMR},
                           best_k_on_VAL=best_grid(run["mrmr"])["selected_features"])
            rankings[key] = ranking
            for row in run["mrmr"]:
                k = row["selected_features"]
                if (row["K"], row["distance"]) != (winner["K"], winner["distance"]):
                    raise ValueError(f"mRMR must use the full-set winning K/distance: {key}")
                measurements.append((f"mrmr_{k}", row["K"], row["distance"], indices[:k], row))
        for variant, neighbors, distance, columns, val in measurements:
            paths = {s: [p.relative_to(ROOT).as_posix() for p in paths_for(s, key)] for s in SPLITS}
            cases.append({"case_id": f"{key}__{variant}", "feature_key": key, "variant": variant,
                          "feature_count": len(columns) or WIDTHS[key], "K": neighbors, "distance": distance,
                          "columns": columns, "paths": paths, "VAL_accuracy": val["VAL_accuracy"],
                          "VAL_macro_F1": val["VAL_macro_F1"], "VAL_prediction_s": val["prediction_s"],
                          "archived_test_reused": False})
    return cases, rankings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--worker", choices=sorted(REBUILT), help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    if VAL_OUT.exists() or TEST_OUT.exists():
        raise FileExistsError("Existing comprehensive VAL or supplementary TEST result")
    check_hashes(ROOT, read_json(ORIGINAL_FILES))
    original = verified_lock()
    saved_original_mrmr(original)
    old_lock = v2_val_lock()
    feature_manifest = FEATURE_OUT / "feature_manifest.json"
    current = read_json(feature_manifest)
    for field in ("source_code_sha256", "split_files_sha256", "source_input_sha256"):
        check_hashes(ROOT, current[field])
    labels = label_vectors(official_rows(args.annotations, ("train", "val")))
    prior_folder = RESULTS / REVISION

    with tempfile.TemporaryDirectory(dir=RESULTS, prefix=".milestone1_val_v3_") as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        runs = {}
        for key in WIDTHS:
            if key not in REBUILT:
                runs[key] = verified_prior_rows(key, prior_folder, labels, original, old_lock)
                print(f"{key}: reused verified VAL measurements", flush=True)
                continue
            path = Path(temp) / f"{key}.json"
            command = [sys.executable, "-B", __file__, "--annotations", str(args.annotations),
                       "--worker", key, "--worker-output", str(path)]
            subprocess.run(command, check=True)
            runs[key] = read_json(path)

        cases, rankings = cases_from_runs(runs)
        if len(cases) != 30 or len(rankings) != 4:
            raise ValueError("Incomplete comprehensive experiment manifest")
        time_coverage = lambda key: MEASUREMENT_V3 if key in REBUILT else MEASUREMENT_V2
        write_csv(stage / "one_nn_val.csv", [{**run["one"], "measurement_source": time_coverage(key)}
                                             for key, run in runs.items()])
        write_csv(stage / "knn_grid_val.csv", [{**row, "measurement_source": time_coverage(key)}
                                                for key, run in runs.items() for row in run["grid"]])
        write_csv(stage / "mrmr_val.csv", [{**row, "measurement_source": time_coverage(key),
                                          "shared_train_ranking_s": rankings[key]["ranking_seconds"]}
                                         for key, run in runs.items() for row in run["mrmr"]])
        write_csv(stage / "cost_memory.csv", [{"feature_key": key, "peak_process_resident_bytes": run["peak"],
                                              "measurement_source": time_coverage(key)} for key, run in runs.items()])
        write_json(stage / "rankings.json", rankings)
        write_csv(stage / "expected_test_cases.csv", [
            {key: value for key, value in case.items() if key not in {"paths", "columns"}}
            for case in cases])
        train_val_hashes = {name: sha for run in runs.values() for name, sha in run["input_sha256"].items()}
        test_hashes = {path.relative_to(ROOT).as_posix(): source_hashes(path)
                       for key in WIDTHS for path in paths_for("test", key)}
        sources = (
            "src/cse480/knn.py", "src/cse480/knn_v2.py", "src/cse480/glcm_v3.py", "src/cse480/lbp_v2.py",
            "src/cse480/feature_selection.py", "src/cse480/final_evaluation.py",
            "scripts/milestone1_comprehensive_common.py", "scripts/run_milestone1_val_v2.py",
            "scripts/run_milestone1_comprehensive_val.py", "scripts/run_milestone1_supplementary_test.py",
        )
        write_json(stage / "validation_lock.json", {
            "schema": 1, "protocol": "comprehensive supplementary assignment evaluation; TEST previously exposed",
            "test_predictions_executed": False, "expected_new_test_predictions": len(cases), "archived_test_reused": 0,
            "archived_test_exclusion": "The original six used the historical cse480.knn search, not the corrected Neighbors engine. The original handcrafted width was also different.",
            "archived_lock_sha256": LOCK_SHA256, "classifier": CLASSIFIER, "batch": BATCH, "blas_threads": 1,
            "scaling": SCALING, "tie_breaking": TIES, "vote": "uniform", "selection": "VAL accuracy, then macro-F1, then stable grid order",
            "class_ids": list(range(37)), "class_names": original["class_names"], "shape_rows": current["split_rows"],
            "annotation_sha256": digest(args.annotations), "split_sha256": current["split_files_sha256"],
            "feature_manifest_sha256": digest(feature_manifest), "widths": WIDTHS,
            "software": {"numpy": np.__version__, "scikit-learn": version("scikit-learn"),
                         "mrmr-selection": version("mrmr-selection"), "python": platform.python_version()},
            "source_sha256": {name: digest(ROOT / name) for name in sources},
            "train_val_sha256": train_val_hashes, "test_input_sha256": test_hashes,
            "VAL_evidence_sha256": {p.name: digest(p) for p in stage.iterdir()}, "cases": cases,
        })
        stage.rename(VAL_OUT)
    print(f"Sealed {VAL_OUT / 'validation_lock.json'} for 30 TEST cases; no TEST predictions executed.")


if __name__ == "__main__":
    main()

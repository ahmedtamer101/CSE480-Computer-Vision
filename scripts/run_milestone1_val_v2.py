"""Evaluate only TRAIN/VAL for versioned NumPy neighbor experiments."""

import argparse
import csv
from importlib.metadata import version
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_info, threadpool_limits

from milestone1_revision_common import (
    CHANGED, FEATURES, LOCK_SHA256, RESULTS, REVISION, ROOT, SETS,
    digest, load_feature, official_rows, read_json, require_cached_labels,
    verified_lock, verify_archived_array, write_json,
)

sys.path.insert(0, str(ROOT / "src"))
from cse480.knn import fit_standardizer, transform_standardizer
from cse480.knn_v2 import Neighbors

SPLITS = ("train", "val")
K_GRID = (3, 5, 9, 15)
K_MRMR = (20, 50, 100)
BATCH = 128
FAMILIES = {"handcrafted": "all_handcrafted", "vit": "vit", "sift_bovw": "sift_bovw_200"}
ARCHIVED_REVISION = "milestone1_knn_numeric_v2"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def peak_resident_bytes():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                *((name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage",
                )),
            ]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        query = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        query.restype = wintypes.BOOL
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.PeakWorkingSetSize)
    import resource
    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(maximum if sys.platform == "darwin" else maximum * 1024)


def fit_features(train, val):
    started = perf_counter()
    mean, std = fit_standardizer(train)
    return (
        transform_standardizer(train, mean, std), transform_standardizer(val, mean, std),
        perf_counter() - started,
    )


def evaluate(engine, validation, y_val, k):
    started = perf_counter()
    prediction = np.concatenate([
        engine.predict(validation[i:i+BATCH], k) for i in range(0, len(validation), BATCH)
    ])
    elapsed = perf_counter() - started
    return {
        "VAL_accuracy": float(accuracy_score(y_val, prediction)),
        "VAL_macro_F1": float(f1_score(y_val, prediction, labels=np.arange(37), average="macro", zero_division=0)),
        "prediction_s": elapsed, "prediction_s_per_VAL_image": elapsed / len(y_val),
    }


def load_inputs(key, labels, archived):
    arrays, hashes = [], {}
    for split in SPLITS:
        revised = key in CHANGED and not archived
        source = FEATURES / REVISION if revised else FEATURES
        path = source / f"X_{split}_{key}.npy"
        label_path = source / (f"y_{split}.npy" if revised else f"y_{split}_{key}.npy")
        require_cached_labels(label_path, labels[split])
        if revised:
            manifest = read_json(source / "feature_manifest.json")["files_sha256"]
            for file in (path, label_path):
                if manifest[file.name] != digest(file):
                    raise ValueError(f"Revised input checksum mismatch: {file}")
        else:
            verify_archived_array(path)
        arrays.append(load_feature(path, split, SETS[key]))
        for file in (path, label_path):
            hashes[file.relative_to(ROOT).as_posix()] = digest(file)
    return arrays, hashes


def archived_ranking(lock, family):
    config = lock["methods"][f"{family}_mrmr"]
    path = ROOT / config["selected_indices_source"]
    payload = read_json(path)
    indices = np.asarray(payload[config["selected_indices_key"]], dtype=np.int64)
    if (indices.shape != (100,) or len(np.unique(indices)) != 100 or min(indices) < 0
            or max(indices) >= config["source_feature_count"]):
        raise ValueError(f"Invalid ranked indices in {path}")
    for k in K_MRMR:
        if payload["selections"][str(k)]["local_indices"] != indices[:k].tolist():
            raise ValueError(f"Invalid prefix of length {k} in {path}")
    return path, indices


def saved_original_mrmr(lock):
    evidence = read_json(RESULTS / "mrmr_independent_metadata.json")
    if (evidence["package_version"] != "0.2.8" or evidence["fit_split"] != "TRAIN only"
            or not evidence["train_labels_used_for_selection"] or evidence["val_labels_used_for_selection"]
            or evidence["test_arrays_loaded"]):
        raise ValueError("Archived mRMR provenance is incomplete")
    out = {}
    for family in FAMILIES:
        path, _ = archived_ranking(lock, family)
        val = read_csv(RESULTS / f"mrmr_{family}_val.csv")
        if sorted(int(row["selected_features"]) for row in val) != list(K_MRMR):
            raise ValueError(f"Incomplete original mRMR grid for {family}")
        winner = max(val, key=lambda row: (float(row["VAL_accuracy"]), float(row["VAL_macro_F1"])))
        item = lock["methods"][f"{family}_mrmr"]
        if (int(winner["selected_features"]) != item["feature_count"]
                or float(winner["VAL_accuracy"]) != item["VAL_accuracy"]
                or float(winner["VAL_macro_F1"]) != item["VAL_macro_F1"]):
            raise ValueError(f"Saved mRMR VAL winner differs from archived lock for {family}")
        out[family] = {
            "ranking_sha256": digest(path), "ranking_source": path.relative_to(ROOT).as_posix(),
            "indices_verified": 100, "VAL_winning_k": int(winner["selected_features"]),
            "split": evidence["fit_split"], "ranking_library": "mrmr-selection 0.2.8",
        }
    return out


def best_grid(rows):
    return max(rows, key=lambda row: (row["VAL_accuracy"], row["VAL_macro_F1"]))


def mrmr_rows(key, arrays, labels, best, lock, archived):
    family = next(family for family, name in FAMILIES.items() if name == key)
    old_path, old_indices = archived_ranking(lock, family)
    selection_s = None
    if key in CHANGED and not archived:
        from cse480.feature_selection import mrmr_metadata, select_mrmr_ranking
        indices, selection_s = select_mrmr_ranking(arrays[0], labels["train"], max_features=100,
                                                   n_jobs=1, show_progress=True)
        provenance = {"new_selection": True, "parameters": mrmr_metadata()}
    else:
        indices = old_indices
        provenance = {"new_selection": False, "archived_ranking_sha256": digest(old_path)}
    results = []
    for k in K_MRMR:
        train, val, scaling = fit_features(*(matrix[:, indices[:k]] for matrix in arrays))
        model = Neighbors(train, labels["train"], best["distance"])
        results.append({
            "feature_key": key, "selected_features": k, "K": best["K"], "distance": best["distance"],
            "scaling_s": scaling, "new_shared_train_ranking_s": selection_s,
            **evaluate(model, val, labels["val"], best["K"]),
        })
    k = best_grid(results)["selected_features"]
    source = FEATURES / REVISION if key in CHANGED and not archived else FEATURES
    dictionary = read_json(source / f"feature_dictionary_{key}.json")["features"]
    ranked_features = [
        {"local_index": int(i), "name": dictionary[i]["name"],
         "source_descriptor": dictionary[i].get("source_descriptor", key)}
        for i in indices
    ]
    return results, {"indices": indices.tolist(), "features": ranked_features,
                     "selected_k": k, **provenance}


def ablation_rows(labels, baseline):
    manifest = read_json(FEATURES / REVISION / "feature_manifest.json")
    archived = read_csv(RESULTS / "preprocessing_ablation_lbp_val.csv")
    rows = []
    for row in archived:
        key = row["configuration_key"]
        if key != manifest["preprocessing_selected_on_VAL"]:
            for split in SPLITS:
                relative = f"preprocessing/X_{split}_lbp_{key}.npy"
                if digest(FEATURES / REVISION / relative) != manifest["files_sha256"][relative]:
                    raise ValueError(f"Revised ablation input checksum mismatch: {relative}")
        evaluation = manifest["preprocessing_VAL_scores"][key]
        if key == manifest["preprocessing_selected_on_VAL"]:
            for metric in ("VAL_accuracy", "VAL_macro_F1"):
                if baseline[metric] != evaluation[metric]:
                    raise ValueError(f"Revised selected LBP 1-NN does not reproduce: {metric}")
        times = [manifest["timing"][split][key] for split in SPLITS]
        images = sum(item["images"] for item in times)
        rows.append({
            "configuration_key": key, "configuration": row["configuration"], "feature_count": 170,
            **evaluation,
            "prediction_s_per_VAL_image": evaluation["prediction_s"] / len(labels["val"]),
            "preprocessing_s_per_image": sum(item["preprocessing_total_s"] for item in times) / images,
            "lbp_extraction_s_per_image": sum(item["lbp_extraction_total_s"] for item in times) / images,
        })
    return rows


def worker(args):
    key = args.worker
    ordered = official_rows(args.annotations, SPLITS)
    labels = {split: np.asarray([label for _, label in ordered[split]], dtype=np.int64) for split in SPLITS}
    arrays, hashes = load_inputs(key, labels, args.archived_features)
    train, val, scaling = fit_features(*arrays)
    with threadpool_limits(limits=1, user_api="blas"):
        euclidean = Neighbors(train, labels["train"], "euclidean")
        one_nn = {
            "feature_key": key, "feature_count": SETS[key], "scaling_s": scaling,
            **evaluate(euclidean, val, labels["val"], 1),
        }
        grid = []
        for distance in ("euclidean", "cosine"):
            started = perf_counter()
            model = Neighbors(train, labels["train"], distance)
            setup = perf_counter() - started
            for k in K_GRID:
                grid.append({
                    "feature_key": key, "feature_count": SETS[key], "K": k, "distance": distance,
                    "neighbor_setup_s": setup, **evaluate(model, val, labels["val"], k),
                })
        best = best_grid(grid)
        subset, ranking = None, None
        if key in FAMILIES.values():
            subset, ranking = mrmr_rows(key, arrays, labels, best, verified_lock(), args.archived_features)
        ablation = ablation_rows(labels, one_nn) if key == "lbp" and not args.archived_features else None
        pools = threadpool_info()
    write_json(args.worker_output, {
        "one_nn": one_nn, "grid": grid, "selected": best, "mrmr": subset,
        "ranking": ranking, "ablation": ablation, "inputs_sha256": hashes,
        "peak_process_resident_bytes": peak_resident_bytes(), "threadpools": pools,
    })
    print(f"{key}: 1-NN {one_nn['VAL_accuracy']:.4%}; KNN {best['VAL_accuracy']:.4%} "
          f"({best['distance']}, K={best['K']})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--archived-features", action="store_true")
    parser.add_argument("--worker", choices=SETS, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    out = RESULTS / (ARCHIVED_REVISION if args.archived_features else REVISION)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    lock = verified_lock()
    original = saved_original_mrmr(lock)
    with tempfile.TemporaryDirectory(dir=RESULTS, prefix=".val_v2_") as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        all_results = {}
        for key in SETS:
            result_file = Path(tmp) / f"{key}.json"
            command = [sys.executable, "-B", __file__, "--annotations", str(args.annotations),
                       "--worker", key, "--worker-output", str(result_file)]
            if args.archived_features:
                command.append("--archived-features")
            subprocess.run(command, check=True)
            all_results[key] = read_json(result_file)
        write_csv(stage / "one_nn_val.csv", [run["one_nn"] for run in all_results.values()])
        write_csv(stage / "knn_grid_val.csv", [row for run in all_results.values() for row in run["grid"]])
        write_csv(stage / "knn_selected_val.csv", [run["selected"] for run in all_results.values()])
        write_csv(stage / "independent_mrmr_val.csv",
                  [row for run in all_results.values() for row in (run["mrmr"] or [])])
        write_csv(stage / "cost_memory.csv", [
            {"feature_key": key, "peak_process_resident_bytes": run["peak_process_resident_bytes"],
             "scope": "one isolated worker, imports, memory-mapped inputs, all classifier settings and any ablation/mRMR"}
            for key, run in all_results.items()
        ])
        ranking = {key: run["ranking"] for key, run in all_results.items() if run["ranking"]}
        write_json(stage / "independent_rankings.json", ranking)
        write_json(stage / "archived_mrmr_verification.json", original)
        if not args.archived_features:
            write_csv(stage / "preprocessing_ablation_val.csv", all_results["lbp"]["ablation"])
        feature_manifest = FEATURES / REVISION / "feature_manifest.json"
        write_json(stage / "validation_lock.json", {
            "scope": "Archived features, numerically corrected neighbors" if args.archived_features
                     else "LBP v2 features and numerically corrected neighbors",
            "status": "VAL-locked; revised TEST predictions and scores not authorized",
            "archived_run_lock_sha256": LOCK_SHA256,
            "revision_feature_manifest_sha256": None if args.archived_features else digest(feature_manifest),
            "classifier": "cse480.knn_v2.Neighbors", "batch": BATCH,
            "scaling": "fit mean and std on TRAIN only, same transform to VAL",
            "distance_ties": "smallest TRAIN row first; class vote ties use nearest neighbor",
            "selection_rule": "VAL accuracy then VAL macro-F1, stable grid order if both tie",
            "test_inputs_loaded": False, "test_predictions_executed": False,
            "methods": {key: run["selected"] for key, run in all_results.items()},
            "independent_mrmr_selected_k": {key: value["selected_k"] for key, value in ranking.items()},
            "environment": {
                "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
                "processor": platform.processor(), "scikit_learn": version("scikit-learn"),
                "threadpools": all_results["color"]["threadpools"],
            },
            "annotation_sha256": digest(args.annotations),
            "ordered_split_file_sha256": {split: digest(ROOT / f"splits/{split}_indices.npy") for split in SPLITS},
            "input_sha256": {name: sha for run in all_results.values() for name, sha in run["inputs_sha256"].items()},
            "source_sha256": {name: digest(ROOT / name) for name in (
                "src/cse480/knn.py", "src/cse480/knn_v2.py", "src/cse480/feature_selection.py",
                "scripts/run_milestone1_val_v2.py")},
            "result_sha256": {p.name: digest(p) for p in stage.iterdir()},
        })
        stage.rename(out)
    print(f"Saved {out}. No revised TEST predictions or metrics.")


if __name__ == "__main__":
    main()

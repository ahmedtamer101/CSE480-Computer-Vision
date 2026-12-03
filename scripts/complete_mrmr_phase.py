"""Run the corrected, independent TRAIN-only mRMR validation experiment.

The three official feature-extraction methods are ranked separately. The
pre-existing 3,176-column experiment is intentionally not read or overwritten.
TEST arrays are also intentionally not loaded by this script.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cse480.feature_combination import sha256_file
from cse480.feature_selection import (
    load_and_validate_feature_dictionary,
    map_independent_selected_features,
    mrmr_metadata,
    select_and_standardize_train_val,
    select_mrmr_ranking,
)
from cse480.knn import fit_standardizer, nearest_indices, predict_knn, transform_standardizer


EXPECTED_ROWS = {"train": 2944, "val": 736}
SELECTION_SIZES = (20, 50, 100)
METHODS = {
    "handcrafted": {
        "display_name": "Handcrafted", "feature_key": "all_handcrafted",
        "dimension": 2208, "K": 15, "distance": "cosine",
        "global_offset": 0, "descriptor": "handcrafted_block",
        "result_name": "mrmr_handcrafted_val.csv",
        "ranking_name": "mrmr_handcrafted_selected_features.json",
    },
    "vit": {
        "display_name": "Frozen ViT-B/16", "feature_key": "vit",
        "dimension": 768, "K": 9, "distance": "cosine",
        "global_offset": 2208, "descriptor": "vit",
        "result_name": "mrmr_vit_val.csv",
        "ranking_name": "mrmr_vit_selected_features.json",
    },
    "sift_bovw": {
        "display_name": "SIFT-BoVW-200", "feature_key": "sift_bovw_200",
        "dimension": 200, "K": 15, "distance": "cosine",
        "global_offset": 2976, "descriptor": "sift_bovw_200",
        "result_name": "mrmr_sift_bovw_val.csv",
        "ranking_name": "mrmr_sift_bovw_selected_features.json",
    },
}


def _atomic_json(path: Path, value: object) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    os.replace(temporary, path)


def _atomic_csv(path: Path, rows: list[dict]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def validate_method_split(features_dir: Path, method: dict, split: str):
    """Load one TRAIN/VAL source and enforce the fixed matrix contract."""
    key = method["feature_key"]
    x_path = features_dir / f"X_{split}_{key}.npy"
    y_path = features_dir / f"y_{split}_{key}.npy"
    missing = [str(path) for path in (x_path, y_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required artifact(s): " + ", ".join(missing))
    X = np.load(x_path, mmap_mode="r", allow_pickle=False)
    y = np.load(y_path, mmap_mode="r", allow_pickle=False)
    expected_rows = EXPECTED_ROWS[split]
    if X.shape != (expected_rows, method["dimension"]) or y.shape != (expected_rows,):
        raise ValueError(f"Unexpected {method['display_name']} {split} shapes: {X.shape}, {y.shape}")
    if X.dtype != np.float32 or y.dtype != np.int64:
        raise ValueError(f"Unexpected {method['display_name']} {split} dtypes: {X.dtype}, {y.dtype}")
    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite {method['display_name']} {split} feature")
    if not np.array_equal(np.unique(y), np.arange(37)):
        raise ValueError(f"Expected labels 0..36 in {method['display_name']} {split}")
    return X, y, x_path, y_path


def nearest_indices_batched(X_train, X_query, *, distance, k, batch_size):
    batches = []
    for start in range(0, len(X_query), batch_size):
        batches.append(nearest_indices(
            X_train, X_query[start:start + batch_size], distance=distance, max_k=k
        ))
    return np.concatenate(batches)


def evaluate_fixed_knn(X_train, y_train, X_val, y_val, *, method, batch_size):
    started = time.perf_counter()
    nearest = nearest_indices_batched(
        X_train, X_val, distance=method["distance"], k=method["K"], batch_size=batch_size
    )
    predictions = predict_knn(nearest, y_train, method["K"])
    elapsed = time.perf_counter() - started
    return {
        "VAL_accuracy": float(accuracy_score(y_val, predictions)),
        "VAL_macro_F1": float(f1_score(y_val, predictions, average="macro")),
        "KNN_prediction_seconds": float(elapsed),
        "KNN_seconds_per_VAL_image": float(elapsed / len(y_val)),
    }


def _map_ranking(ranking, dictionary, method):
    """Map a local ranking while treating all handcrafted families as one method."""
    if method["feature_key"] != "all_handcrafted":
        return map_independent_selected_features(
            ranking, dictionary, global_offset=method["global_offset"],
            expected_descriptor=method["descriptor"],
        )
    mapped = []
    entries = dictionary["features"]
    for rank, local_index in enumerate(ranking, start=1):
        entry = entries[int(local_index)]
        if entry["index"] != int(local_index):
            raise ValueError("Handcrafted dictionary index mismatch")
        if entry["source_descriptor"] not in {"color", "lbp", "glcm", "hog", "hog_pooled"}:
            raise ValueError("Handcrafted ranking mapped outside the handcrafted block")
        mapped.append({
            "rank": rank,
            "local_index": int(local_index),
            "global_all_features_index": int(local_index),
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--mrmr-jobs", type=int, default=1)
    parser.add_argument("--hide-progress", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.mrmr_jobs < 1:
        raise SystemExit("Batch size and mRMR jobs must be positive")

    project = args.project_dir.resolve()
    features_dir = project / "features"
    results_dir = project / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    destinations = [
        *(results_dir / method["result_name"] for method in METHODS.values()),
        *(results_dir / method["ranking_name"] for method in METHODS.values()),
        results_dir / "mrmr_independent_summary.csv",
        results_dir / "mrmr_full_feature_baselines_val.csv",
        results_dir / "mrmr_independent_metadata.json",
    ]
    existing = [str(path) for path in destinations if path.exists()]
    if existing:
        raise SystemExit("Refusing to overwrite corrected mRMR artifacts: " + ", ".join(existing))

    dictionary_path = features_dir / "feature_dictionary_all_features.json"
    dictionary = load_and_validate_feature_dictionary(dictionary_path, 3176)
    method_data = {}
    input_paths = [dictionary_path]
    reference_labels = {}
    for method_name, method in METHODS.items():
        train = validate_method_split(features_dir, method, "train")
        val = validate_method_split(features_dir, method, "val")
        X_train, y_train, train_x_path, train_y_path = train
        X_val, y_val, val_x_path, val_y_path = val
        for split, labels in (("train", y_train), ("val", y_val)):
            if split in reference_labels and not np.array_equal(reference_labels[split], labels):
                raise ValueError(f"Row-aligned labels differ for {method_name} {split}")
            reference_labels.setdefault(split, labels)
        method_data[method_name] = (X_train, y_train, X_val, y_val)
        input_paths.extend((train_x_path, train_y_path, val_x_path, val_y_path))

    hashes_before = {
        str(path.relative_to(project)).replace("\\", "/"): sha256_file(path)
        for path in input_paths
    }
    summary_rows = []
    baseline_rows = []
    method_metadata = {}

    for method_name, method in METHODS.items():
        X_train, y_train, X_val, y_val = method_data[method_name]
        print(f"\n{method['display_name']}: independent top-100 mRMR on TRAIN only", flush=True)
        ranking, selection_seconds = select_mrmr_ranking(
            np.asarray(X_train), np.asarray(y_train), max_features=max(SELECTION_SIZES),
            n_jobs=args.mrmr_jobs, show_progress=not args.hide_progress,
        )
        mapped_ranking = _map_ranking(ranking, dictionary, method)

        mean, std = fit_standardizer(np.asarray(X_train))
        baseline = evaluate_fixed_knn(
            transform_standardizer(np.asarray(X_train), mean, std), np.asarray(y_train),
            transform_standardizer(np.asarray(X_val), mean, std), np.asarray(y_val),
            method=method, batch_size=args.batch_size,
        )
        baseline_rows.append({
            "method": method["display_name"], "feature_key": method["feature_key"],
            "original_dimension": method["dimension"], "K": method["K"],
            "distance": method["distance"], "voting": "uniform",
            **{key: round(value, 9) for key, value in baseline.items()},
        })

        metric_rows = []
        selections = {}
        exact_results = []
        for selected_count in SELECTION_SIZES:
            local_indices = ranking[:selected_count]
            train_scaled, val_scaled, train_selected, val_selected, _, _ = (
                select_and_standardize_train_val(X_train, X_val, local_indices)
            )
            if not np.array_equal(train_selected, np.asarray(X_train)[:, local_indices]):
                raise RuntimeError("Selected TRAIN values differ from their source")
            if not np.array_equal(val_selected, np.asarray(X_val)[:, local_indices]):
                raise RuntimeError("Selected VAL values differ from their source")
            metrics = evaluate_fixed_knn(
                train_scaled, np.asarray(y_train), val_scaled, np.asarray(y_val),
                method=method, batch_size=args.batch_size,
            )
            exact_results.append((metrics["VAL_accuracy"], metrics["VAL_macro_F1"], selected_count))
            row = {
                "method": method["display_name"], "feature_key": method["feature_key"],
                "original_dimension": method["dimension"], "selected_features": selected_count,
                "K": method["K"], "distance": method["distance"], "voting": "uniform",
                "VAL_accuracy": round(metrics["VAL_accuracy"], 9),
                "VAL_macro_F1": round(metrics["VAL_macro_F1"], 9),
                "feature_selection_seconds": round(selection_seconds, 6),
                "KNN_prediction_seconds": round(metrics["KNN_prediction_seconds"], 6),
                "KNN_seconds_per_VAL_image": round(metrics["KNN_seconds_per_VAL_image"], 9),
            }
            metric_rows.append(row)
            summary_rows.append(row.copy())
            selections[str(selected_count)] = {
                "local_indices": [int(index) for index in local_indices],
                "global_all_features_indices": [
                    item["global_all_features_index"] for item in mapped_ranking[:selected_count]
                ],
                "features": mapped_ranking[:selected_count],
            }
            print(
                f"  k={selected_count:3d}: accuracy={metrics['VAL_accuracy'] * 100:.4f}%, "
                f"macro-F1={metrics['VAL_macro_F1']:.6f}, KNN={metrics['KNN_prediction_seconds']:.3f}s",
                flush=True,
            )

        best_accuracy, best_macro_f1, best_count = max(
            exact_results, key=lambda item: (item[0], item[1])
        )
        ranking_payload = {
            "schema_version": 1,
            "official_design": "independent per feature-extraction method",
            "method": method["display_name"], "feature_key": method["feature_key"],
            "source_matrix": f"features/X_train_{method['feature_key']}.npy",
            "original_dimension": method["dimension"], "ranking_size": len(ranking),
            "ranking_is_greedy_order": True,
            "full_ranked_local_indices": [int(index) for index in ranking],
            "full_ranked_global_all_features_indices": [
                item["global_all_features_index"] for item in mapped_ranking
            ],
            "full_ranked_features": mapped_ranking, "selections": selections,
            "best_selection": {
                "selected_features": best_count, "VAL_accuracy": best_accuracy,
                "VAL_macro_F1": best_macro_f1,
                "selection_rule": "highest VAL accuracy, then highest VAL macro-F1",
            },
        }
        _atomic_csv(results_dir / method["result_name"], metric_rows)
        _atomic_json(results_dir / method["ranking_name"], ranking_payload)
        method_metadata[method_name] = {
            "display_name": method["display_name"], "feature_key": method["feature_key"],
            "source_dimension": method["dimension"],
            "source_matrix": f"features/X_train_{method['feature_key']}.npy",
            "ranking_file": f"results/{method['ranking_name']}",
            "result_file": f"results/{method['result_name']}",
            "feature_selection_seconds": selection_seconds,
            "best_selected_features": best_count,
            "best_VAL_accuracy": best_accuracy, "best_VAL_macro_F1": best_macro_f1,
        }

    hashes_after = {
        str(path.relative_to(project)).replace("\\", "/"): sha256_file(path)
        for path in input_paths
    }
    if hashes_before != hashes_after:
        raise RuntimeError("An input feature artifact was modified")
    _atomic_csv(results_dir / "mrmr_independent_summary.csv", summary_rows)
    _atomic_csv(results_dir / "mrmr_full_feature_baselines_val.csv", baseline_rows)
    metadata = mrmr_metadata()
    metadata.update({
        "schema_version": 1,
        "official_design": "three independent rankings; no feature-method concatenation",
        "methods": method_metadata, "selection_sizes": list(SELECTION_SIZES),
        "mrmr_n_jobs": args.mrmr_jobs,
        "knn_implementation": "cse480.knn NumPy KNN",
        "standardization": "selected TRAIN columns fit mean/std; same TRAIN statistics transform VAL",
        "tie_break": "closest tied neighbour", "train_labels_used_for_selection": True,
        "val_labels_used_for_selection": False, "test_arrays_loaded": False,
        "test_predictions_executed": False, "input_sha256": hashes_before,
        "input_files_unchanged": True,
        "software": {
            "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        },
    })
    _atomic_json(results_dir / "mrmr_independent_metadata.json", metadata)
    print("\nCorrected independent mRMR artifacts written. TEST was not loaded or evaluated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Locked, two-stage final TEST evaluation for the corrected official design.

Stage A performs read-only integrity checks and never predicts TEST labels.
Stage B remains unreachable unless both the source-code switch and explicit
confirmation in ``scripts/final_test_evaluation.py`` are enabled later.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import platform
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from cse480.knn import fit_standardizer, nearest_indices, predict_knn, transform_standardizer


EXPECTED_ROWS = {"train": 2944, "test": 3669}
EXPECTED_METHODS = {
    "handcrafted_full": ("all_handcrafted", 2208, "cosine", 15),
    "handcrafted_mrmr": ("all_handcrafted", 100, "cosine", 15),
    "vit_full": ("vit", 768, "cosine", 9),
    "vit_mrmr": ("vit", 100, "cosine", 9),
    "sift_bovw_full": ("sift_bovw_200", 200, "cosine", 15),
    "sift_bovw_mrmr": ("sift_bovw_200", 100, "cosine", 15),
}
FINAL_DIRECTORY = Path("results/final_test_evaluation")
STAGING_DIRECTORY = Path("results/final_test_evaluation_in_progress")
LOCKED_CONFIG = Path("results/final_locked_configurations.json")
VAL_GRID_SOURCES = {
    "Handcrafted": "results/knn_grid_all_handcrafted_val.csv",
    "Frozen ViT-B/16": "results/knn_grid_vit_val.csv",
    "SIFT-BoVW-200": "results/knn_grid_sift_bovw_required_val.csv",
}
EXTRACTION_TIMING_SOURCES = (
    ("Color", None, None, "descriptor extraction", "wall_seconds"),
    ("LBP", "features/lbp_extraction_times.json", None, "descriptor extraction", "wall_seconds"),
    ("GLCM", "features/glcm_extraction_times.json", None, "descriptor extraction", "wall_seconds"),
    ("Standard HOG", "features/hog_extraction_times.json", "hog", "descriptor extraction", "total_extraction_seconds"),
    ("Pooled HOG", "features/hog_extraction_times.json", "hog_pooled", "descriptor extraction", "total_extraction_seconds"),
    ("Frozen ViT-B/16", "features/vit_extraction_times.json", None, "descriptor extraction", "total_extraction_seconds"),
    ("SIFT-BoVW-200", "features/sift_bovw_required_times.json", "200", "histogram encoding", "total_encoding_seconds"),
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def index_sha256(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()


def atomic_json(path: Path, value: object, *, overwrite: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {path}")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    os.replace(temporary, path)


def load_locked_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    validate_locked_config(config)
    return config


def validate_locked_config(config: dict) -> None:
    if config.get("status") != "LOCKED_FROM_VALIDATION_ONLY":
        raise ValueError("Configuration is not locked from VAL")
    if config.get("selection_split") != "VAL" or config.get("evaluation_split") != "TEST":
        raise ValueError("Locked split roles are incorrect")
    if config.get("test_outcomes_may_change_configuration") is not False:
        raise ValueError("TEST outcomes must not change any configuration")
    if config.get("official_design") != "three methods, each full and independently mRMR-selected":
        raise ValueError("Configuration does not use the corrected official design")
    if config.get("class_label_order") != list(range(37)):
        raise ValueError("Class label order must be exactly 0..36")
    if len(config.get("class_names", [])) != 37:
        raise ValueError("Exactly 37 readable class names are required")
    methods = config.get("methods", {})
    if set(methods) != set(EXPECTED_METHODS):
        raise ValueError("Locked method set changed")
    for name, expected in EXPECTED_METHODS.items():
        item = methods[name]
        actual = (item.get("feature_key"), item.get("feature_count"), item.get("distance"), item.get("K"))
        if actual != expected:
            raise ValueError(f"Locked configuration changed for {name}: {actual} != {expected}")
        selected = "selected_indices_source" in item
        if selected != name.endswith("_mrmr"):
            raise ValueError(f"Incorrect selected-feature contract for {name}")


def _record(report: dict, level: str, code: str, message: str) -> None:
    report[level].append({"code": code, "message": message})


def _validate_array(path: Path, shape: tuple[int, ...], dtype: np.dtype, report: dict):
    if not path.is_file():
        _record(report, "errors", "missing_file", str(path))
        return None
    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.shape != shape:
            _record(report, "errors", "wrong_shape", f"{path}: {array.shape}, expected {shape}")
        if array.dtype != dtype:
            _record(report, "errors", "wrong_dtype", f"{path}: {array.dtype}, expected {dtype}")
        if not np.isfinite(array).all():
            _record(report, "errors", "non_finite", str(path))
        return array
    except Exception as exc:
        _record(report, "errors", "unreadable_array", f"{path}: {exc}")
        return None


def _validate_labels(labels, path: Path, report: dict) -> None:
    if labels is not None and not np.array_equal(np.unique(labels), np.arange(37)):
        _record(report, "errors", "label_set", f"{path}: expected every label 0..36")


def _check_hash_manifest(project: Path, report: dict) -> None:
    provenance_path = project / "features/combined_feature_provenance.json"
    if not provenance_path.is_file():
        _record(report, "errors", "missing_provenance", str(provenance_path))
        return
    with provenance_path.open("r", encoding="utf-8") as stream:
        provenance = json.load(stream)
    for relative_name, expected in provenance.get("source_file_sha256", {}).items():
        path = project / "features" / relative_name
        if not path.is_file():
            _record(report, "errors", "missing_hashed_source", str(path))
        elif sha256_file(path) != expected:
            _record(report, "errors", "checksum_mismatch", str(path))

    metadata_path = project / "results/mrmr_independent_metadata.json"
    if not metadata_path.is_file():
        _record(report, "errors", "missing_mrmr_metadata", str(metadata_path))
        return
    with metadata_path.open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)
    for relative, expected in metadata.get("input_sha256", {}).items():
        path = project / relative
        if not path.is_file() or sha256_file(path) != expected:
            _record(report, "errors", "mrmr_source_checksum", relative)


def _check_locked_source_hashes(project: Path, config: dict, report: dict) -> None:
    for relative, expected in config.get("source_sha256", {}).items():
        path = project / relative
        if not path.is_file():
            _record(report, "errors", "missing_locked_source", relative)
        elif sha256_file(path) != expected:
            _record(report, "errors", "locked_source_checksum", relative)


def _check_dictionaries(project: Path, report: dict) -> None:
    widths = {"all_handcrafted": 2208, "vit": 768, "sift_bovw_200": 200}
    for key, width in widths.items():
        path = project / f"features/feature_dictionary_{key}.json"
        if not path.is_file():
            _record(report, "errors", "missing_dictionary", str(path))
            continue
        try:
            with path.open("r", encoding="utf-8") as stream:
                dictionary = json.load(stream)
            entries = dictionary.get("features", [])
            if (dictionary.get("number_of_features") != width or len(entries) != width
                    or [entry.get("index") for entry in entries] != list(range(width))):
                _record(report, "errors", "invalid_dictionary", str(path))
        except Exception as exc:
            _record(report, "errors", "invalid_dictionary", f"{path}: {exc}")


def _check_handcrafted_blocks(project: Path, report: dict) -> None:
    keys = ("color", "lbp", "glcm", "hog", "hog_pooled")
    for split in ("train", "test"):
        combined_path = project / f"features/X_{split}_all_handcrafted.npy"
        if not combined_path.is_file():
            continue
        combined = np.load(combined_path, mmap_mode="r", allow_pickle=False)
        start = 0
        for key in keys:
            source_path = project / f"features/X_{split}_{key}.npy"
            if not source_path.is_file():
                continue
            source = np.load(source_path, mmap_mode="r", allow_pickle=False)
            stop = start + source.shape[1]
            if not np.array_equal(combined[:, start:stop], source):
                _record(report, "errors", "combined_block_mismatch", f"all_handcrafted/{split}/{key}")
            start = stop
        if start != combined.shape[1]:
            _record(report, "errors", "combined_width_mismatch", f"all_handcrafted/{split}")


def _matching_val_rows(project: Path, name: str, item: dict) -> list[dict]:
    with (project / item["val_source"]).open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows = [row for row in rows if int(row["K"]) == item["K"] and row["distance"].lower() == item["distance"]]
    if "selected_indices_source" in item:
        rows = [row for row in rows if int(row.get("selected_features", -1)) == item["feature_count"]]
    else:
        rows = [row for row in rows if row.get("feature_key") == item["feature_key"]]
    return rows


def _check_val_rows(project: Path, config: dict, report: dict) -> None:
    for name, item in config["methods"].items():
        source = project / item["val_source"]
        if not source.is_file():
            _record(report, "errors", "missing_val_source", item["val_source"])
            continue
        try:
            candidates = _matching_val_rows(project, name, item)
            if len(candidates) != 1:
                _record(report, "errors", "locked_val_row", f"{name}: expected one matching VAL row")
                continue
            row = candidates[0]
            if not np.isclose(float(row["VAL_accuracy"]), item["VAL_accuracy"], atol=5e-10):
                _record(report, "errors", "locked_val_accuracy", name)
            if not np.isclose(float(row["VAL_macro_F1"]), item["VAL_macro_F1"], atol=5e-10):
                _record(report, "errors", "locked_val_macro_f1", name)
        except Exception as exc:
            _record(report, "errors", "invalid_val_source", f"{name}: {exc}")


def load_mrmr_indices(project: Path, item: dict) -> np.ndarray:
    """Load a method-local TRAIN-selected prefix without accepting any labels."""
    with (project / item["selected_indices_source"]).open("r", encoding="utf-8") as stream:
        saved = json.load(stream)
    indices = np.asarray(saved.get(item["selected_indices_key"], [])[:item["feature_count"]], dtype=np.int64)
    if indices.shape != (item["feature_count"],) or len(np.unique(indices)) != item["feature_count"]:
        raise ValueError("Saved mRMR indices are not the required unique prefix")
    if indices.min() < 0 or indices.max() >= item["source_feature_count"]:
        raise ValueError("Saved mRMR index is outside its method-local range")
    if saved.get("feature_key") != item["feature_key"] or saved.get("original_dimension") != item["source_feature_count"]:
        raise ValueError("Saved mRMR ranking belongs to a different source method")
    if saved.get("ranking_size") != 100 or saved.get("ranking_is_greedy_order") is not True:
        raise ValueError("Saved mRMR ranking metadata is incompatible")
    return indices


def apply_saved_mrmr_columns(matrix: np.ndarray, indices: np.ndarray, *, source_feature_count: int) -> np.ndarray:
    """Apply an already-TRAIN-selected local ranking; no fitting is performed."""
    if matrix.ndim != 2 or matrix.shape[1] != source_feature_count:
        raise ValueError(f"mRMR source matrix must have {source_feature_count} columns")
    if indices.ndim != 1 or len(np.unique(indices)) != len(indices):
        raise ValueError("Selected indices must be a one-dimensional unique list")
    if indices.min() < 0 or indices.max() >= source_feature_count:
        raise ValueError("Selected index is out of range")
    return matrix[:, indices].copy()


def _check_mrmr(project: Path, config: dict, report: dict) -> None:
    ranking_sources = set()
    source_keys = set()
    for name, item in config["methods"].items():
        if "selected_indices_source" not in item:
            continue
        try:
            load_mrmr_indices(project, item)
            ranking_sources.add(item["selected_indices_source"])
            source_keys.add(item["feature_key"])
        except Exception as exc:
            _record(report, "errors", "invalid_mrmr_ranking", f"{name}: {exc}")
    if len(ranking_sources) != 3 or source_keys != {"all_handcrafted", "vit", "sift_bovw_200"}:
        _record(report, "errors", "non_independent_mrmr", "Exactly three method-specific rankings are required")


def _check_split_provenance(project: Path, report: dict) -> None:
    split_paths = [project / f"splits/{name}_indices.npy" for name in ("train", "val", "test")]
    for path in split_paths:
        if not path.is_file():
            _record(report, "errors", "missing_split_indices", str(path))
    if not all(path.is_file() for path in split_paths):
        return
    arrays = [np.load(path, allow_pickle=False) for path in split_paths]
    for name, array, size in zip(("train", "val", "test"), arrays, (2944, 736, 3669)):
        if array.shape != (size,) or not np.issubdtype(array.dtype, np.integer):
            _record(report, "errors", "invalid_split_indices", f"{name}: expected {size} integer indices")
        elif len(np.unique(array)) != size:
            _record(report, "errors", "duplicate_split_indices", name)
    if np.intersect1d(arrays[0], arrays[1]).size:
        _record(report, "errors", "train_val_overlap", "TRAIN and VAL fixed indices overlap")
    if index_sha256(arrays[0]) != "b00d574a21730a74d4752d81a2ca4680f28b1c213a97c7586969223463003347":
        _record(report, "errors", "train_split_checksum", "TRAIN index checksum does not match extraction metadata")
    fingerprints = dict(zip(("train", "val", "test"), map(index_sha256, arrays)))
    preprocessing = project / "results/preprocessing_ablation_lbp_metadata.json"
    if preprocessing.is_file():
        with preprocessing.open("r", encoding="utf-8") as stream:
            saved = json.load(stream).get("split_sha256", {})
        for split in ("train", "val"):
            if saved.get(split) != fingerprints[split]:
                _record(report, "errors", "preprocessing_split_checksum", split)
    sift_timing = project / "features/sift_bovw_required_times.json"
    if sift_timing.is_file():
        with sift_timing.open("r", encoding="utf-8") as stream:
            timings = json.load(stream).get("200", {})
        for split in ("train", "val", "test"):
            if timings.get(split, {}).get("split_index_sha256") != fingerprints[split]:
                _record(report, "errors", "sift_split_checksum", split)


def run_preflight(project_dir: Path | str) -> dict:
    """Validate inputs without predicting a TEST label or calculating a TEST metric."""
    project = Path(project_dir).resolve()
    report = {"stage": "A_PREFLIGHT", "passed": False, "errors": [], "warnings": [], "checks": []}
    try:
        config = load_locked_config(project / LOCKED_CONFIG)
        _record(report, "checks", "locked_config", "Corrected validation-only configuration is internally valid")
    except Exception as exc:
        _record(report, "errors", "locked_config", str(exc))
        return report
    if importlib.util.find_spec("matplotlib") is None:
        _record(report, "errors", "missing_dependency", "matplotlib is required for final report figures")

    features = project / "features"
    references = {}
    for key, width in {"all_handcrafted": 2208, "vit": 768, "sift_bovw_200": 200}.items():
        for split, rows in EXPECTED_ROWS.items():
            x_path = features / f"X_{split}_{key}.npy"
            y_path = features / f"y_{split}_{key}.npy"
            _validate_array(x_path, (rows, width), np.dtype("float32"), report)
            labels = _validate_array(y_path, (rows,), np.dtype("int64"), report)
            _validate_labels(labels, y_path, report)
            if labels is not None:
                if split in references and not np.array_equal(references[split], labels):
                    _record(report, "errors", "label_alignment", f"{key} {split} labels differ row by row")
                references.setdefault(split, labels)

    _check_hash_manifest(project, report)
    _check_locked_source_hashes(project, config, report)
    _check_val_rows(project, config, report)
    _check_dictionaries(project, report)
    _check_handcrafted_blocks(project, report)
    _check_mrmr(project, config, report)
    _check_split_provenance(project, report)

    required_exports = [
        "features/feature_dictionary_sift_bovw_200.json",
        "features/sift_bovw_required_times.json",
        "models/sift_bovw_vocabulary_200_required_224_max200_metadata.json",
        "results/knn_grid_sift_bovw_required_val.csv",
        "results/sift_bovw_required_selection.json",
        "results/preprocessing_ablation_lbp_val.csv",
        "results/preprocessing_ablation_lbp_metadata.json",
        "features/lbp_preprocessing_ablation_times.json",
        "results/preprocessing_ablation_visualizations/preprocessing_examples.png",
        "results/preprocessing_ablation_visualizations/preprocessing_histograms.png",
        "results/preprocessing_ablation_visualizations/preprocessing_val_accuracy.png",
        "results/preprocessing_ablation_visualizations/preprocessing_results_table.png",
    ]
    for relative in required_exports:
        if not (project / relative).is_file():
            _record(report, "errors", "missing_colab_export", relative)

    if (project / FINAL_DIRECTORY).exists():
        _record(report, "errors", "final_results_exist", f"Refusing to overwrite {project / FINAL_DIRECTORY}")
    if (project / STAGING_DIRECTORY).exists():
        _record(report, "warnings", "restartable_staging_exists", str(project / STAGING_DIRECTORY))
    report["passed"] = not report["errors"]
    report["summary"] = {
        "official_methods": len(config["methods"]),
        "full_methods": 3,
        "independent_mrmr_methods": 3,
        "legacy_all_3176_official": False,
        "test_predictions_executed": False,
        "test_metrics_calculated": False,
    }
    return report


def confusion_matrix_fixed(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> np.ndarray:
    if labels != list(range(37)):
        raise ValueError("Confusion-matrix label order must be 0..36")
    if y_true.shape != y_pred.shape:
        raise ValueError("True and predicted labels have different shapes")
    matrix = np.zeros((37, 37), dtype=np.int64)
    for truth, prediction in zip(y_true, y_pred):
        if truth not in range(37) or prediction not in range(37):
            raise ValueError("Label outside 0..36")
        matrix[int(truth), int(prediction)] += 1
    return matrix


def _macro_f1(matrix: np.ndarray) -> float:
    scores = []
    for label in range(37):
        tp = matrix[label, label]
        fp = matrix[:, label].sum() - tp
        fn = matrix[label, :].sum() - tp
        denominator = 2 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else 2 * tp / denominator)
    return float(np.mean(scores))


def _predict_batched(X_train, y_train, X_test, *, distance, k, batch_size=128):
    predictions = []
    for start in range(0, len(X_test), batch_size):
        nearest = nearest_indices(X_train, X_test[start:start + batch_size], distance=distance, max_k=k)
        predictions.append(predict_knn(nearest, y_train, k))
    return np.concatenate(predictions)


def _atomic_csv(path: Path, rows: list[dict]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _save_confusion_png(path: Path, matrix: np.ndarray, names: list[str], title: str) -> None:
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(14, 12))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(title=title, xlabel="Predicted class", ylabel="True class")
    axis.set_xticks(range(37), names, rotation=90, fontsize=6)
    axis.set_yticks(range(37), names, fontsize=6)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _write_timing_tables(project: Path, staging: Path, rows: list[dict]) -> None:
    extraction_rows = []
    for component, source, key, stage, total_field in EXTRACTION_TIMING_SOURCES:
        saved = {}
        if source and (project / source).is_file():
            saved = json.loads((project / source).read_text(encoding="utf-8"))
            if key is not None:
                saved = saved[key]
        for split in ("train", "val", "test"):
            timing = saved.get(split, {})
            extraction_rows.append({
                "component": component, "stage": stage, "split": split.upper(),
                "images": timing.get("images"),
                "recorded_total_seconds": timing.get(total_field),
                "recorded_mean_seconds_per_image": timing.get("mean_seconds_per_image"),
                "device": timing.get("device_name", timing.get("device")),
                "source": source, "status": "recorded" if timing else "unavailable",
            })
    _atomic_csv(staging / "extraction_timing.csv", extraction_rows)

    baselines_path = project / "results/mrmr_full_feature_baselines_val.csv"
    with baselines_path.open("r", encoding="utf-8-sig", newline="") as stream:
        baseline = {row["feature_key"]: row for row in csv.DictReader(stream)}
    mrmr = json.loads((project / "results/mrmr_independent_metadata.json").read_text(encoding="utf-8"))
    inference_rows = []
    for row in rows:
        name = row["method"]
        key, dimension, _, _ = EXPECTED_METHODS[name]
        if name.endswith("_mrmr"):
            history = mrmr["methods"][name.removesuffix("_mrmr")]
            val_source = history["result_file"]
            with (project / val_source).open("r", encoding="utf-8-sig", newline="") as stream:
                val = next(item for item in csv.DictReader(stream) if int(item["selected_features"]) == dimension)
            selection_seconds = history["feature_selection_seconds"]
        else:
            val_source = baselines_path.relative_to(project).as_posix()
            val = baseline[key]
            selection_seconds = None
        inference_rows.append({
            "method": name, "feature_count": dimension,
            "one_time_TRAIN_mrmr_selection_seconds": selection_seconds,
            "VAL_KNN_prediction_seconds": val["KNN_prediction_seconds"],
            "VAL_KNN_seconds_per_image": val["KNN_seconds_per_VAL_image"],
            "TEST_KNN_prediction_seconds": row["prediction_seconds"],
            "TEST_KNN_seconds_per_image": row["seconds_per_TEST_image"],
            "VAL_timing_source": val_source,
        })
    _atomic_csv(staging / "inference_timing.csv", inference_rows)


def _generate_report_outputs(project: Path, staging: Path, rows: list[dict]) -> None:
    """Build official tables/plots only after every locked TEST result exists."""
    import matplotlib.pyplot as plt
    _atomic_csv(staging / "final_val_vs_test.csv", rows)
    names = [row["method"] for row in rows]
    positions = np.arange(len(names))
    for filename, val_key, test_key, title in (
        ("final_val_vs_test_accuracy.png", "VAL_accuracy", "TEST_accuracy", "VAL vs TEST accuracy"),
        ("final_val_vs_test_macro_f1.png", "VAL_macro_F1", "TEST_macro_F1", "VAL vs TEST macro-F1"),
    ):
        figure, axis = plt.subplots(figsize=(11, 6))
        axis.bar(positions - 0.2, [row[val_key] for row in rows], width=0.4, label="VAL")
        axis.bar(positions + 0.2, [row[test_key] for row in rows], width=0.4, label="TEST")
        axis.set_xticks(positions, names, rotation=35, ha="right")
        axis.set_ylim(0, 1)
        axis.set_title(title)
        axis.legend()
        figure.tight_layout()
        figure.savefig(staging / filename, dpi=180)
        plt.close(figure)

    grids = {}
    for method, relative in VAL_GRID_SOURCES.items():
        with (project / relative).open("r", encoding="utf-8-sig", newline="") as stream:
            grids[method] = [row for row in csv.DictReader(stream) if row.get("vocabulary_size", "200") == "200"]
    for metric, label, filename in (
        ("VAL_accuracy", "Accuracy", "knn_val_accuracy_vs_k.png"),
        ("VAL_macro_F1", "Macro-F1", "knn_val_macro_f1_vs_k.png"),
    ):
        figure, axes = plt.subplots(1, len(grids), figsize=(12, 4), layout="constrained")
        for axis, (method, grid) in zip(axes, grids.items()):
            for distance in ("euclidean", "cosine"):
                points = sorted(
                    (row for row in grid if row["distance"] == distance), key=lambda row: int(row["K"])
                )
                axis.plot([int(row["K"]) for row in points], [float(row[metric]) for row in points],
                          marker="o", label=distance)
            axis.set(title=method, xlabel="K", ylabel=f"VAL {label}", xticks=(3, 5, 9, 15))
            axis.grid(alpha=0.25)
            axis.legend()
        figure.savefig(staging / filename, dpi=180)
        plt.close(figure)

    with (project / "results/mrmr_independent_summary.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        mrmr_rows = list(csv.DictReader(stream))
    methods = sorted({row["method"] for row in mrmr_rows})
    for metric, label, filename in (
        ("VAL_accuracy", "Accuracy", "independent_mrmr_accuracy_vs_features.png"),
        ("VAL_macro_F1", "Macro-F1", "independent_mrmr_macro_f1_vs_features.png"),
    ):
        figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
        for method in methods:
            points = sorted(
                (row for row in mrmr_rows if row["method"] == method), key=lambda row: int(row["selected_features"])
            )
            axis.plot([int(row["selected_features"]) for row in points], [float(row[metric]) for row in points],
                      marker="o", label=method)
        axis.set(title=f"Independent mRMR VAL {label}", xlabel="Selected features",
                 ylabel=f"VAL {label}", xticks=(20, 50, 100), ylim=(0, 1))
        axis.legend()
        axis.grid(alpha=0.25)
        figure.savefig(staging / filename, dpi=180)
        plt.close(figure)
    for relative in (
        "results/mrmr_independent_summary.csv", "results/mrmr_full_feature_baselines_val.csv",
        "results/mrmr_independent_metadata.json", "results/preprocessing_ablation_lbp_val.csv",
        "results/preprocessing_ablation_lbp_metadata.json",
    ):
        shutil.copy2(project / relative, staging / Path(relative).name)
    figure_dir = Path("preprocessing_ablation_visualizations")
    (staging / figure_dir).mkdir(exist_ok=True)
    for filename in ("preprocessing_examples.png", "preprocessing_histograms.png",
                     "preprocessing_val_accuracy.png", "preprocessing_results_table.png"):
        relative = figure_dir / filename
        shutil.copy2(project / "results" / relative, staging / relative)
    _write_timing_tables(project, staging, rows)


def run_final_evaluation(project_dir: Path | str, *, enabled: bool, batch_size: int = 128) -> Path:
    """Run the locked one-time evaluation; disabled unless explicitly enabled."""
    if enabled is not True:
        raise PermissionError("Final TEST evaluation is disabled")
    project = Path(project_dir).resolve()
    preflight = run_preflight(project)
    if not preflight["passed"]:
        raise RuntimeError("Preflight failed; final TEST evaluation is forbidden")
    config = load_locked_config(project / LOCKED_CONFIG)
    final_dir = project / FINAL_DIRECTORY
    staging = project / STAGING_DIRECTORY
    if final_dir.exists():
        raise FileExistsError(f"Final results already exist: {final_dir}")
    staging.mkdir(parents=True, exist_ok=True)
    run_lock = {"locked_config_sha256": sha256_file(project / LOCKED_CONFIG), "methods": list(config["methods"])}
    lock_path = staging / "run_lock.json"
    if lock_path.exists():
        with lock_path.open("r", encoding="utf-8") as stream:
            if json.load(stream) != run_lock:
                raise RuntimeError("Existing staging directory belongs to a different locked run")
    else:
        atomic_json(lock_path, run_lock)

    rows = []
    features = project / "features"
    for name, item in config["methods"].items():
        method_json = staging / f"{name}.json"
        confusion_npy = staging / f"confusion_matrix_{name}.npy"
        confusion_png = staging / f"confusion_matrix_{name}.png"
        if method_json.exists() and confusion_npy.exists() and confusion_png.exists():
            with method_json.open("r", encoding="utf-8") as stream:
                rows.append(json.load(stream))
            continue
        key = item["feature_key"]
        X_train = np.load(features / f"X_train_{key}.npy", allow_pickle=False)
        y_train = np.load(features / f"y_train_{key}.npy", allow_pickle=False)
        X_test = np.load(features / f"X_test_{key}.npy", allow_pickle=False)
        y_test = np.load(features / f"y_test_{key}.npy", allow_pickle=False)
        if "selected_indices_source" in item:
            indices = load_mrmr_indices(project, item)
            X_train = apply_saved_mrmr_columns(X_train, indices, source_feature_count=item["source_feature_count"])
            X_test = apply_saved_mrmr_columns(X_test, indices, source_feature_count=item["source_feature_count"])
        mean, std = fit_standardizer(X_train)
        train_scaled = transform_standardizer(X_train, mean, std)
        test_scaled = transform_standardizer(X_test, mean, std)
        started = time.perf_counter()
        predictions = _predict_batched(train_scaled, y_train, test_scaled, distance=item["distance"], k=item["K"], batch_size=batch_size)
        elapsed = time.perf_counter() - started
        matrix = confusion_matrix_fixed(y_test, predictions, config["class_label_order"])
        result = {
            "method": name, "feature_count": item["feature_count"], "K": item["K"],
            "distance": item["distance"], "VAL_accuracy": item["VAL_accuracy"],
            "VAL_macro_F1": item["VAL_macro_F1"],
            "TEST_accuracy": float(np.trace(matrix) / matrix.sum()),
            "TEST_macro_F1": _macro_f1(matrix), "prediction_seconds": elapsed,
            "seconds_per_TEST_image": elapsed / len(y_test), "standardizer_fit_split": "TRAIN",
        }
        temporary = staging / f"confusion_matrix_{name}.tmp.npy"
        np.save(temporary, matrix)
        os.replace(temporary, confusion_npy)
        _save_confusion_png(confusion_png, matrix, config["class_names"], name)
        atomic_json(method_json, result)
        rows.append(result)

    _generate_report_outputs(project, staging, rows)
    from matplotlib import __version__ as matplotlib_version

    atomic_json(staging / "reproducibility_metadata.json", {
        "locked_config_sha256": sha256_file(project / LOCKED_CONFIG),
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
        "matplotlib": matplotlib_version,
        "knn_batch_size": batch_size, "split_rows": {**EXPECTED_ROWS, "val": 736},
        "standardization": config["standardization"], "voting": config["voting"],
        "ranking_sha256": {
            item["selected_indices_source"]: sha256_file(project / item["selected_indices_source"])
            for item in config["methods"].values() if "selected_indices_source" in item
        },
        "split_index_sha256": {
            split: index_sha256(np.load(project / f"splits/{split}_indices.npy", allow_pickle=False))
            for split in ("train", "val", "test")
        },
        "knn_validation_source_sha256": {
            relative: sha256_file(project / relative) for relative in VAL_GRID_SOURCES.values()
        },
        "timing_notes": {
            "extraction_timing": "Historical component measurements from the original extraction runs.",
            "color": "No Color timing export was available for an end-to-end handcrafted estimate.",
            "sift_bovw_200": "Historical histogram encoding from cached descriptors. Full descriptor extraction timing unavailable.",
            "prediction": "Distance calculation and voting on pre-standardized features. Excludes extraction and scaling.",
        },
        "test_used_for_tuning": False, "mrmr_refit": False,
        "official_all_3176_included": False, "class_label_order": list(range(37)),
    })
    os.replace(staging, final_dir)
    return final_dir

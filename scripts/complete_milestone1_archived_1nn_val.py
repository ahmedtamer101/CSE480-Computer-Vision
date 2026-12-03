"""Fill missing Table 1.2 VAL evidence on the original versions of the caches."""

import argparse
import csv
import platform
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_info, threadpool_limits

from milestone1_revision_common import (
    FEATURES, LOCK_SHA256, RESULTS, ROOT, SETS, digest, load_feature,
    official_rows, require_cached_labels, verify_archived_array, write_json,
)

sys.path.insert(0, str(ROOT / "src"))
from cse480.knn import fit_standardizer, predict_1nn, transform_standardizer


OUTPUT = RESULTS / "milestone1_archived_cache_1nn_v1"
BATCH_SIZE = 128


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    args = parser.parse_args()
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    ordered = official_rows(args.annotations, ("train", "val"))
    labels = {split: np.asarray([label for _, label in rows], dtype=np.int64)
              for split, rows in ordered.items()}
    rows = []
    hashes = {}
    for key, width in SETS.items():
        if key == "color":
            continue  # Notebook 02 already stores the Color baseline.
        vectors = {}
        for split in labels:
            path = FEATURES / f"X_{split}_{key}.npy"
            verify_archived_array(path)
            label_path = FEATURES / f"y_{split}_{key}.npy"
            require_cached_labels(label_path, labels[split])
            vectors[split] = load_feature(path, split, width)
            for artifact in (path, label_path):
                hashes[artifact.relative_to(ROOT).as_posix()] = digest(artifact)
        started = perf_counter()
        mean, std = fit_standardizer(vectors["train"])
        train, val = (transform_standardizer(vectors[split], mean, std) for split in ("train", "val"))
        scaling_seconds = perf_counter() - started
        with threadpool_limits(limits=1, user_api="blas"):
            started = perf_counter()
            prediction = np.concatenate([
                predict_1nn(train, labels["train"], val[i:i+BATCH_SIZE])
                for i in range(0, len(val), BATCH_SIZE)
            ])
            elapsed = perf_counter() - started
            blas = threadpool_info()
        accuracy = float(accuracy_score(labels["val"], prediction))
        f1 = float(f1_score(labels["val"], prediction, labels=np.arange(37), average="macro", zero_division=0))
        if key == "lbp" and (accuracy != 0.125 or not np.isclose(f1, .118632, rtol=0, atol=5e-7)):
            raise ValueError("Archived LBP baseline did not reproduce in this environment")
        kind = "baseline verification" if key == "lbp" else "previously missing VAL evidence"
        rows.append({
            "feature_key": key, "features": width, "classifier": "archived 1-NN euclidean",
            "VAL_accuracy": accuracy, "VAL_macro_F1": f1,
            "fit_and_transform_s": scaling_seconds, "prediction_s": elapsed,
            "prediction_s_per_VAL_image": elapsed / len(val), "role": kind,
        })
        print(f"{key}: {accuracy:.4%}, macro-F1 {f1:.6f}; {kind}", flush=True)
    with tempfile.TemporaryDirectory(dir=RESULTS, prefix=".one_nn_") as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        with (stage / "one_nn_val.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_json(stage / "reproducibility.json", {
            "scope": "Archived representation and existing cse480.knn, new VAL evidence only",
            "locked_config_sha256": LOCK_SHA256,
            "numpy": np.__version__, "python": sys.version, "platform": platform.platform(),
            "processor": platform.processor(), "BLAS": blas, "query_batch": BATCH_SIZE,
            "standardizer_fit": "TRAIN only", "annotation_archive_sha256": digest(args.annotations),
            "ordered_split_sha256": {split: digest(ROOT / f"splits/{split}_indices.npy") for split in labels},
            "label_verification": "Each cached ordered label array matches official Oxford split records",
            "test_arrays_loaded": False, "test_metrics_executed": False, "inputs_sha256": hashes,
            "classifier_source_sha256": digest(ROOT / "src/cse480/knn.py"),
        })
        stage.rename(OUTPUT)


if __name__ == "__main__":
    main()

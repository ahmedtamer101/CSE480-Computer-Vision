"""Build versioned TRAIN/VAL LBP and composite features from Oxford images."""

import argparse
import csv
from io import BytesIO
from pathlib import Path, PurePosixPath
import platform
import sys
import tarfile
import tempfile
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, __version__ as pillow_version
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from milestone1_revision_common import (
    ANNOTATION_MD5, FEATURES, IMAGES_MD5, REVISION, ROOT, ROWS, SETS, digest, load_feature, official_rows,
    read_json, verify_archived_array, write_json,
)

sys.path.insert(0, str(ROOT / "src"))
from cse480.feature_combination import ALL_FEATURE_ORDER, HANDCRAFTED_ORDER, build_combined_dictionary
from cse480.knn import fit_standardizer, transform_standardizer
from cse480.knn_v2 import Neighbors
from cse480.lbp import extract_lbp_features
from cse480.lbp_v2 import extract_lbp_features_v2, make_lbp_feature_dictionary_v2
from cse480.preprocessing_ablation import ABLATION_CONFIGS, preprocess_for_lbp_ablation

OUT = FEATURES / REVISION


def image_stream(path, wanted):
    """Stream matching JPEG members in archive order without extracting to disk."""
    found = set()
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            filename = PurePosixPath(member.name).name
            image_id = PurePosixPath(filename).stem
            if not filename.endswith(".jpg") or image_id not in wanted:
                continue
            if image_id in found:
                raise ValueError(f"Duplicate JPEG for {image_id}")
            found.add(image_id)
            with archive.extractfile(member) as stream:
                with Image.open(BytesIO(stream.read())) as image:
                    rgb = np.asarray(image.convert("RGB"))
            yield image_id, rgb
    if found != set(wanted):
        raise FileNotFoundError(f"Images missing from archive: {sorted(set(wanted) - found)[:15]}")


def transform(rgb, config):
    if config["key"] == "intensity_normalization":
        baseline = preprocess_for_lbp_ablation(rgb, "baseline_128").astype(np.float64)
        std = baseline.std()
        return (baseline - baseline.mean()) / std if std > 0 else np.zeros_like(baseline)
    return preprocess_for_lbp_ablation(rgb, config["key"])


def extract(archive, ordered, configs):
    x = {split: {item["key"]: np.empty((ROWS[split], 170), dtype=np.float32) for item in configs}
         for split in ordered}
    flags = {split: {item["key"]: [0.0, 0.0] for item in configs} for split in ordered}
    locations = {image_id: (split, i) for split, rows in ordered.items()
                 for i, (image_id, _) in enumerate(rows)}
    legacy = {}
    for split in ordered:
        path = FEATURES / f"X_{split}_lbp.npy"
        verify_archived_array(path)
        legacy[split] = load_feature(path, split, 170)
    legacy_reproduced = dict.fromkeys(ordered, 0)
    changed = dict.fromkeys(ordered, 0)
    preview = None
    for processed, (image_id, rgb) in enumerate(image_stream(archive, locations), start=1):
        split, i = locations[image_id]
        if split == "train" and i == 0:
            preview = (image_id, rgb.copy())
        for config in configs:
            key = config["key"]
            started = perf_counter()
            prepared = transform(rgb, config)
            features_at = perf_counter()
            vector = extract_lbp_features_v2(prepared)
            ended = perf_counter()
            x[split][key][i] = vector
            flags[split][key][0] += features_at - started
            flags[split][key][1] += ended - features_at
            if key == "baseline_128":
                legacy_reproduced[split] += int(np.array_equal(extract_lbp_features(prepared), legacy[split][i]))
                changed[split] += int(not np.array_equal(vector, legacy[split][i]))
        if processed % 500 == 0:
            print(f"Read {processed:,}/{len(locations):,} original images", flush=True)
    return x, flags, legacy_reproduced, changed, preview


def choose_preprocessing(vectors, ordered):
    y_train, y_val = (np.asarray([label for _, label in ordered[split]], dtype=np.int64)
                      for split in ("train", "val"))
    scores = {}
    with threadpool_limits(limits=1, user_api="blas"):
        for item in ABLATION_CONFIGS:
            key = item["key"]
            mean, std = fit_standardizer(vectors["train"][key])
            x_train = transform_standardizer(vectors["train"][key], mean, std)
            x_val = transform_standardizer(vectors["val"][key], mean, std)
            model = Neighbors(x_train, y_train, "euclidean")
            timer = perf_counter()
            pred = model.predict(x_val, 1)
            elapsed = perf_counter() - timer
            scores[key] = {
                "VAL_accuracy": float(accuracy_score(y_val, pred)),
                "VAL_macro_F1": float(f1_score(y_val, pred, labels=np.arange(37), average="macro",
                                              zero_division=0)),
                "prediction_s": elapsed,
            }
    winner = max(scores, key=lambda key: (scores[key]["VAL_accuracy"], scores[key]["VAL_macro_F1"]))
    return winner, scores


def save_preprocessing_figures(stage, preview):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    image_id, rgb = preview
    variants = [(item["key"], item["display_name"], transform(rgb, item)) for item in ABLATION_CONFIGS]
    figures = stage / "figures"
    figures.mkdir()
    fig, axes = plt.subplots(2, 5, figsize=(13, 6), layout="constrained")
    axes.flat[0].imshow(rgb)
    axes.flat[0].set_title("Original RGB")
    for ax, (key, label, image) in zip(axes.flat[1:], variants, strict=True):
        limits = {} if key == "intensity_normalization" else {"vmin": 0, "vmax": 255}
        ax.imshow(image, cmap="gray", **limits)
        ax.set_title(label, fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(f"Oxford-IIIT Pet TRAIN example: {image_id}", fontsize=13)
    fig.savefig(figures / "preprocessing_before_after.png", dpi=175)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(11, 8), layout="constrained")
    baseline = variants[0][2].ravel()
    for ax, (key, label, image) in zip(axes.flat, variants, strict=True):
        values = image.ravel()
        if key == "intensity_normalization":
            ax.hist(values, bins=40, weights=np.full(values.size, 1/values.size), color="#b85a33")
            ax.set_xlabel("Z-score (compare with baseline panel)")
        else:
            bins = np.linspace(0, 256, 33)
            if key != "baseline_128":
                ax.hist(baseline, bins=bins, weights=np.full(baseline.size, 1/baseline.size),
                        histtype="step", color="#233b50", linewidth=1.2, label="Baseline")
            ax.hist(values, bins=bins, weights=np.full(values.size, 1/values.size),
                    color="#5a8eaa", alpha=.65, label="Shown variant")
            ax.set(xlim=(0, 256), xlabel="Intensity (0–255)")
        ax.set(title=label, ylabel="Fraction of pixels")
    fig.suptitle(f"TRAIN preprocessing histograms: {image_id}\n"
                 "Blue: shown variant · Navy outline: 128×128 baseline · Orange: z-scores",
                 fontsize=12)
    fig.savefig(figures / "preprocessing_histograms_by_units.png", dpi=175)
    plt.close(fig)
    return image_id


def write_split(stage, split, selected, feature_sets, rows):
    paths = {}
    labels = np.asarray([label for _, label in rows], dtype=np.int64)
    lbp = feature_sets[selected]
    np.save(stage / f"y_{split}.npy", labels, allow_pickle=False)
    np.save(stage / f"X_{split}_lbp.npy", lbp, allow_pickle=False)
    paths["lbp"] = lbp
    for name in ALL_FEATURE_ORDER:
        if name != "lbp":
            path = FEATURES / f"X_{split}_{name}.npy"
            verify_archived_array(path)
            paths[name] = load_feature(path, split, SETS[name])
    for name, order in (("all_handcrafted", HANDCRAFTED_ORDER), ("all_features", ALL_FEATURE_ORDER)):
        combined = np.concatenate([paths[key] for key in order], axis=1)
        assert combined.shape == (ROWS[split], SETS[name])
        np.save(stage / f"X_{split}_{name}.npy", combined, allow_pickle=False)
    if split != "test":
        subdir = stage / "preprocessing"
        subdir.mkdir(exist_ok=True)
        for key, vectors in feature_sets.items():
            if key != selected:
                np.save(subdir / f"X_{split}_lbp_{key}.npy", vectors, allow_pickle=False)
    with (stage / f"{split}_row_manifest.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("matrix_row", "oxford_image_id", "class_id"))
        writer.writerows((i, image, label) for i, (image, label) in enumerate(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--fastai-mirror", action="store_true",
                        help="Accept a repack only if every original split LBP cache row reproduces exactly")
    parser.add_argument("--test-cache-only", action="store_true",
                        help="After the revision is VAL-locked, build required TEST feature caches only")
    args = parser.parse_args()
    if args.test_cache_only:
        val_lock = ROOT / "results" / REVISION / "validation_lock.json"
        if not val_lock.is_file():
            raise FileNotFoundError("Lock versioned settings on VAL before building the TEST cache")
        locked = read_json(val_lock)
        if locked["revision_feature_manifest_sha256"] != digest(OUT / "feature_manifest.json"):
            raise ValueError("The VAL lock does not match the feature version")
        selected = read_json(OUT / "feature_manifest.json")["preprocessing_selected_on_VAL"]
    destination = OUT / "test_only" if args.test_cache_only else OUT
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    images_md5 = digest(args.images, "md5")
    if images_md5 != IMAGES_MD5 and not args.fastai_mirror:
        raise ValueError("Image archive does not match the official Oxford download")
    cv2.setNumThreads(1)
    ordered = official_rows(args.annotations, ("test",) if args.test_cache_only else ("train", "val"))
    configs = tuple(item for item in ABLATION_CONFIGS if item["key"] == selected) if args.test_cache_only else ABLATION_CONFIGS
    if args.fastai_mirror and args.test_cache_only and selected != "baseline_128":
        configs = (ABLATION_CONFIGS[0], *configs)
    vectors, timings, reproduced, changed, preview = extract(args.images, ordered, configs)
    if images_md5 != IMAGES_MD5 and any(reproduced[split] != ROWS[split] for split in ordered):
        raise ValueError(f"Repack did not reproduce every original legacy LBP row exactly: {reproduced}")
    if not args.test_cache_only:
        selected, ablation_scores = choose_preprocessing(vectors, ordered)
        print(f"Selected LBP preprocessing on VAL: {selected}", flush=True)
    dictionary = make_lbp_feature_dictionary_v2()
    preprocessing = next(item for item in ABLATION_CONFIGS if item["key"] == selected)
    for feature in dictionary["features"]:
        feature["preprocessing"] = preprocessing["processing_order"]
        feature["resolution"] = [preprocessing["size"]] * 2
        feature["parameters"]["preprocessing_key"] = selected
    with tempfile.TemporaryDirectory(dir=FEATURES, prefix=".lbp_v2_") as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        for split, rows in ordered.items():
            write_split(stage, split, selected, vectors[split], rows)
        if not args.test_cache_only:
            preview_id = save_preprocessing_figures(stage, preview)
            write_json(stage / "feature_dictionary_lbp.json", dictionary)
            original = {key: read_json(FEATURES / f"feature_dictionary_{key}.json")
                        for key in ALL_FEATURE_ORDER if key != "lbp"}
            for key in ("hog", "hog_pooled"):
                dictionary_hog = original[key]
                for entry in dictionary_hog["features"]:
                    center = int(entry["name"].rsplit("_", 1)[-1]) * 20
                    prefix = entry["how_computed"].split("orientation bin", 1)[0]
                    entry["how_computed"] = (
                        f"{prefix}orientation vote centered at {center} degrees; "
                        "linearly shared between adjacent centers modulo 180"
                    )
                    entry["parameters"]["orientation_center_degrees"] = center
                write_json(stage / f"feature_dictionary_{key}.json", dictionary_hog)
            source = {**original, "lbp": dictionary}
            for key, order in (("all_handcrafted", HANDCRAFTED_ORDER), ("all_features", ALL_FEATURE_ORDER)):
                write_json(stage / f"feature_dictionary_{key}.json", build_combined_dictionary(key, order, source))
        write_json(stage / "feature_manifest.json", {
            "image_archive_md5": images_md5, "image_archive_sha256": digest(args.images),
            "annotation_archive_md5": ANNOTATION_MD5, "annotation_archive_sha256": digest(args.annotations),
            "archive_verification": "Oxford published archive MD5" if images_md5 == IMAGES_MD5
                                    else "FastAI repack; independently matched every archived LBP feature row exactly",
            "ordered_split_file_sha256": {split: digest(ROOT / f"splits/{split}_indices.npy") for split in ordered},
            "archived_lbp_rows_reproduced": reproduced, "v2_rows_differ_from_archived": changed,
            "legacy_baseline_row_checks_run": any(item["key"] == "baseline_128" for item in configs),
            "preprocessing_selected_on_VAL": selected,
            "preprocessing_VAL_rule": "accuracy, then macro-F1, stable ablation order for exact ties",
            "preprocessing_VAL_scores": None if args.test_cache_only else ablation_scores,
            "illustration_TRAIN_image_id": None if args.test_cache_only else preview_id,
            "phase": "TEST cache only, no predictions" if args.test_cache_only else "TRAIN and VAL features only",
            "timing": {split: {key: {"preprocessing_total_s": p, "lbp_extraction_total_s": e, "images": ROWS[split]}
                               for key, (p, e) in stats.items()} for split, stats in timings.items()},
            "timing_scope": "per-image processing excluding JPEG decode and file I/O; historical stages separate",
            "opencv": cv2.__version__, "pillow": pillow_version, "numpy": np.__version__,
            "platform": platform.platform(), "processor": platform.processor(),
            "source_sha256": {name: digest(ROOT / name) for name in (
                "src/cse480/lbp_v2.py", "src/cse480/lbp.py", "src/cse480/preprocessing.py",
                "src/cse480/preprocessing_ablation.py", "scripts/build_milestone1_lbp_v2.py")},
            "files_sha256": {p.relative_to(stage).as_posix(): digest(p) for p in sorted(stage.rglob("*")) if p.is_file()},
        })
        stage.rename(destination)
    print(f"Saved {destination}. Legacy bit-identical rows {reproduced}; changed rows {changed}.", flush=True)


if __name__ == "__main__":
    main()

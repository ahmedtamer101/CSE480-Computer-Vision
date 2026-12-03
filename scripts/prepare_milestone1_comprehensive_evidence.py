"""Build Stage A submission tables and figures from verified cached evidence."""

import argparse
from collections import Counter
from pathlib import Path
import platform
import tempfile
from time import perf_counter

import cv2
import matplotlib
import numpy as np

from build_milestone1_lbp_v2 import image_stream
from milestone1_comprehensive_common import FEATURES, FEATURE_OUT, ROOT, RESULTS, REVISION, VAL_OUT, WIDTHS, digest, read_json
from milestone1_revision_common import IMAGES_MD5, official_rows, write_json
from prepare_milestone1_review_assets import SETS, plot_val_grids
from run_milestone1_comprehensive_val import NOT_SCORED
from run_milestone1_supplementary_test import preflight
from run_milestone1_val_v2 import peak_resident_bytes, read_csv, write_csv
from cse480.color import extract_color_features
from cse480.glcm_v3 import extract_glcm_features_v3
from cse480.hog import extract_pooled_hog_features, extract_standard_hog_features, preprocess_rgb_image
from cse480.lbp_v2 import extract_lbp_features_v2
from cse480.preprocessing import histogram_equalization

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {key: title for title, key, _, _ in SETS}


def write_main_tables(stage, lock):
    lookup = {case["case_id"]: case for case in lock["cases"]}
    preprocessing = read_csv(RESULTS / REVISION / "preprocessing_ablation_val.csv")
    winner = read_json(FEATURE_OUT / "feature_manifest.json")["lbp_preprocessing"]
    write_csv(stage / "table_1_1_preprocessing.csv", [
        {**row, "selected_on_VAL": row["configuration_key"] == winner, "provenance": REVISION} for row in preprocessing])
    rows = []
    for key, width in WIDTHS.items():
        one, knn = (lookup[f"{key}__{variant}"] for variant in ("1nn", "knn"))
        rows.append({"feature_key": key, "representation": NAMES[key], "features": width,
                     "1NN_VAL_accuracy": one["VAL_accuracy"], "1NN_VAL_macro_F1": one["VAL_macro_F1"],
                     "tuned_K": knn["K"], "tuned_distance": knn["distance"],
                     "KNN_VAL_accuracy": knn["VAL_accuracy"], "KNN_VAL_macro_F1": knn["VAL_macro_F1"],
                     "1NN_TEST_accuracy": NOT_SCORED, "1NN_TEST_macro_F1": NOT_SCORED,
                     "KNN_TEST_accuracy": NOT_SCORED, "KNN_TEST_macro_F1": NOT_SCORED,
                     "confusion_matrix_status": NOT_SCORED})
    write_csv(stage / "table_1_2_feature_sets.csv", rows)
    grid = read_csv(VAL_OUT / "knn_grid_val.csv")
    for row in grid:
        winner = lookup[f"{row['feature_key']}__knn"]
        row["selected_on_VAL"] = (int(row["K"]), row["distance"]) == (winner["K"], winner["distance"])
        row["TEST_accuracy"] = NOT_SCORED if row["selected_on_VAL"] else "Outside selected-setting TEST scope"
    write_csv(stage / "table_1_3_knn_grid.csv", grid)
    mrmr = read_csv(VAL_OUT / "mrmr_val.csv")
    rankings = read_json(VAL_OUT / "rankings.json")
    for row in mrmr:
        ranking = rankings[row["feature_key"]]
        selected = ranking["subsets"][row["selected_features"]]
        counts = Counter(entry["source_descriptor"] for entry in selected)
        row["source_feature_count"] = ranking["feature_count"]
        row["selected_feature_groups"] = ", ".join(f"{name}: {count}" for name, count in sorted(counts.items()))
        row["ranking_status"] = ranking["status"]
        row["best_k_on_VAL"] = ranking["best_k_on_VAL"]
        row["TEST_accuracy"] = row["TEST_macro_F1"] = NOT_SCORED
    write_csv(stage / "table_1_4_mrmr.csv", mrmr)
    return grid, mrmr


def sample_handcrafted(images, annotations):
    if digest(images, "md5") != IMAGES_MD5:
        raise ValueError("Expected the official Oxford JPEG archive")
    train = official_rows(annotations, ("train",))["train"]
    ids = [image for image, _ in train[:33]]
    cv2.setNumThreads(1)
    decoded = dict(image_stream(images, ids))
    timings = []
    for row, image_id in enumerate(ids):
        rgb = decoded[image_id]
        start = perf_counter()
        color = extract_color_features(rgb)
        gray = preprocess_rgb_image(rgb)
        lbp = extract_lbp_features_v2(histogram_equalization(gray))
        glcm = extract_glcm_features_v3(gray)
        hog, pooled = extract_standard_hog_features(gray), extract_pooled_hog_features(gray)
        result = np.concatenate((color, lbp, glcm, hog, pooled))
        elapsed = perf_counter() - start
        if result.shape != (2216,):
            raise ValueError("Handcrafted benchmark width mismatch")
        if row:
            timings.append({"train_row": row, "image_id": image_id, "wall_s": elapsed})
    return timings


def cost_table(stage, hand, grid, mrmr):
    rows = []
    env = f"{platform.platform()} / {platform.processor()}"
    manifest = read_json(FEATURE_OUT / "feature_manifest.json")

    def add(section, feature, scope, source, *, split="", images="", total="", per_image="", peak="", device="", status="Measured"):
        rows.append(dict(section=section, feature=feature, split=split, images=images, total_s=total,
                         seconds_per_image=per_image, peak_resident_bytes=peak, device=device,
                         status=status, scope=scope, source=source))

    for split, excerpt in manifest["GLCM_timing"].items():
        for field in ("preprocessing_s", "descriptor_s"):
            add(field, "GLCM-48", manifest["time_scope"], "versioned feature manifest", split=split,
                images=excerpt["images"], total=excerpt[field], per_image=excerpt[field]/excerpt["images"], device=env)
    lbp = read_json(FEATURES / REVISION / "feature_manifest.json")
    for split, variants in lbp["timing"].items():
        entry = variants[lbp["preprocessing_selected_on_VAL"]]
        for field in ("preprocessing_total_s", "lbp_extraction_total_s"):
            add(field, "LBP", "Version 2 selected preprocessing/descriptor", f"{REVISION} feature manifest", split=split,
                images=entry["images"], total=entry[field], per_image=entry[field]/entry["images"], device=env)
    previous_cost = RESULTS / "milestone1_train_cost_v2" / "train_extraction_by_image.csv"
    sample = read_csv(previous_cost)
    for title, field in (("Color preprocessing and extraction", "color_preprocess_and_extract_s"),
                         ("SIFT preprocessing", "sift_preprocess_s"), ("SIFT detection and descriptors", "sift_keypoint_and_descriptor_s")):
        total = sum(float(row[field]) for row in sample)
        add("extraction", title, "Prior 32-image original TRAIN sample with the unchanged extractor",
            previous_cost.relative_to(ROOT).as_posix(), split="train", images=len(sample), total=total,
            per_image=total/len(sample), device="Intel Core i7-13650HX / Windows")
    for row in read_csv(RESULTS / "final_test_evaluation/extraction_timing.csv"):
        if row["status"] == "recorded" and row["component"] not in {"LBP", "GLCM"}:
            add("historical extraction", row["component"], row["stage"], row["source"], split=row["split"],
                images=row["images"], total=row["recorded_total_seconds"],
                per_image=row["recorded_mean_seconds_per_image"], device=row["device"] or "Unavailable")
    total = sum(row["wall_s"] for row in hand)
    add("extraction", "Handcrafted-2216", "32 decoded original TRAIN RGB inputs, one unmeasured warmup, one OpenCV thread; shared grayscale resize",
        "handcrafted_2216_sample.csv", split="train", images=len(hand), total=total, per_image=total/len(hand), device=env)
    for row in read_csv(VAL_OUT / "one_nn_val.csv"):
        add("1-NN inference", row["feature_key"], f"Euclidean, K=1; {row['measurement_source']}",
            "one_nn_val.csv", split="val", images=736, total=row["prediction_s"], per_image=row["prediction_s_per_VAL_image"], device=env)
    for row in grid:
        add("KNN inference", row["feature_key"], f"{row['distance']}, K={row['K']}; {row['measurement_source']}",
            "knn_grid_val.csv", split="val", images=736, total=row["prediction_s"], per_image=row["prediction_s_per_VAL_image"], device=env)
    for row in mrmr:
        add("mRMR inference", row["feature_key"], f"Prefix {row['selected_features']}; {row['measurement_source']}",
            "mrmr_val.csv", split="val", images=736, total=row["prediction_s"], per_image=row["prediction_s_per_VAL_image"], device=env)
    for key, ranking in read_json(VAL_OUT / "rankings.json").items():
        add("mRMR ranking", key, "One shared TRAIN top-100 ranking supplies k=20/50/100", "rankings.json",
            split="train", images=2944, total=ranking["ranking_seconds"],
            device=env if "computed" in ranking["status"] else "Historical; see original provenance")
    for row in read_csv(VAL_OUT / "cost_memory.csv"):
        add("peak resident memory", row["feature_key"], f"Isolated VAL worker process; {row['measurement_source']}",
            "cost_memory.csv", peak=row["peak_process_resident_bytes"], device=env)
    add("peak resident memory", "Stage A evidence process", "Includes imports, decoded sample and report activity",
        "evidence_provenance.json", peak=peak_resident_bytes(), device=env)
    for subject in ("ALL-3184 raw-image end to end", "ViT GPU peak memory", "SIFT-200 same-run detection and encoding"):
        add("unavailable measurement", subject, "No comparable recording in supplied artifacts", "", status="Unavailable")
    add("TEST inference", "30 locked configurations", "Timing will be recorded with supplementary TEST predictions", "",
        split="test", status=NOT_SCORED)
    write_csv(stage / "table_1_5_cost.csv", rows)


def figures(stage, grid, mrmr):
    groups = {name: ("knn_grid_val.csv", [r for r in grid if r["feature_key"] == key]) for key, name in NAMES.items()}
    plot_val_grids(groups, stage, "for the comprehensive Stage A revision")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    ranked = tuple(dict.fromkeys(r["feature_key"] for r in mrmr))
    for ax, key in zip(axes.flat, ranked, strict=True):
        points = [r for r in mrmr if r["feature_key"] == key]
        sizes = [int(r["selected_features"]) for r in points]
        values = [100*float(r["VAL_accuracy"]) for r in points]
        ax.plot(sizes, values, marker="o", color="#336b87")
        ax.set(title=NAMES[key], xlabel="Ranked features retained (k)", ylabel="VAL accuracy (%)", xticks=sizes)
        ax.grid(axis="y", alpha=.25)
    fig.savefig(stage / "mrmr_val_accuracy_four_representations.png", dpi=175)
    plt.close(fig)

    entries = read_csv(FEATURE_OUT / "train_row_manifest.csv")
    example_rows = {}
    for entry in entries:
        example_rows.setdefault(entry["class_id"], entry)
    keys = {"color": FEATURES, "lbp": FEATURES / REVISION, "glcm": FEATURE_OUT}
    arrays = {key: np.load(folder / f"X_train_{key}.npy", mmap_mode="r", allow_pickle=False) for key, folder in keys.items()}
    color_entries = read_json(FEATURES / "feature_dictionary_color.json")["features"]
    bands = {prefix: [e["index"] for e in color_entries if e["name"].startswith(f"{prefix}_hist_")]
             for prefix in ("R", "G", "B", "Hue")}
    fig, axes = plt.subplots(3, 4, figsize=(13, 8), layout="constrained")
    for row, panels in zip(list(example_rows.values())[:3], axes, strict=True):
        index = int(row["matrix_row"])
        for key, color in zip(("R", "G", "B"), ("#b84b4b", "#40865b", "#4271a7"), strict=True):
            panels[0].plot(arrays["color"][index, bands[key]], color=color, label=key)
        panels[0].set(title=row["oxford_image_id"], xlabel="RGB histogram bin", ylabel="Fraction")
        panels[0].legend(fontsize=7)
        hue = arrays["color"][index, bands["Hue"]]
        panels[1].bar(range(len(hue)), hue, color="#8464a3")
        panels[1].set(title="Hue histogram", xlabel="Hue bin")
        panels[2].bar(range(10), arrays["lbp"][index, :10], color="#336b87")
        panels[2].set(title="Equalized global RIU2 LBP", xlabel="Pattern bin")
        stats = ("Contrast", "Dissimilarity", "Homogeneity", "Energy", "Correlation", "Entropy (bits)")
        panels[3].axis("off")
        panels[3].set_title("GLCM at d=1, angle=0°")
        panels[3].table(cellText=[(name, f"{value:.5f}") for name, value in zip(stats, arrays["glcm"][index, :6], strict=True)],
                        cellLoc="left", loc="center", colWidths=(.57, .30)).scale(1, 1.35)
    fig.suptitle("Verified descriptor values from three Oxford TRAIN breeds")
    fig.savefig(stage / "train_glcm_entropy_and_descriptor_examples.png", dpi=175)
    plt.close(fig)

    plot_val_cost(stage, grid, mrmr)


def plot_val_cost(stage, grid, mrmr):
    baseline = read_csv(VAL_OUT / "one_nn_val.csv")
    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    for key in WIDTHS:
        r = [row for row in grid if row["feature_key"] == key]
        plotted = ax.scatter([1e6*float(row["prediction_s_per_VAL_image"]) for row in r],
                             [100*float(row["VAL_accuracy"]) for row in r], label=NAMES[key], alpha=.65)
        for source, marker in ((baseline, "^"), (mrmr, "s")):
            subset = [row for row in source if row["feature_key"] == key]
            ax.scatter([1e6*float(row["prediction_s_per_VAL_image"]) for row in subset],
                       [100*float(row["VAL_accuracy"]) for row in subset], color=plotted.get_facecolors()[0], marker=marker)
    ax.set(xscale="log", xlabel="KNN inference (µs per VAL query)", ylabel="VAL accuracy (%)", ylim=(0, 100))
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1, .5))
    ax.text(.02, .97, "Circles: KNN grid   Triangles: 1-NN   Squares: mRMR", transform=ax.transAxes, va="top", fontsize=8)
    fig.savefig(stage / "knn_val_accuracy_vs_cost.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    args = parser.parse_args()
    target = VAL_OUT / "submission_evidence"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    lock_path = VAL_OUT / "validation_lock.json"
    lock = read_json(lock_path)
    preflight(args.annotations, lock)
    with tempfile.TemporaryDirectory(dir=VAL_OUT, prefix=".evidence_") as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        grid, mrmr = write_main_tables(stage, lock)
        hand = sample_handcrafted(args.images, args.annotations)
        write_csv(stage / "handcrafted_2216_sample.csv", hand)
        cost_table(stage, hand, grid, mrmr)
        figures(stage, grid, mrmr)
        write_json(stage / "evidence_provenance.json", {"lock_sha256": digest(lock_path), "test_predictions_executed": False,
                   "producer_sha256": digest(Path(__file__)), "peak_process_resident_bytes": peak_resident_bytes(),
                   "files_sha256": {p.name: digest(p) for p in sorted(stage.iterdir())}})
        stage.rename(target)
    print(f"Saved Stage A tables 1.1–1.5 and figures in {target}; TEST cells await Stage B.")


if __name__ == "__main__":
    main()

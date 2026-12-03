"""Build review figures and a coverage CSV from existing Milestone 1 artifacts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/milestone1_assets"
sys.path.insert(0, str(ROOT / "src"))

from cse480.lbp import compute_uniform_lbp
from cse480.hog import extract_pooled_hog_features
from cse480.sift_bovw import extract_sift_keypoints_and_descriptors


SETS = (
    ("Color", "color", 90, None),
    ("LBP", "lbp", 170, None),
    ("GLCM", "glcm", 40, None),
    ("Standard HOG", "hog", 1764, None),
    ("Pooled HOG", "hog_pooled", 144, None),
    ("All handcrafted", "all_handcrafted", 2208, "handcrafted"),
    ("Frozen ViT-B/16", "vit", 768, "vit"),
    ("SIFT-BoVW-200", "sift_bovw_200", 200, "sift_bovw"),
    ("ALL (concatenated)", "all_features", 3176, None),
)
MISSING = "Required; no authentic saved result found"
UNCONFIRMED = "Scope unconfirmed; no authentic saved result found"
NA = "Not specified by Table 1.4"


def read_rows(relative):
    with (ROOT / relative).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def score(row, split):
    return f"{100 * float(row[f'{split}_accuracy']):.4f}% / {float(row[f'{split}_macro_F1']):.6f}"


def grid_evidence():
    grids = {}
    required = {(distance, k) for distance in ("euclidean", "cosine") for k in (3, 5, 9, 15)}
    for title, key, _, _ in SETS:
        if key == "sift_bovw_200":
            source = "results/knn_grid_sift_bovw_required_val.csv"
            rows = [row for row in read_rows(source) if int(row["vocabulary_size"]) == 200]
        else:
            source = f"results/knn_grid_{key}_val.csv"
            rows = read_rows(source)
        actual = {(row["distance"], int(row["K"])) for row in rows}
        if len(rows) != len(required) or actual != required:
            raise ValueError(f"Incomplete KNN VAL grid: {source}")
        grids[title] = (source, rows)
    return grids


def coverage_rows(grids):
    color_source = "notebooks/CSE480_02_Preprocessing.ipynb"
    notebook = json.loads((ROOT / color_source).read_text(encoding="utf-8-sig"))
    color_output = "".join(
        "".join(output.get("text", [])) for output in notebook["cells"][23]["outputs"]
    )
    color_accuracy = re.search(r"1-NN VAL Accuracy: (\d+\.\d+%)", color_output).group(1)
    color_f1 = re.search(r"1-NN VAL Macro-F1: (\d+\.\d+)", color_output).group(1)
    lbp_source = "results/preprocessing_ablation_lbp_val.csv"
    lbp = next(row for row in read_rows(lbp_source) if row["configuration_key"] == "baseline_128")
    supplement_source = "results/milestone1_archived_cache_1nn_v1/one_nn_val.csv"
    supplement_path = ROOT / supplement_source
    supplement = ({row["feature_key"]: row for row in read_rows(supplement_source)}
                  if supplement_path.is_file() else {})
    final_source = "results/final_test_evaluation/final_val_vs_test.csv"
    final = {row["method"]: row for row in read_rows(final_source)}
    for title, key, width, family in SETS:
        source, grid = grids[title]
        best = max(grid, key=lambda row: (float(row["VAL_accuracy"]), float(row["VAL_macro_F1"])))
        one_nn_val = {
            "color": f"Saved: {color_accuracy} / {color_f1} (notebook precision)",
            "lbp": f"Saved: {score(lbp, 'VAL')} (original unfiltered LBP baseline)",
        }.get(key, MISSING)
        one_nn_source = {"color": f"{color_source} cell 23", "lbp": lbp_source}.get(key)
        if one_nn_source is None and key in supplement:
            one_nn_val = f"Saved: {score(supplement[key], 'VAL')} (archived-cache VAL supplement)"
            one_nn_source = supplement_source
        test = final.get(f"{family}_full")
        yield {
            "Source scope": "PDF p. 3 Tables 1.2 and 1.3",
            "Feature set": title,
            "Features": width,
            "1-NN VAL (accuracy / macro-F1)": one_nn_val,
            "1-NN TEST (accuracy / macro-F1)": MISSING,
            "KNN VAL (accuracy / macro-F1)": f"Saved: 8/8 settings. Best {score(best, 'VAL')}",
            "KNN K / distance": f"{best['K']} / {best['distance']}",
            "KNN TEST (accuracy / macro-F1)": f"Saved: {score(test, 'TEST')}" if test else MISSING,
            "Confusion matrix": (
                f"KNN TEST saved: results/final_test_evaluation/confusion_matrix_{family}_full.npy"
                " and PNG. 1-NN TEST missing." if test else "1-NN and KNN TEST missing"
            ),
            "mRMR coverage": (
                "See independent rows below; user-supplied TA clarification" if family else
                "See legacy ALL rows below; scope confirmation pending" if key == "all_features" else
                "Part of the all-handcrafted block; no separate ranking specified"
            ),
            "Saved sources": " | ".join(path for path in (one_nn_source, source, final_source if test else None) if path),
        }
    groups = (
        ("PDF p. 3 Table 1.4 / legacy exploratory run", "ALL (concatenated)",
         "results/mrmr_all_val.csv", None, "results/mrmr_selected_features.json"),
        *(("User-supplied TA clarification / independent mRMR", title,
            f"results/mrmr_{family}_val.csv", family, f"results/mrmr_{family}_selected_features.json")
          for title, _, _, family in SETS if family),
    )
    for scope, title, source, family, ranking_source in groups:
        for row in read_rows(source):
            k = int(row["selected_features"])
            final_method = f"{family}_mrmr"
            test = final.get(final_method) if family and k == 100 else None
            yield {
                "Source scope": scope,
                "Feature set": f"{title} mRMR-{k}",
                "Features": k,
                "1-NN VAL (accuracy / macro-F1)": NA,
                "1-NN TEST (accuracy / macro-F1)": NA,
                "KNN VAL (accuracy / macro-F1)": f"Saved: {score(row, 'VAL')} (fixed K/distance)",
                "KNN K / distance": f"{row['K']} / {row['distance']}",
                "KNN TEST (accuracy / macro-F1)": (
                    f"Saved: {score(test, 'TEST')}" if test else MISSING if family is None else UNCONFIRMED
                ),
                "Confusion matrix": (
                    f"KNN TEST saved: results/final_test_evaluation/confusion_matrix_{final_method}.npy and PNG"
                    if test else "No saved KNN TEST matrix"
                ),
                "mRMR coverage": f"TRAIN ranking, {k} ranked columns; saved ranking time is for the shared top-100 run",
                "Saved sources": " | ".join(path for path in (source, ranking_source, final_source if test else None) if path),
            }


def plot_val_grids(grids, output=OUT, caption="across nine full feature sets"):
    for metric, label, suffix in (
        ("VAL_accuracy", "VAL accuracy (%)", "accuracy"),
        ("VAL_macro_F1", "VAL macro-F1", "macro_f1"),
    ):
        fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout="constrained")
        for ax, (title, (_, rows)) in zip(axes.flat, grids.items(), strict=True):
            for distance, color, marker in (("euclidean", "#336b87", "o"), ("cosine", "#b85a33", "s")):
                points = sorted((row for row in rows if row["distance"] == distance), key=lambda row: int(row["K"]))
                y = [float(row[metric]) * (100 if metric == "VAL_accuracy" else 1) for row in points]
                ax.plot([int(row["K"]) for row in points], y, color=color, marker=marker, label=distance.title())
            ax.set(title=title, xticks=(3, 5, 9, 15), xlabel="Neighbors (K)", ylabel=label)
            ax.grid(axis="y", alpha=0.25)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"{label} by K and distance {caption}", fontsize=15)
        fig.savefig(output / f"knn_val_{suffix}_all_feature_sets.png", dpi=180)
        plt.close(fig)


def cached_train(name):
    return np.load(ROOT / f"features/X_train_{name}.npy", mmap_mode="r", allow_pickle=False)


def draw_pooled_hog(ax, values, title):
    # The extractor interpolates between centers at 0, 20, ..., 160 degrees.
    # Positive y in the descriptor points down in image coordinates.
    angles = np.deg2rad(np.arange(0, 180, 20))
    for y, cells in enumerate(values.reshape(4, 4, 9)):
        for x, strengths in enumerate(cells):
            for weight, angle in zip(strengths, angles, strict=True):
                dx, dy = 0.60 * weight * np.cos(angle), 0.60 * weight * np.sin(angle)
                ax.plot([x - dx, x + dx], [y - dy, y + dy], color="#233b50", lw=1.0)
    ax.set(title=title, xlim=(-.55, 3.55), ylim=(3.55, -.55), aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_cached_descriptors():
    labels = np.load(ROOT / "features/y_train_color.npy", allow_pickle=False)
    _, first = np.unique(labels, return_index=True)
    indices = np.sort(first)[:3]
    colors, lbps, glcms, hogs = (cached_train(name) for name in ("color", "lbp", "glcm", "hog_pooled"))
    color_dictionary = json.loads((ROOT / "features/feature_dictionary_color.json").read_text(encoding="utf-8"))
    ranges = [([entry["index"] for entry in color_dictionary["features"] if entry["name"].startswith(prefix)], color)
              for prefix, color in (("R_hist_", "#b94f4f"), ("G_hist_", "#40855b"),
                                    ("B_hist_", "#4271a7"), ("Hue_hist_", "#8464a3"))]
    fig, axes = plt.subplots(3, 5, figsize=(15, 8.6), layout="constrained")
    for i, ax in zip(indices, axes, strict=True):
        for channel, (columns, color) in zip("RGB", ranges[:3], strict=True):
            ax[0].plot(range(len(columns)), colors[i, columns], marker=".", label=channel, color=color)
        ax[0].set(title=f"TRAIN row {i} · breed ID {labels[i]}", xlabel="RGB bin", ylabel="Proportion")
        ax[0].legend(fontsize=7)
        columns, color = ranges[-1]
        ax[1].bar(range(len(columns)), colors[i, columns], color=color)
        ax[1].set(title="Hue histogram", xlabel="Hue bin")
        ax[2].bar(range(10), lbps[i, :10], color="#336b87")
        ax[2].set(title="Global RIU2 LBP", xlabel="Pattern bin", xticks=(0, 3, 6, 9))
        ax[3].axis("off")
        stats = ("Contrast", "Dissimilarity", "Homogeneity", "Energy", "Correlation")
        table = ax[3].table(cellText=[[s, f"{value:.4f}"] for s, value in zip(stats, glcms[i, :5], strict=True)],
                            loc="center", cellLoc="left", colWidths=(0.58, 0.30))
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.05, 1.5)
        ax[3].set_title("GLCM · d=1, angle=0°")
        draw_pooled_hog(ax[4], hogs[i], "Cached pooled HOG · 4×4")
    fig.suptitle("Saved descriptor values from three TRAIN images", fontsize=15)
    fig.savefig(OUT / "cached_train_descriptor_examples.png", dpi=180)
    plt.close(fig)


def plot_image_examples():
    source = ROOT / "results/preprocessing_ablation_visualizations/preprocessing_examples.png"
    expected = "8e7192ae17ce6601f03ec4181ad658abdcb25c94edc888b51d52a91ec97981d9"
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("The RGB crop rectangles are specific to the reviewed ablation PNG.")
    boxes = ((30, 52, 359, 411), (63, 469, 327, 832), (18, 980, 372, 1159))
    with Image.open(source) as montage:
        examples = [(f"Archived TRAIN preview {i}", np.asarray(montage.crop(box).convert("RGB")))
                    for i, box in enumerate(boxes, 1)]
    plot_descriptor_images(examples, compute_uniform_lbp,
                           "LBP, pooled HOG and keypoints on rendered TRAIN previews",
                           OUT / "train_preview_lbp_sift_examples.png")


def plot_descriptor_images(examples, texture_map, caption, output):
    fig, axes = plt.subplots(3, 4, figsize=(12, 9), layout="constrained")
    for ax, (name, rgb) in zip(axes, examples, strict=True):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gray128 = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
        sift_input = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
        points, _ = extract_sift_keypoints_and_descriptors(sift_input, max_keypoints=200)
        overlay = cv2.drawKeypoints(sift_input, points, None, color=(40, 210, 250))
        ax[0].imshow(rgb)
        ax[0].set_title(name)
        ax[1].imshow(texture_map(gray128), cmap="viridis", vmin=0, vmax=9)
        ax[1].set_title("RIU2 LBP labels (0–9)")
        draw_pooled_hog(ax[2], extract_pooled_hog_features(gray128), "Pooled HOG · 4×4")
        ax[3].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        ax[3].set_title(f"224×224 SIFT · {len(points)} keypoints")
        for panel in ax:
            panel.axis("off")
    fig.suptitle(caption, fontsize=15)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_saved_accuracy_cost():
    rows = {row["method"]: row for row in read_rows("results/final_test_evaluation/final_val_vs_test.csv")}
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for family, color, name in (
        ("handcrafted", "#336b87", "Handcrafted"), ("vit", "#8c549b", "ViT-B/16"),
        ("sift_bovw", "#b85a33", "SIFT-BoVW-200"),
    ):
        full, selected = (rows[f"{family}_{variant}"] for variant in ("full", "mrmr"))
        cost = [1_000_000 * float(row["seconds_per_TEST_image"]) for row in (full, selected)]
        accuracy = [100 * float(row["TEST_accuracy"]) for row in (full, selected)]
        ax.plot(cost, accuracy, color=color, alpha=0.65, label=name)
        ax.scatter(cost[0], accuracy[0], color=color, marker="o", s=55)
        ax.scatter(cost[1], accuracy[1], color=color, marker="s", s=55)
    ax.set(title="Saved TEST accuracy and prediction cost for six configurations",
           xlabel="KNN prediction cost (µs per TEST image)", ylabel="TEST accuracy (%)",
           ylim=(0, 100))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="center right")
    ax.text(0.02, 0.51, "Circle: full features\nSquare: mRMR-100",
            transform=ax.transAxes, va="top", fontsize=9)
    fig.savefig(OUT / "saved_test_accuracy_vs_prediction_cost.png", dpi=180)
    plt.close(fig)


def plot_revision():
    revision = "results/milestone1_revision_v2"
    if not (ROOT / revision / "validation_lock.json").is_file():
        return
    output = OUT / "revision_v2"
    output.mkdir(exist_ok=True)
    grid_path = f"{revision}/knn_grid_val.csv"
    grid_rows = read_rows(grid_path)
    grids = {title: (grid_path, [row for row in grid_rows if row["feature_key"] == key])
             for title, key, _, _ in SETS}
    plot_val_grids(grids, output, "for the revised pipeline")

    mrmr = read_rows(f"{revision}/independent_mrmr_val.csv")
    ablation = read_rows(f"{revision}/preprocessing_ablation_val.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), layout="constrained")
    for metric, label, scale, ax in zip(
        ("VAL_accuracy", "VAL_macro_F1"), ("VAL accuracy (%)", "VAL macro-F1"), (100, 1), axes, strict=True
    ):
        for title, key, _, family in SETS:
            if family:
                points = [point for point in mrmr if point["feature_key"] == key]
                ax.plot([int(point["selected_features"]) for point in points],
                        [float(point[metric]) * scale for point in points], marker="o", label=title)
        ax.set(xlabel="Ranked TRAIN features retained", ylabel=label, xticks=(20, 50, 100))
        ax.grid(axis="y", alpha=.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("Independent mRMR selection for the revised pipeline")
    fig.savefig(output / "independent_mrmr_val.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.9), layout="constrained")
    labels = [row["configuration_key"].replace("_", " ") for row in ablation]
    ax.barh(labels, [100 * float(row["VAL_accuracy"]) for row in ablation], color="#336b87")
    ax.set(xlabel="Euclidean 1-NN VAL accuracy (%)", title="Revised LBP preprocessing ablation")
    ax.invert_yaxis()
    fig.savefig(output / "preprocessing_ablation_val_accuracy.png", dpi=180)
    plt.close(fig)

    baseline = read_rows(f"{revision}/one_nn_val.csv")
    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    for title, (_, points) in grids.items():
        key = points[0]["feature_key"]
        plotted = ax.scatter([1_000_000 * float(point["prediction_s_per_VAL_image"]) for point in points],
                             [100 * float(point["VAL_accuracy"]) for point in points], label=title, alpha=.65)
        color = plotted.get_facecolors()[0]
        for table, marker in ((baseline, "^"), (mrmr, "s")):
            subset = [point for point in table if point["feature_key"] == key]
            ax.scatter([1_000_000 * float(point["prediction_s_per_VAL_image"]) for point in subset],
                       [100 * float(point["VAL_accuracy"]) for point in subset], marker=marker, color=color)
    ax.set(xscale="log", xlabel="KNN prediction cost (µs per VAL image, log scale)",
           ylabel="VAL accuracy (%)", ylim=(0, 100), title="Revised VAL accuracy and prediction cost")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, .5))
    ax.text(.02, .97, "Circles: tuned KNN grid   Triangles: Euclidean 1-NN   Squares: mRMR",
            transform=ax.transAxes, va="top", fontsize=8)
    fig.savefig(output / "knn_val_accuracy_vs_prediction_cost.png", dpi=180)
    plt.close(fig)


def plot_official_train_examples(images):
    from build_milestone1_lbp_v2 import image_stream
    from cse480.lbp_v2 import compute_uniform_lbp_v2
    from cse480.preprocessing import histogram_equalization
    from milestone1_revision_common import FEATURES, IMAGES_MD5, REVISION, digest, read_json

    if digest(images, "md5") != IMAGES_MD5:
        raise ValueError("Image archive does not match the original Oxford download")
    variant = read_json(FEATURES / REVISION / "feature_manifest.json")["preprocessing_selected_on_VAL"]
    if variant != "histogram_equalization":
        raise ValueError("The caption and illustration require the equalized LBP revision")
    rows = read_rows(f"features/{REVISION}/train_row_manifest.csv")
    first_by_class = {}
    for row in rows:
        first_by_class.setdefault(row["class_id"], row["oxford_image_id"])
    identifiers = list(first_by_class.values())[:3]
    source = dict(image_stream(images, identifiers))
    plot_descriptor_images([(key, source[key]) for key in identifiers],
                           lambda gray: compute_uniform_lbp_v2(histogram_equalization(gray)),
                           "Official Oxford TRAIN images · equalized LBP, pooled HOG and SIFT",
                           OUT / "revision_v2/train_original_descriptor_examples.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, help="Optional official Oxford archive for original TRAIN illustrations")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    grids = grid_evidence()
    rows = list(coverage_rows(grids))
    with (ROOT / "docs/milestone1_classifier_coverage.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_val_grids(grids)
    plot_cached_descriptors()
    plot_image_examples()
    plot_saved_accuracy_cost()
    plot_revision()
    if args.images:
        plot_official_train_examples(args.images)


if __name__ == "__main__":
    main()

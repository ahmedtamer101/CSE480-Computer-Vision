"""Report assets that need no TEST data: the K-NN cost row of Table 2.1, the accuracy-versus-cost figure,
the architecture diagrams and a README with the size and SHA-256 of every output.

Only VAL and TRAIN information is read. `read_csv` and `read_json` refuse any path with "test" in it, and
the timing records that also hold a TEST entry are read only for their "train" and "val" entries.

Run from the repository root (WSL, CPU, no network):
    PYTHONPATH=src:/usr/lib/python3/dist-packages MPLBACKEND=Agg python -B -m milestone2.report_assets
"""

import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np


OUTPUT = "results/milestone2/figures"

# Milestone 2 (sealed VAL summaries: each file is checked against its folder's completion.json).
COMPARISON = "results/milestone2/classification/comparison"
SEARCH = "results/milestone2/classification_search"
CLASSIFICATION = "results/milestone2/classification"
# Milestone 1 (final VAL evidence of the comprehensive run; older copies are superseded).
M1 = "results/milestone1_comprehensive_v3"
M1_ONE_NN = f"{M1}/one_nn_val.csv"
M1_KNN = f"{M1}/knn_grid_val.csv"
M1_MRMR = f"{M1}/mrmr_val.csv"
M1_MEMORY = f"{M1}/cost_memory.csv"
M1_LOCK = f"{M1}/validation_lock.json"
M1_PREPROCESSING = f"{M1}/submission_evidence/table_1_1_preprocessing.csv"
M1_FEATURE_SETS = f"{M1}/submission_evidence/table_1_2_feature_sets.csv"
M1_COST = f"{M1}/submission_evidence/table_1_5_cost.csv"
VIT_EXTRACTION = "features/vit_extraction_times.json"
VIT_METADATA = "features/vit_model_metadata.json"
VIT_TRAIN_FEATURES = "features/X_train_vit.npy"

NETWORK_INFERENCE_SCOPE = ("synchronized GPU forward per VAL image on preprocessed tensors, FP16, batch 16; "
                           "excludes reading, decoding, transfer and metrics")
KNN_INFERENCE_SCOPE = ("K-NN prediction per VAL image on cached feature vectors (distances and vote), CPU, "
                       "batch 128, 1 BLAS thread; excludes feature extraction and neighbour setup")
TRAINING_SCOPE = "sum of the TRAIN epoch times; excludes VAL passes, checkpoint saving and setup"

# Accessible categorical slots 1 to 3 (validated as a set for scatter plots), one per milestone group.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED = "#191919", "#666666"


# ---- Reading saved results (never TEST) -------------------------------------------------------------------------------

def _refuse_test(relative):
    if "test" in str(relative).lower():
        raise PermissionError(f"Refusing to read {relative}: this task uses VAL and TRAIN information only")


def read_csv(source, relative):
    _refuse_test(relative)
    with (Path(source) / relative).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(source, relative):
    _refuse_test(relative)
    return json.loads((Path(source) / relative).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sealed_csv(source, folder, name):
    """A CSV of a sealed Milestone 2 summary folder, after checking its SHA-256 against completion.json."""
    seal = read_json(source, f"{folder}/completion.json")
    if seal["files"][name]["sha256"] != sha256(Path(source) / folder / name):
        raise ValueError(f"{folder}/{name} differs from its seal")
    return read_csv(source, f"{folder}/{name}")


def m1_hardware(source):
    """CPU description recorded next to the Milestone 1 K-NN timings (Table 1.5, VAL rows)."""
    devices = {row["device"] for row in read_csv(source, M1_COST)
               if row["section"] == "KNN inference" and row["split"] == "val"}
    if len(devices) != 1:
        raise ValueError(f"Expected one recorded device for the K-NN timings, found {devices}")
    lock = read_json(source, M1_LOCK)
    software = ", ".join(f"{name} {version}" for name, version in sorted(lock["software"].items())
                         if name in ("python", "numpy"))
    return f"{devices.pop()}; {software}; batch {lock['batch']}, {lock['blas_threads']} BLAS thread"


def vit_extraction(source):
    """The TRAIN and VAL entries of the Milestone 1 ViT extraction record (its TEST entry is not read)."""
    record = read_json(source, VIT_EXTRACTION)
    return {split: record[split] for split in ("train", "val")}


# ---- Table 2.1: cost row of the best Milestone 1 pipeline ---------------------------------------------------------------

def knn_cost_row(source, backbone_parameters):
    """Rows (quantity, value, unit, scope, hardware, source) for the best K-NN of Milestone 1.

    backbone_parameters: total parameters of the frozen ViT-B/16 extractor, counted from the instantiated model.
    """
    best, = [row for row in read_csv(source, M1_FEATURE_SETS) if row["feature_key"] == "vit"]
    k, distance = best["tuned_K"], best["tuned_distance"]
    grid, = [row for row in read_csv(source, M1_KNN)
             if (row["feature_key"], row["K"], row["distance"]) == ("vit", k, distance)]
    if abs(float(grid["VAL_accuracy"]) - float(best["KNN_VAL_accuracy"])) > 1e-12:
        raise ValueError("The K-NN grid row is not the chosen Milestone 1 setting")
    comparison = {row["trial_id"]: row for row in sealed_csv(source, COMPARISON, "comparison.csv")}
    knn = comparison["milestone1-vit-knn"]
    if abs(float(knn["cached_knn_seconds_per_image"]) - float(grid["prediction_s_per_VAL_image"])) > 1e-12:
        raise ValueError("The K-NN time in comparison.csv differs from the Milestone 1 grid")
    extraction = vit_extraction(source)
    metadata = read_json(source, VIT_METADATA)
    gpu = (f"{extraction['val']['device_name']} GPU, batch {extraction['val']['batch_size']}, "
           f"torch {metadata['torch_version']}")
    cpu = m1_hardware(source)
    extract_ms = 1000 * extraction["val"]["total_extraction_seconds"] / extraction["val"]["images"]
    knn_ms = 1000 * float(grid["prediction_s_per_VAL_image"])
    features = np.load(Path(source) / VIT_TRAIN_FEATURES, mmap_mode="r")
    memory, = [row for row in read_csv(source, M1_MEMORY) if row["feature_key"] == "vit"]
    label = f"Milestone 1 best pipeline: frozen ViT-B/16 features + {distance} K-NN, K = {k}"
    rows = [
        ("VAL accuracy", float(grid["VAL_accuracy"]), "fraction", "VAL, 736 images", "", M1_KNN),
        ("VAL macro-F1", float(grid["VAL_macro_F1"]), "fraction", "VAL, 736 images", "", M1_KNN),
        ("Feature extraction time", extract_ms, "ms per image",
         "VAL: total extraction seconds / 736 images; batched ViT-B/16 forward with input processing and "
         "transfer inside the measured loop (Milestone 1 report, Table 1.5a)", gpu, VIT_EXTRACTION),
        ("K-NN search time (cached features)", knn_ms, "ms per image", KNN_INFERENCE_SCOPE, cpu, M1_KNN),
        ("End-to-end prediction time", extract_ms + knn_ms, "ms per image",
         "sum of the two rows above, measured separately on different hardware; not one timed run", f"{gpu} + CPU",
         f"{VIT_EXTRACTION} + {M1_KNN}"),
        ("Neighbour setup time", float(grid["neighbor_setup_s"]), "s",
         "one-off setup on the cached TRAIN features (2,944 vectors)", cpu, M1_KNN),
        ("TRAIN feature extraction time", extraction["train"]["total_extraction_seconds"], "s",
         "one pass over 2,944 TRAIN images; this replaces training (no weights are learned)", gpu, VIT_EXTRACTION),
        ("Parameters of the frozen backbone", backbone_parameters, "parameters",
         "counted from torchvision vit_b_16 with the head replaced by Identity; none is trained", "", "model code"),
        ("Trainable parameters", 0, "parameters", "K-NN learns no weights", "", "model code"),
        ("Backbone weights in float32", 4 * backbone_parameters, "bytes",
         "4 bytes x parameters, computed; not a measured file size", "", "model code"),
        ("Stored TRAIN feature matrix", int(features.size * features.dtype.itemsize), "bytes",
         f"{features.shape[0]} x {features.shape[1]} {features.dtype} array, the K-NN memory", "",
         VIT_TRAIN_FEATURES),
        ("Peak process memory of the K-NN worker", int(memory["peak_process_resident_bytes"]), "bytes",
         "resident set of the VAL worker; may include imports and inputs", cpu, M1_MEMORY),
    ]
    return label, [dict(zip(("quantity", "value", "unit", "scope", "hardware", "source"), row)) for row in rows]


KNN_NOTE = """# Table 2.1: cost row of the best Milestone 1 pipeline

{label}. All values are read from saved Milestone 1 and Milestone 2 records (VAL and TRAIN only); see
`table_2_1_knn_cost_row.csv` for the exact source file of each value.

| Quantity | Value | Scope | Hardware |
|---|---|---|---|
{rows}

**Caveat.** The inference times of the three neural networks in Table 2.1 are synchronized GPU forward times per
VAL image (Tesla T4, FP16, batch 16) on already preprocessed tensors. They exclude reading, decoding and transfer.
The ViT-B/16 extraction time above includes input processing and transfer inside the measured loop, and the K-NN
search runs on a CPU. The end-to-end figure is the sum of two separate measurements on different hardware. The
scopes are therefore close but not identical, and the comparison is indicative only.

Nothing was missing: the extraction time is recorded in `{extraction}` (TRAIN and VAL entries used).
"""


def _format(value, unit):
    if unit == "fraction":
        return f"{value:.6f}"
    if unit in ("ms per image",):
        return f"{value:.4f} ms per image"
    if unit == "s":
        return f"{value:.4f} s"
    return f"{int(value):,} {unit}"


def write_knn_cost(source, output, backbone_parameters):
    label, rows = knn_cost_row(source, backbone_parameters)
    output = Path(output)
    with (output / "table_2_1_knn_cost_row.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = "\n".join(f"| {row['quantity']} | {_format(row['value'], row['unit'])} | {row['scope']} | "
                      f"{row['hardware'] or '-'} |" for row in rows)
    (output / "table_2_1_knn_cost_note.md").write_text(
        KNN_NOTE.format(label=label, rows=lines, extraction=VIT_EXTRACTION), encoding="utf-8", newline="\n")
    return rows


# ---- Accuracy versus cost ----------------------------------------------------------------------------------------------

POINT_FIELDS = ["milestone", "configuration_type", "configuration", "val_accuracy", "val_macro_f1",
                "trainable_parameters", "total_parameters", "training_seconds", "inference_ms_per_image",
                "panels", "chosen", "inference_scope", "training_scope", "hardware", "source", "note"]


def _point(**values):
    row = {name: "" for name in POINT_FIELDS}
    row.update(values)
    return row


def cost_points(source):
    """Every configuration of both milestones with a usable cost, plus rows that list the omissions."""
    points = []
    comparison = sealed_csv(source, COMPARISON, "comparison.csv")
    for row in comparison:
        if row["trial_id"] == "milestone1-vit-knn":
            continue
        gpu = read_json(source, f"{CLASSIFICATION}/{row['trial_id']}/run.json")["identity"]["environment"]["gpu"]
        points.append(_point(
            milestone="M2", configuration_type="initial trial", configuration=row["trial_id"],
            val_accuracy=float(row["val_accuracy"]), val_macro_f1=float(row["val_macro_f1"]),
            trainable_parameters=int(row["trainable_parameters"]), total_parameters=int(row["total_parameters"]),
            training_seconds=float(row["training_seconds"]),
            inference_ms_per_image=1000 * float(row["validation_forward_seconds_per_image"]),
            panels="parameters;training;inference", inference_scope=NETWORK_INFERENCE_SCOPE,
            training_scope=TRAINING_SCOPE, hardware=f"{gpu}, {row['training_precision'].upper()}",
            source=f"{COMPARISON}/comparison.csv", note=row["architecture"]))
    chosen = read_json(source, f"{SEARCH}/chosen_setting.json")["trial_id"]
    for row in sealed_csv(source, SEARCH, "search_trials.csv"):
        if int(row["trial_index"]) == 0:
            continue  # trial 0 is the initial vit-b16-lr1e-4 trial, already plotted above
        points.append(_point(
            milestone="M2", configuration_type="search trial", configuration=row["trial_id"],
            val_accuracy=float(row["val_accuracy"]), val_macro_f1=float(row["val_macro_f1"]),
            trainable_parameters=int(row["trainable_parameters"]), total_parameters=int(row["total_parameters"]),
            training_seconds=float(row["training_seconds"]), panels="parameters;training",
            chosen="yes" if row["trial_id"] == chosen else "", training_scope=TRAINING_SCOPE,
            hardware=f"GPU not recorded in search_trials.csv; {row['training_precision'].upper()}",
            source=f"{SEARCH}/search_trials.csv",
            note="ViT-B/16 random search; no inference time is stored for search trials"))
    cpu = m1_hardware(source)
    m1_note = "no learned parameters and no training step, so plotted on the inference panel only"
    for row in read_csv(source, M1_ONE_NN):
        points.append(_point(
            milestone="M1", configuration_type="1-NN", configuration=f"{row['feature_key']}, 1-NN Euclidean",
            val_accuracy=float(row["VAL_accuracy"]), val_macro_f1=float(row["VAL_macro_F1"]),
            inference_ms_per_image=1000 * float(row["prediction_s_per_VAL_image"]), panels="inference",
            inference_scope=KNN_INFERENCE_SCOPE, hardware=cpu, source=M1_ONE_NN, note=m1_note))
    for row in read_csv(source, M1_KNN):
        points.append(_point(
            milestone="M1", configuration_type="K-NN grid",
            configuration=f"{row['feature_key']}, K={row['K']}, {row['distance']}",
            val_accuracy=float(row["VAL_accuracy"]), val_macro_f1=float(row["VAL_macro_F1"]),
            inference_ms_per_image=1000 * float(row["prediction_s_per_VAL_image"]), panels="inference",
            inference_scope=KNN_INFERENCE_SCOPE, hardware=cpu, source=M1_KNN, note=m1_note))
    for row in read_csv(source, M1_MRMR):
        points.append(_point(
            milestone="M1", configuration_type="mRMR + K-NN",
            configuration=f"{row['feature_key']}, k={row['selected_features']}, K={row['K']}, {row['distance']}",
            val_accuracy=float(row["VAL_accuracy"]), val_macro_f1=float(row["VAL_macro_F1"]),
            inference_ms_per_image=1000 * float(row["prediction_s_per_VAL_image"]), panels="inference",
            inference_scope=KNN_INFERENCE_SCOPE, hardware=cpu, source=M1_MRMR, note=m1_note))
    for row in read_csv(source, M1_PREPROCESSING):
        points.append(_point(
            milestone="M1", configuration_type="preprocessing (LBP, 1-NN)", configuration=row["configuration"],
            val_accuracy=float(row["VAL_accuracy"]), val_macro_f1=float(row["VAL_macro_F1"]),
            inference_ms_per_image=1000 * float(row["prediction_s_per_VAL_image"]), panels="inference",
            inference_scope=KNN_INFERENCE_SCOPE, hardware=cpu, source=M1_PREPROCESSING, note=m1_note))
    # The best Milestone 1 pipeline once more, at its end-to-end cost (extraction + K-NN search).
    best, = [row for row in read_csv(source, M1_FEATURE_SETS) if row["feature_key"] == "vit"]
    grid, = [row for row in read_csv(source, M1_KNN)
             if (row["feature_key"], row["K"], row["distance"]) == ("vit", best["tuned_K"], best["tuned_distance"])]
    extraction = vit_extraction(source)["val"]
    extract_ms = 1000 * extraction["total_extraction_seconds"] / extraction["images"]
    points.append(_point(
        milestone="M1", configuration_type="best K-NN, end-to-end",
        configuration=f"vit, K={grid['K']}, {grid['distance']} (extraction + search)",
        val_accuracy=float(grid["VAL_accuracy"]), val_macro_f1=float(grid["VAL_macro_F1"]),
        inference_ms_per_image=extract_ms + 1000 * float(grid["prediction_s_per_VAL_image"]), panels="inference",
        inference_scope=("ViT-B/16 extraction per VAL image (GPU, batch 16, includes input processing and transfer) "
                         "+ K-NN search on the cached vector (CPU); two separate measurements"),
        hardware=f"{extraction['device_name']} + {cpu}", source=f"{VIT_EXTRACTION} + {M1_KNN}",
        note="same configuration as the K-NN grid row vit, K=9, cosine, at its end-to-end cost"))
    omitted = [
        ("Milestone 1 configurations on the parameter and training-time panels",
         "1-NN and K-NN learn no weights and have no training step; the frozen ViT-B/16 has 0 trainable parameters"),
        ("Milestone 2 search trials on the inference-time panel",
         "search_trials.csv stores no inference time for the 20 search trials"),
        ("Search trial 0", "it is the initial trial vit-b16-lr1e-4, which is already plotted"),
        ("Milestone 1 SIFT-BoVW vocabulary sizes 100 and 500 (results/knn_grid_sift_bovw_required_val.csv)",
         "no saved prediction time; only VAL accuracy is stored. Vocabulary 200 is plotted through the final grid"),
        ("Superseded Milestone 1 copies (results/knn_grid_*_val.csv, results/mrmr_*_val.csv, "
         "results/preprocessing_ablation_lbp_val.csv, results/milestone1_revision_v2, results/milestone1_knn_numeric_v2, "
         "results/milestone1_archived_cache_1nn_v1)",
         "earlier versions of the same configurations; the final evidence in results/milestone1_comprehensive_v3 is "
         "plotted instead, to avoid duplicates"),
        ("Semantic and instance segmentation (Tables 2.2 and 2.3)",
         "they report IoU and AP, not classification accuracy, so they are not on an accuracy axis"),
    ]
    for what, why in omitted:
        points.append(_point(milestone="", configuration_type="omitted", configuration=what, note=why))
    return points


def write_points(points, path):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=POINT_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in points:
            writer.writerow({key: (repr(value) if isinstance(value, float) else value) for key, value in row.items()})


# Marker style per configuration type: (colour, marker, size, filled, legend label). Drawn in this order, so the
# six initial trials (last) stay visible on top of the search trials that share their parameter count.
STYLE = {
    "search trial": (AQUA, "D", 30, True, "M2 ViT-B/16 search trials (20)"),
    "K-NN grid": (BLUE, "o", 16, False, "M1 K-NN grid (K, distance)"),
    "1-NN": (BLUE, "s", 26, True, "M1 1-NN"),
    "mRMR + K-NN": (BLUE, "^", 30, True, "M1 mRMR + K-NN"),
    "preprocessing (LBP, 1-NN)": (BLUE, "x", 26, True, "M1 preprocessing (LBP, 1-NN)"),
    "best K-NN, end-to-end": (BLUE, "*", 120, True, "M1 best K-NN, end-to-end"),
    "initial trial": (ORANGE, "o", 46, True, "M2 initial trials (6)"),
}
LEGEND_SIZE = {"o": 7, "D": 6, "s": 6, "^": 7, "x": 7, "*": 12}
LEGEND_ORDER = ["initial trial", "search trial", "K-NN grid", "1-NN", "mRMR + K-NN", "preprocessing (LBP, 1-NN)",
                "best K-NN, end-to-end"]
ARCHITECTURE_LABEL = {"vit_b_16": "ViT-B/16", "resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0"}


def _style_axis(axis, xlabel, title):
    axis.set_title(title, fontsize=10.5, loc="left", color=INK)
    axis.set_xlabel(xlabel, fontsize=10, color=INK)
    axis.set_ylabel("VAL accuracy (%)", fontsize=10, color=INK)
    axis.tick_params(labelsize=9, colors=MUTED)
    axis.grid(True, color="#e4e4e4", linewidth=0.7)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#9a9a9a")


def _scatter(axis, rows, key, scale=1.0):
    for kind, (colour, marker, size, filled, _) in STYLE.items():
        chosen = [row for row in rows if row["configuration_type"] == kind]
        if not chosen:
            continue
        x = [row[key] * scale for row in chosen]
        y = [100 * row["val_accuracy"] for row in chosen]
        if marker == "x":
            axis.scatter(x, y, s=size, marker=marker, color=colour, linewidths=1.3, zorder=3)
        elif kind == "initial trial":
            axis.scatter(x, y, s=size, marker=marker, facecolor=colour, edgecolor="white", linewidths=0.8, zorder=4)
        else:
            axis.scatter(x, y, s=size, marker=marker, facecolor=colour if filled else "white", edgecolor=colour if
                         not filled else "white", linewidths=1.0 if not filled else 0.6, zorder=3 if filled else 2)


def _mark_chosen(axis, rows, key, scale, offset):
    for row in rows:
        if row["chosen"] == "yes":
            x, y = row[key] * scale, 100 * row["val_accuracy"]
            axis.scatter([x], [y], s=150, facecolor="none", edgecolor=INK, linewidths=1.4, zorder=4)
            axis.annotate(f"chosen: {row['configuration']}", (x, y), xytext=offset, textcoords="offset points",
                          fontsize=8.5, color=INK, ha="right", va="center",
                          arrowprops=dict(arrowstyle="-", color=INK, linewidth=0.8))


def plot_accuracy_vs_cost(points):
    """Three panels sharing the y quantity (VAL accuracy): trainable parameters, training time, inference time."""
    rows = [row for row in points if row["configuration_type"] != "omitted"]
    figure = Figure(figsize=(6.5, 9.8), dpi=200)
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(3, 1, left=0.12, right=0.97, top=0.965, bottom=0.215, hspace=0.62)
    parameters, training, inference = (figure.add_subplot(grid[i]) for i in range(3))

    trained = [row for row in rows if "parameters" in row["panels"]]
    _scatter(parameters, trained, "trainable_parameters", 1e-6)
    _mark_chosen(parameters, trained, "trainable_parameters", 1e-6, (-28, 6))
    _style_axis(parameters, "Trainable parameters (millions)",
                "(a) Accuracy vs trainable parameters (Milestone 2 networks)")
    for row in trained:  # direct labels for the three architectures of the initial comparison (best trial each)
        if row["configuration_type"] == "initial trial" and row["configuration"].endswith("lr1e-4"):
            parameters.annotate(ARCHITECTURE_LABEL[row["note"]], (1e-6 * row["trainable_parameters"],
                                100 * row["val_accuracy"]), xytext=(7, 0), textcoords="offset points",
                                fontsize=8.5, color=INK, ha="left", va="center")
    timed = [row for row in rows if "training" in row["panels"]]
    _scatter(training, timed, "training_seconds", 1 / 60)
    _mark_chosen(training, timed, "training_seconds", 1 / 60, (-28, 6))
    _style_axis(training, "Training time (minutes, sum of TRAIN epochs)",
                "(b) Accuracy vs training time (Milestone 2 networks)")
    low = min(100 * row["val_accuracy"] for row in trained)
    high = max(100 * row["val_accuracy"] for row in trained)
    for axis in (parameters, training):
        axis.set_ylim(math.floor(low - 0.5), math.ceil(high + 0.4))

    fast = [row for row in rows if "inference" in row["panels"]]
    _scatter(inference, fast, "inference_ms_per_image")
    inference.set_xscale("log")
    ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
    inference.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
    inference.set_xticks([], minor=True)
    times = [row["inference_ms_per_image"] for row in fast]
    inference.set_xlim(0.8 * min(times), 1.25 * max(times))
    inference.set_ylim(0, 100)
    _style_axis(inference, "Inference time per VAL image (ms, log scale)",
                "(c) Accuracy vs inference time (both milestones)")
    best = next(row for row in fast if row["configuration_type"] == "best K-NN, end-to-end")
    inference.annotate("M1 best K-NN, with ViT extraction", (best["inference_ms_per_image"], 100 * best["val_accuracy"]),
                       xytext=(4, -12), textcoords="offset points", fontsize=8.5, color=INK, ha="right", va="top")

    handles = [Line2D([], [], linestyle="none", marker=marker, markersize=LEGEND_SIZE[marker],
                      markerfacecolor=(colour if filled else "white") if marker != "x" else colour,
                      markeredgecolor=colour if (not filled or marker == "x") else "white", markeredgewidth=1.2,
                      label=label) for colour, marker, size, filled, label in (STYLE[kind] for kind in LEGEND_ORDER)]
    handles.append(Line2D([], [], linestyle="none", marker="o", markersize=10, markerfacecolor="none",
                          markeredgecolor=INK, markeredgewidth=1.4, label="chosen setting (Table 2.4)"))
    figure.legend(handles=handles, loc="lower center", ncol=2, fontsize=8.8, frameon=False,
                  bbox_to_anchor=(0.53, 0.05), columnspacing=1.2, handletextpad=0.4)
    figure.text(0.5, 0.012,
                "Times on different hardware and scopes. M2 inference: GPU forward only (Tesla T4, FP16, batch 16).\n"
                "M1 inference: K-NN search on cached features (CPU); the star adds the ViT-B/16 extraction (T4).",
                ha="center", va="bottom", fontsize=8.3, color=MUTED)
    return figure


def figure_problems(figure, tolerance=0.5):
    """Text artists that leave the figure or overlap each other (ticks, labels, titles, legend, notes)."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    texts = list(figure.texts)
    for legend in figure.legends:
        texts += legend.get_texts()
    for axis in figure.axes:
        texts += [axis.title, axis._left_title, axis.xaxis.label, axis.yaxis.label] + axis.texts
        # Only tick labels inside the view limits are drawn; the others are not on the page.
        low, high = sorted(axis.get_xlim())
        texts += [label for label in axis.get_xticklabels() if low <= label.get_position()[0] <= high]
        low, high = sorted(axis.get_ylim())
        texts += [label for label in axis.get_yticklabels() if low <= label.get_position()[1] <= high]
    texts = [text for text in texts if text.get_text().strip()]
    page, problems, boxes = figure.bbox, [], []
    for text in texts:
        extent = text.get_window_extent(renderer)
        if (extent.x0 < page.x0 - tolerance or extent.x1 > page.x1 + tolerance or extent.y0 < page.y0 - tolerance
                or extent.y1 > page.y1 + tolerance):
            problems.append(f"{text.get_text()!r} is clipped by the figure edge")
        boxes.append((text.get_text(), extent))
    for index, (label, extent) in enumerate(boxes):
        for other, other_extent in boxes[index + 1:]:
            if (min(extent.x1, other_extent.x1) - max(extent.x0, other_extent.x0) > tolerance
                    and min(extent.y1, other_extent.y1) - max(extent.y0, other_extent.y0) > tolerance):
                problems.append(f"{label!r} overlaps {other!r}")
    return problems


def write_accuracy_vs_cost(source, output):
    points = cost_points(source)
    output = Path(output)
    write_points(points, output / "accuracy_vs_cost.csv")
    figure = plot_accuracy_vs_cost(points)
    problems = figure_problems(figure)
    if problems:
        raise ValueError("accuracy_vs_cost: " + "; ".join(problems))
    paths = []
    for suffix in ("png", "svg"):
        path = output / f"accuracy_vs_cost.{suffix}"
        with matplotlib.rc_context({"svg.hashsalt": "cse480"}):
            figure.savefig(path, dpi=200, metadata={"Date": None} if suffix == "svg" else {"Software": None})
        paths.append(path)
    return points, paths


# ---- Architecture summary and README ----------------------------------------------------------------------------------

SUMMARY_FIELDS = ["network", "figure", "input", "output", "total_parameters", "trainable_parameters",
                  "frozen_parameters", "pretrained_parameters", "new_parameters", "pretrained_weights",
                  "pretrained_parts", "frozen_parts", "fine_tuned_parts", "new_parts", "head"]


def write_architectures(source, output):
    from . import report_diagrams  # imports torch; kept local so the cost functions work without it

    diagrams = report_diagrams.all_diagrams(source)
    for diagram in diagrams:
        report_diagrams.save(diagram, output)
    with (Path(output) / "architecture_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(diagram.facts for diagram in diagrams)
    return diagrams


README = """# Report figures and tables (no TEST data)

Built by `src/milestone2/report_assets.py` and `src/milestone2/report_diagrams.py` from saved VAL and TRAIN
records only. Command (WSL, CPU, no network), from the repository root:

```bash
PYTHONPATH=src:/usr/lib/python3/dist-packages MPLBACKEND=Agg python -B -m milestone2.report_assets
```

TEST columns stay empty here; TEST is evaluated once, at the final gate.

## Files

| File | Bytes | SHA-256 | Content |
|---|---|---|---|
{rows}

## Notes

- Parameter counts come from the instantiated architectures (`weights=None`); colours (frozen, fine-tuned, new) come
  from `requires_grad`. They equal the counts recorded in the training results.
- Training and validation curves: every trained model already has one in `results/milestone2/` (six
  `classification/<trial>/learning_curves.png`, `classification_search/chosen_trial_curves.png` and
  `all_trials_val_accuracy.png`, `semantic_segmentation_search/training_curves.png`,
  `instance_segmentation_search/training_curves.png`). None was added. The per-epoch histories of the 19 other search
  trials, the U-Net and Mask R-CNN are not stored in the repository, so no further curve can be drawn from them.
- `accuracy_vs_cost.csv` lists every plotted value and, as rows of type `omitted`, what was left out and why.
"""

DESCRIPTIONS = {
    "accuracy_vs_cost.png": "Figure: VAL accuracy against trainable parameters, training time and inference time.",
    "accuracy_vs_cost.svg": "Same figure, vector.",
    "accuracy_vs_cost.csv": "Plotted values with cost scopes and hardware; omissions as rows of type `omitted`.",
    "architecture_summary.csv": "Input, output, parameter counts and pretrained, frozen, fine-tuned and new parts.",
    "table_2_1_knn_cost_row.csv": "Cost row of the Milestone 1 K-NN for Table 2.1, with scope, hardware, source.",
    "table_2_1_knn_cost_note.md": "The same row as a table, with the timing-scope caveat.",
}


def write_readme(output, diagrams):
    output = Path(output)
    names = {diagram.name: diagram.title for diagram in diagrams}
    rows = []
    for path in sorted(output.iterdir()):
        if path.name == "README.md":
            continue
        stem = path.stem
        text = DESCRIPTIONS.get(path.name) or (f"Block diagram: {names[stem]}." if stem in names else "")
        if path.suffix == ".svg" and stem in names:
            text = "Same diagram, vector."
        rows.append(f"| `{path.name}` | {path.stat().st_size} | `{sha256(path)}` | {text} |")
    (output / "README.md").write_text(README.format(rows="\n".join(rows)), encoding="utf-8", newline="\n")


def main(source="."):
    output = Path(source) / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    diagrams = write_architectures(source, output)
    extractor = next(d for d in diagrams if d.name == "architecture_m1_vit_extractor")
    write_knn_cost(source, output, extractor.facts["total_parameters"])
    write_accuracy_vs_cost(source, output)
    write_readme(output, diagrams)
    for path in sorted(output.iterdir()):
        print(f"{path.stat().st_size:>9}  {path.relative_to(source)}")


if __name__ == "__main__":
    main()

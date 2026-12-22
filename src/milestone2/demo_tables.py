"""Small helpers for the demonstration notebook that rebuilds Tables 2.1 to 2.4 of the Milestone 2 report.

Everything here works on saved result files only: no training, no GPU, no Drive and no network.
VAL numbers are read from the VAL result folders. The only TEST files used are the five sealed summary
tables of the final evaluation, and only by `test_columns` (see TEST_FILES).
Only the Python standard library is used, so each step is easy to read.
"""

import csv
import json
from pathlib import Path

from milestone2.demo_table_2_4 import confusion_from_predictions, scores_from_confusion


RESULTS = "results/milestone2"

# Table 2.1: the six initial classification trials and the Milestone 1 K-NN row.
PLAN = "configs/milestone2/classification_experiments_v1.json"
COMPARISON = f"{RESULTS}/classification/comparison/comparison.csv"
TRIAL_FOLDER = f"{RESULTS}/classification/{{trial_id}}"
KNN_COST = f"{RESULTS}/figures/table_2_1_knn_cost_row.csv"
KNN_GRID = "results/milestone1_comprehensive_v3/knn_grid_val.csv"
KNN_SETTING = {"feature_key": "vit", "distance": "cosine", "K": "9"}
NETWORK_NAMES = {"resnet50": "ResNet-50", "vit_b_16": "ViT-B/16", "efficientnet_b0": "EfficientNet-B0"}
VAL_IMAGES = 736

# Table 2.2: semantic segmentation (U-Net with a ResNet-34 encoder).
SEMANTIC = f"{RESULTS}/semantic_segmentation_search"
SEMANTIC_TRIALS = f"{SEMANTIC}/segmentation_trials.csv"
SEMANTIC_TABLE = f"{SEMANTIC}/table_2_2.csv"
SEMANTIC_CHOSEN = f"{SEMANTIC}/chosen_setting.json"
SEMANTIC_CONFUSION = f"{SEMANTIC}/chosen_confusion_matrix.json"
SEGMENTATION_CLASSES = ["pet", "background", "border"]

# Table 2.3: instance segmentation (Mask R-CNN).
INSTANCE = f"{RESULTS}/instance_segmentation_search"
INSTANCE_TRIALS = f"{INSTANCE}/instance_trials.csv"
INSTANCE_TABLE = f"{INSTANCE}/table_2_3.csv"
INSTANCE_CHOSEN = f"{INSTANCE}/chosen_setting.json"
INSTANCE_COCO = f"{INSTANCE}/chosen_coco_metrics.json"

# The sealed final TEST evaluation. These five files are the only TEST files the demo may open.
FINAL = f"{RESULTS}/final_test_evaluation"
TEST_FILES = {"Table 2.1": f"{FINAL}/table_2_1.csv", "Table 2.2": f"{FINAL}/table_2_2.csv",
              "Table 2.3": f"{FINAL}/table_2_3.csv", "Table 2.4": f"{FINAL}/table_2_4.csv",
              "Pet IoU comparison": f"{FINAL}/pet_iou_comparison.csv"}

TOLERANCE = 1e-12


def read_csv(root, relative):
    with (Path(root) / relative).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(root, relative):
    return json.loads((Path(root) / relative).read_text(encoding="utf-8"))


def same(a, b, tolerance=TOLERANCE):
    """True when two numbers agree within the tolerance."""
    return abs(float(a) - float(b)) <= tolerance


# ---------------------------------------------------------------- Table 2.1

def load_classification_trials(root):
    """The six trials of comparison.csv, in the order of the registered plan, with numbers converted."""
    order = [trial["id"] for trial in read_json(root, PLAN)["trials"]]
    rows = {row["trial_id"]: row for row in read_csv(root, COMPARISON) if row["architecture"] in NETWORK_NAMES}
    if sorted(rows) != sorted(order):
        raise ValueError("comparison.csv and the plan list different trials")
    trials = []
    for index, trial_id in enumerate(order):
        row = rows[trial_id]
        trials.append({
            "trial_id": trial_id, "plan_index": index, "network": NETWORK_NAMES[row["architecture"]],
            "learning_rate": float(row["learning_rate"]), "best_epoch": int(row["best_epoch"]),
            "status": "completed",
            "val_accuracy": float(row["val_accuracy"]), "val_macro_f1": float(row["val_macro_f1"]),
            "total_parameters": int(row["total_parameters"]),
            "trainable_parameters": int(row["trainable_parameters"]),
            "size_mb": int(row["model_weights_bytes"]) / 1e6,       # saved weights, 1 MB = 10^6 bytes
            "training_seconds": float(row["training_seconds"]),
            "inference_ms": 1000 * float(row["validation_forward_seconds_per_image"])})
    return trials


def scores_from_predictions_file(root, trial_id):
    """Recompute accuracy and macro-F1 from the per-image VAL predictions of one trial."""
    rows = read_csv(root, f"{TRIAL_FOLDER.format(trial_id=trial_id)}/val_predictions.csv")
    if {row["split"] for row in rows} != {"val"}:
        raise ValueError("The prediction file must hold VAL rows only")
    pairs = [(int(row["class_id"]), int(row["predicted_class_id"])) for row in rows]
    return scores_from_confusion(confusion_from_predictions(pairs))


def scores_from_confusion_file(root, trial_id):
    """Recompute accuracy and macro-F1 from the saved VAL confusion matrix of one trial."""
    record = read_json(root, f"{TRIAL_FOLDER.format(trial_id=trial_id)}/confusion_matrix.json")
    if record["orientation"] != "rows=true, columns=predicted":
        raise ValueError("Unexpected confusion-matrix orientation")
    return scores_from_confusion(record["matrix"])


def classifier_key(row):
    """Rule for the chosen trial of each network: highest VAL accuracy, then VAL macro-F1, then plan order."""
    return (-row["val_accuracy"], -row["val_macro_f1"], row["plan_index"])


def choose_per_network(trials):
    """The best completed trial of each network, by `classifier_key`."""
    chosen = {}
    for row in trials:
        if row["status"] != "completed":
            continue
        best = chosen.get(row["network"])
        if best is None or classifier_key(row) < classifier_key(best):
            chosen[row["network"]] = row
    return chosen


def load_knn_row(root):
    """The Milestone 1 K-NN row: VAL scores from the Milestone 1 grid and costs from the cost-row file."""
    grid = [row for row in read_csv(root, KNN_GRID) if all(row[k] == v for k, v in KNN_SETTING.items())]
    if len(grid) != 1:
        raise ValueError("Expected exactly one K-NN grid row for ViT features, cosine, K = 9")
    cost = {row["quantity"]: float(row["value"]) for row in read_csv(root, KNN_COST)}
    return {"val_accuracy": float(grid[0]["VAL_accuracy"]), "val_macro_f1": float(grid[0]["VAL_macro_F1"]),
            "cost_val_accuracy": cost["VAL accuracy"], "cost_val_macro_f1": cost["VAL macro-F1"],
            "total_parameters": int(cost["Parameters of the frozen backbone"]),
            "trainable_parameters": int(cost["Trainable parameters"]),
            "backbone_float32_bytes": int(cost["Backbone weights in float32"]),
            "train_feature_seconds": cost["TRAIN feature extraction time"],
            "extraction_ms": cost["Feature extraction time"],
            "knn_ms": cost["K-NN search time (cached features)"]}


def table_2_1_rows(trials, chosen, knn):
    """Rows of Table 2.1 (VAL part): every trial, then the K-NN row."""
    chosen_ids = {row["trial_id"] for row in chosen.values()}
    table = []
    for row in trials:
        table.append({
            "Network": row["network"], "Trial": row["trial_id"],
            "Chosen": "yes" if row["trial_id"] in chosen_ids else "", "Best epoch": str(row["best_epoch"]),
            "VAL acc.": f"{row['val_accuracy']:.6f}", "VAL macro-F1": f"{row['val_macro_f1']:.6f}",
            "Params (M)": f"{row['total_parameters'] / 1e6:.2f}",
            "Trainable (M)": f"{row['trainable_parameters'] / 1e6:.2f}", "Size (MB)": f"{row['size_mb']:.2f}",
            "Train (s)": f"{row['training_seconds']:.1f}", "Infer (ms/img)": f"{row['inference_ms']:.3f}"})
    table.append({
        "Network": "M1 K-NN (ViT, cosine, K=9)", "Trial": "milestone1-vit-knn", "Chosen": "",
        "Best epoch": "n/a", "VAL acc.": f"{knn['val_accuracy']:.6f}", "VAL macro-F1": f"{knn['val_macro_f1']:.6f}",
        "Params (M)": f"{knn['total_parameters'] / 1e6:.2f} (a)",
        "Trainable (M)": f"{knn['trainable_parameters'] / 1e6:.2f}", "Size (MB)": "n/a (b)",
        "Train (s)": "none (c)", "Infer (ms/img)": f"{knn['knn_ms']:.3f} (d)"})
    return table


# ---------------------------------------------------------------- Table 2.2

def load_semantic_trials(root):
    rows = read_csv(root, SEMANTIC_TRIALS)
    numbers = ("learning_rate", "val_mean_iou", "val_iou_pet", "val_iou_background", "val_iou_border",
               "val_pixel_accuracy", "training_seconds", "inference_ms_per_image")
    for row in rows:
        row["trial_index"] = int(row["trial_index"])
        for name in numbers:
            row[name] = float(row[name])
    return sorted(rows, key=lambda row: row["trial_index"])


def mean_iou(row):
    """Mean IoU = plain average of the three per-class IoU values."""
    return sum(row[f"val_iou_{name}"] for name in SEGMENTATION_CLASSES) / len(SEGMENTATION_CLASSES)


def semantic_key(row):
    """Registered rule: highest VAL mean IoU, then highest VAL pixel accuracy, then the lower trial index."""
    return (-row["val_mean_iou"], -row["val_pixel_accuracy"], row["trial_index"])


def segmentation_scores(matrix):
    """Per-class IoU and pixel accuracy from a pixel confusion matrix (rows = true, columns = predicted).

    IoU of a class = correct pixels / (true pixels + predicted pixels - correct pixels).
    """
    classes = len(matrix)
    total = sum(sum(row) for row in matrix)
    iou = []
    for i in range(classes):
        true_count = sum(matrix[i])
        predicted_count = sum(row[i] for row in matrix)
        union = true_count + predicted_count - matrix[i][i]
        iou.append(matrix[i][i] / union if union else 0.0)
    return {"iou": iou, "mean_iou": sum(iou) / classes,
            "pixel_accuracy": sum(matrix[i][i] for i in range(classes)) / total}


def semantic_scores_of_chosen(root):
    record = read_json(root, SEMANTIC_CONFUSION)
    if record["split"] != "val" or not record["orientation"].startswith("rows=true, columns=predicted"):
        raise ValueError("Unexpected semantic confusion matrix")
    if record["class_names"] != SEGMENTATION_CLASSES:
        raise ValueError("Unexpected class order")
    return segmentation_scores(record["matrix"])


def table_2_2_rows(rows, chosen_id):
    return [{"Trial": row["trial_id"], "LR": f"{row['learning_rate']:g}",
             "Chosen": "yes" if row["trial_id"] == chosen_id else "",
             "VAL mIoU": f"{row['val_mean_iou']:.6f}", "IoU pet": f"{row['val_iou_pet']:.6f}",
             "IoU background": f"{row['val_iou_background']:.6f}", "IoU border": f"{row['val_iou_border']:.6f}",
             "Pixel acc.": f"{row['val_pixel_accuracy']:.6f}", "Train (s)": f"{row['training_seconds']:.1f}",
             "Infer (ms/img)": f"{row['inference_ms_per_image']:.3f}"} for row in rows]


# ---------------------------------------------------------------- Table 2.3

INSTANCE_METRICS = ("val_box_ap50", "val_box_ap", "val_mask_ap50", "val_mask_ap")


def load_instance_trials(root):
    rows = read_csv(root, INSTANCE_TRIALS)
    for row in rows:
        row["trial_index"] = int(row["trial_index"])
        for name in ("learning_rate", "training_seconds", "inference_ms_per_image", *INSTANCE_METRICS):
            row[name] = float(row[name])
    return sorted(rows, key=lambda row: row["trial_index"])


def instance_key(row):
    """Registered rule: highest VAL mask AP (IoU 0.50:0.95), then highest VAL box AP, then the lower index."""
    return (-row["val_mask_ap"], -row["val_box_ap"], row["trial_index"])


def table_2_3_rows(rows, chosen_id):
    return [{"Trial": row["trial_id"], "LR": f"{row['learning_rate']:g}",
             "Chosen": "yes" if row["trial_id"] == chosen_id else "",
             "Box AP50": f"{row['val_box_ap50']:.6f}", "Box AP": f"{row['val_box_ap']:.6f}",
             "Mask AP50": f"{row['val_mask_ap50']:.6f}", "Mask AP": f"{row['val_mask_ap']:.6f}",
             "Train (s)": f"{row['training_seconds']:.1f}",
             "Infer (ms/img)": f"{row['inference_ms_per_image']:.2f}"} for row in rows]


# ---------------------------------------------------------------- shared

def choose(rows, key):
    """The completed row that `key` puts first (the smallest key)."""
    completed = [row for row in rows if row["status"] == "completed"]
    if not completed:
        raise ValueError("No completed trial")
    return min(completed, key=key)


def sealed_test_columns(root):
    """TEST columns of the sealed final tables, copied as text (not recomputed).

    For Tables 2.1 to 2.4 only the identifying columns (Model, Trial, Trial name) and the columns whose name
    starts with "TEST" are kept, and only the rows that have a TEST result. The pet IoU comparison is
    computed on TEST only, so all of its columns are kept.
    """
    tables = {}
    for name, relative in TEST_FILES.items():
        rows = read_csv(root, relative)
        if name == "Pet IoU comparison":
            tables[name] = rows
            continue
        keep = [column for column in rows[0]
                if column in ("Model", "Trial", "Trial name") or column.startswith("TEST")]
        rows = [row for row in rows if row["TEST status"].startswith(("evaluated", "reported"))]
        tables[name] = [{column: row[column] for column in keep} for row in rows]
    return tables


def format_table(table):
    """Plain-text table with aligned columns."""
    columns = list(table[0])
    widths = {name: max(len(name), *(len(str(row[name])) for row in table)) for name in columns}
    lines = ["  ".join(name.ljust(widths[name]) for name in columns),
             "  ".join("-" * widths[name] for name in columns)]
    lines += ["  ".join(str(row[name]).ljust(widths[name]) for name in columns) for row in table]
    return "\n".join(lines)

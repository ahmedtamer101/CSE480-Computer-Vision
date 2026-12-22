"""Tables 2.1 to 2.4 and the TEST figures, built only from saved results.

VAL columns come from the sealed VAL summaries in results/milestone2 (each file is checked against the
SHA-256 in its folder's completion.json). TEST columns come from the sealed TEST records. A model without a
sealed TEST record keeps empty TEST cells and the note "not evaluated on TEST"; no TEST value is ever guessed.
"""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from .experiment_storage import publish_json, record
from .files import copy_new, read_json, sha256_file
from .final_test_registry import COMPARISON_ID


CLASSIFICATION = "results/milestone2/classification"
SEARCH = "results/milestone2/classification_search"
SEMANTIC = "results/milestone2/semantic_segmentation_search"
INSTANCE = "results/milestone2/instance_segmentation_search"
# Milestone 1 results (committed with m1-final). SHA-256 values computed with sha256sum.
KNN_TEST = "results/milestone1_supplementary_test_v3/table_1_3_selected_knn_test.csv"
KNN_TEST_SHA256 = "ec1edcd091f54133a24f3b03a1f923ce2ef373f8fca831d95b26d5246f303862"
KNN_TEST_CONFUSION = "results/milestone1_supplementary_test_v3/confusion/vit__knn.png"
VIT_EXTRACTION = "features/vit_extraction_times.json"
VIT_EXTRACTION_SHA256 = "870603f606bef05353a19fc24e9479dcfbbd7964207a1c4f7dc31c0a15e848c4"

NOT_EVALUATED = "not evaluated on TEST yet"
EVALUATED = "evaluated once on TEST"
NETWORK_INFERENCE_SCOPE = ("VAL, synchronized GPU forward only, FP16, batch 16, Tesla T4; excludes reading, "
                           "decoding, transfer and metrics")
KNN_INFERENCE_SCOPE = "VAL, KNN prediction on cached ViT-B/16 features only (CPU); excludes feature extraction"
COST_CAVEAT = ("Cost columns are not directly comparable: the K-NN row has no parameter count, model size or "
               "training time from Milestone 1, and its inference time covers only the KNN step. Running it on a "
               "new image also needs the ViT-B/16 feature extraction (separate column, Milestone 1, T4, batch 16). "
               "See docs/milestone2/AUDIT_REPORT.md, MAJOR-4.")


# ---- Reading sealed inputs ------------------------------------------------------------------------------------

def sealed_file(source, folder, name):
    """A file of a sealed VAL summary folder, after checking its SHA-256 against the folder's completion.json."""
    seal = read_json(Path(source) / folder / "completion.json")
    path = Path(source) / folder / name
    if seal["files"][name]["sha256"] != sha256_file(path):
        raise ValueError(f"{folder}/{name} differs from its seal")
    return path


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def checked(source, relative, expected):
    path = Path(source) / relative
    if sha256_file(path) != expected:
        raise ValueError(f"{relative} differs from its recorded SHA-256")
    return path


def _number(text):
    return float(text) if text not in ("", None) else None


def _metric(records, model_id, key):
    found = records.get(model_id)
    return None if found is None else found["metrics"][key]


# ---- Table 2.1: the three classifiers and the best Milestone 1 K-NN -------------------------------------------------

def table_2_1(source, registration, records):
    """records: {model_id: sealed TEST record or None}."""
    rows = read_csv(sealed_file(source, f"{CLASSIFICATION}/comparison", "comparison.csv"))
    by_id = {row["trial_id"]: row for row in rows}
    table = []
    for model in [m for m in registration["models"] if m["table"] == "2.1"]:
        row, done = by_id[model["id"]], records.get(model["id"]) is not None
        table.append({
            "Model": model["label"], "Trial": model["id"],
            "VAL accuracy": float(row["val_accuracy"]), "VAL macro-F1": float(row["val_macro_f1"]),
            "TEST accuracy": _metric(records, model["id"], "test_accuracy"),
            "TEST macro-F1": _metric(records, model["id"], "test_macro_f1"),
            "Total parameters": int(row["total_parameters"]), "Trainable parameters": int(row["trainable_parameters"]),
            "Model size (MB, saved weights)": int(row["model_weights_bytes"]) / 1e6,
            "Training time (s)": float(row["training_seconds"]),
            "Inference time (ms per image)": 1000 * float(row["validation_forward_seconds_per_image"]),
            "Inference time scope": NETWORK_INFERENCE_SCOPE, "Feature extraction (ms per image)": None,
            "TEST confusion matrix": f"test_confusion_{model['id']}.png" if done else "",
            "TEST status": EVALUATED if done else NOT_EVALUATED})
    knn_val = by_id["milestone1-vit-knn"]
    knn_test, = [row for row in read_csv(checked(source, KNN_TEST, KNN_TEST_SHA256)) if row["case_id"] == "vit__knn"]
    if (knn_test["K"], knn_test["distance"]) != ("9", "cosine") or \
            abs(float(knn_test["VAL_accuracy"]) - float(knn_val["val_accuracy"])) > 1e-12:
        raise ValueError("The Milestone 1 TEST row is not the K-NN of the VAL comparison")
    extraction = read_json(checked(source, VIT_EXTRACTION, VIT_EXTRACTION_SHA256))["val"]
    table.append({
        "Model": "Milestone 1 K-NN (frozen ViT-B/16 features, cosine, K=9)", "Trial": "milestone1-vit-knn",
        "VAL accuracy": float(knn_val["val_accuracy"]), "VAL macro-F1": float(knn_val["val_macro_f1"]),
        "TEST accuracy": float(knn_test["TEST_accuracy"]), "TEST macro-F1": float(knn_test["TEST_macro_F1"]),
        "Total parameters": None, "Trainable parameters": None, "Model size (MB, saved weights)": None,
        "Training time (s)": None,
        "Inference time (ms per image)": 1000 * float(knn_val["cached_knn_seconds_per_image"]),
        "Inference time scope": KNN_INFERENCE_SCOPE,
        "Feature extraction (ms per image)": 1000 * extraction["mean_seconds_per_image"],
        "TEST confusion matrix": KNN_TEST_CONFUSION,
        "TEST status": "reported in Milestone 1 (not recomputed)"})
    for row in table:
        row["Cost note"] = COST_CAVEAT
    return table


# ---- Table 2.2: semantic segmentation ----------------------------------------------------------------------------

def table_2_2(source, registration, records):
    chosen = next(m for m in registration["models"] if m["table"] == "2.2")
    found = records.get(chosen["id"])
    table = []
    for row in read_csv(sealed_file(source, SEMANTIC, "segmentation_trials.csv")):
        is_chosen = row["trial_id"] == chosen["id"]
        test = found["metrics"] if is_chosen and found else None
        eligible, everything = (test["test_eligible"], test["test_all_including_excluded"]) if test else ({}, {})
        table.append({
            "Trial": row["trial_id"], "Learning rate": float(row["learning_rate"]), "Status": row["status"],
            "Best epoch": row["best_epoch"], "Epochs run": row["epochs_run"],
            "VAL mean IoU": _number(row["val_mean_iou"]), "VAL IoU pet": _number(row["val_iou_pet"]),
            "VAL IoU background": _number(row["val_iou_background"]), "VAL IoU border": _number(row["val_iou_border"]),
            "VAL pixel accuracy": _number(row["val_pixel_accuracy"]),
            "Training time (s)": _number(row["training_seconds"]),
            "Inference time (ms per image, VAL GPU forward, FP16, batch 16)": _number(row["inference_ms_per_image"]),
            "Chosen setting": "yes" if is_chosen else "",
            "TEST mean IoU (3,662 images)": eligible.get("mean_iou"), "TEST IoU pet": eligible.get("iou_pet"),
            "TEST IoU background": eligible.get("iou_background"), "TEST IoU border": eligible.get("iou_border"),
            "TEST pixel accuracy (3,662 images)": eligible.get("pixel_accuracy"),
            "TEST mean IoU incl. 7 excluded (3,669 images)": everything.get("mean_iou"),
            "TEST pixel accuracy incl. 7 excluded (3,669 images)": everything.get("pixel_accuracy"),
            "TEST status": EVALUATED if test else (NOT_EVALUATED if is_chosen else "not evaluated on TEST "
                                                   "(only the chosen setting is)")})
    return table


# ---- Table 2.3: instance segmentation ------------------------------------------------------------------------------

def table_2_3(source, registration, records):
    chosen = next(m for m in registration["models"] if m["table"] == "2.3")
    found = records.get(chosen["id"])
    table = []
    for row in read_csv(sealed_file(source, INSTANCE, "instance_trials.csv")):
        is_chosen = row["trial_id"] == chosen["id"]
        test = found["metrics"] if is_chosen and found else {}
        table.append({
            "Trial": row["trial_id"], "Learning rate": float(row["learning_rate"]), "Status": row["status"],
            "Best epoch": row["best_epoch"], "Epochs run": row["epochs_run"],
            "VAL box AP (IoU 0.50)": _number(row["val_box_ap50"]), "VAL box AP (IoU 0.50:0.95)": _number(row["val_box_ap"]),
            "VAL mask AP (IoU 0.50)": _number(row["val_mask_ap50"]),
            "VAL mask AP (IoU 0.50:0.95)": _number(row["val_mask_ap"]),
            "Training time (s)": _number(row["training_seconds"]),
            "Inference time (ms per image, VAL GPU forward, FP16, batch 4)": _number(row["inference_ms_per_image"]),
            "Chosen setting": "yes" if is_chosen else "",
            "TEST box AP (IoU 0.50)": test.get("test_box_ap50"), "TEST box AP (IoU 0.50:0.95)": test.get("test_box_ap"),
            "TEST mask AP (IoU 0.50)": test.get("test_mask_ap50"),
            "TEST mask AP (IoU 0.50:0.95)": test.get("test_mask_ap"), "TEST images": test.get("test_images"),
            "TEST status": EVALUATED if test else (NOT_EVALUATED if is_chosen else "not evaluated on TEST "
                                                   "(only the chosen setting is)")})
    return table


def pet_iou_table(comparison):
    """One row: the pet IoU of both models on the same TEST images (empty if the comparison is not sealed)."""
    metrics = comparison["metrics"] if comparison else {}
    return [{
        "TEST images": metrics.get("images"),
        "Semantic U-Net: mean per-image pet IoU": metrics.get("semantic_mean_per_image_iou"),
        "Mask R-CNN: mean per-image pet IoU": metrics.get("instance_mean_per_image_iou"),
        "Difference of means (Mask R-CNN minus U-Net)": metrics.get("difference_of_means_instance_minus_semantic"),
        "Semantic U-Net: pooled pet IoU": metrics.get("semantic_pet_iou"),
        "Mask R-CNN: pooled pet IoU": metrics.get("instance_pet_iou"),
        "Images where Mask R-CNN is better": metrics.get("instance_better_images"),
        "Images where U-Net is better": metrics.get("semantic_better_images"),
        "Grid and ground truth": metrics.get("rule", NOT_EVALUATED)}]


# ---- Table 2.4: hyper-parameter search --------------------------------------------------------------------------------

def table_2_4(source, registration, records):
    chosen = next(m for m in registration["models"] if m["table"] == "2.4")
    found = records.get(chosen["id"])
    rows = sorted(read_csv(sealed_file(source, SEARCH, "search_trials.csv")), key=lambda row: int(row["trial_index"]))
    table = []
    for row in rows:
        is_chosen = row["trial_id"] == chosen["id"]
        table.append({
            "Trial": row["trial_index"], "Trial name": row["trial_id"], "Candidate": row["candidate"],
            "Learning rate": float(row["learning_rate"]), "Weight decay": float(row["weight_decay"]),
            "Effective batch size": int(row["effective_batch_size"]), "Dropout": float(row["dropout"]),
            "Unfrozen blocks": int(row["unfrozen_blocks"]), "Label smoothing": float(row["label_smoothing"]),
            "Status": row["status"], "VAL accuracy": _number(row["val_accuracy"]),
            "VAL macro-F1": _number(row["val_macro_f1"]), "Chosen setting": "yes" if is_chosen else "",
            "TEST accuracy": _metric(records, chosen["id"], "test_accuracy") if is_chosen else None,
            "TEST macro-F1": _metric(records, chosen["id"], "test_macro_f1") if is_chosen else None,
            "TEST status": (EVALUATED if found else NOT_EVALUATED) if is_chosen
            else "not evaluated on TEST (only the chosen setting is)"})
    return table


def build_tables(source, registration, records, comparison):
    return {"table_2_1.csv": table_2_1(source, registration, records),
            "table_2_2.csv": table_2_2(source, registration, records),
            "table_2_3.csv": table_2_3(source, registration, records),
            "table_2_4.csv": table_2_4(source, registration, records),
            "pet_iou_comparison.csv": pet_iou_table(comparison)}


def write_table(path, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ---- Figures --------------------------------------------------------------------------------------------------------

def plot_confusion(matrix, class_names, title):
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(11, 9), layout="constrained")
    image = axis.imshow(matrix, cmap="Blues")
    labels = [name.replace("_", " ") for name in class_names]
    axis.set(xticks=range(len(labels)), yticks=range(len(labels)), xlabel="Predicted breed", ylabel="True breed",
             title=title)
    axis.set_xticklabels(labels, rotation=65, ha="right", fontsize=7)
    axis.set_yticklabels(labels, fontsize=7)
    figure.colorbar(image, ax=axis, label="Images")
    return figure


def plot_classification_examples(examples, title):
    """The fixed TEST examples: image, true breed and predicted breed (green if correct, red if wrong)."""
    import matplotlib.pyplot as plt

    names = [str(name) for name in examples["class_names"]]
    count = len(examples["image_ids"])
    figure, axes = plt.subplots(2, (count + 1) // 2, figsize=(3.2 * ((count + 1) // 2), 7.4), squeeze=False,
                                layout="constrained")
    for axis in axes.flat:
        axis.axis("off")
    for axis, image, name, true, guess in zip(axes.flat, examples["images"], examples["image_ids"],
                                              examples["true"], examples["predicted"]):
        axis.imshow(image)
        axis.set_title(f"{name}\nTrue: {names[true]}\nPredicted: {names[guess]}", fontsize=8,
                       color="tab:green" if true == guess else "tab:red")
    figure.suptitle(title)
    return figure


def plot_per_class_iou(val, eligible, everything, title):
    """Bars of the IoU per class: VAL, TEST on 3,662 images, TEST on all 3,669 images."""
    import matplotlib.pyplot as plt

    classes = ("pet", "background", "border")
    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    width = 0.27
    for offset, (label, values) in enumerate((("VAL (736)", val), ("TEST (3,662)", eligible),
                                              ("TEST incl. 7 excluded (3,669)", everything))):
        heights = [values[f"iou_{name}"] for name in classes]
        bars = axis.bar(np.arange(3) + (offset - 1) * width, heights, width, label=label)
        axis.bar_label(bars, fmt="%.3f", fontsize=8)
    axis.set(xticks=range(3), xticklabels=classes, ylim=(0, 1.08), ylabel="IoU", title=title)
    axis.legend(loc="lower left")
    return figure


def plot_semantic_examples(examples, title):
    """Image, ground-truth labels and predicted labels (pet, background, border) of the fixed TEST examples."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    colours = ListedColormap(["#d95f02", "#d9d9d9", "#1b9e77"])
    count = len(examples["image_ids"])
    figure, axes = plt.subplots(count, 3, figsize=(9, 3 * count), squeeze=False, layout="constrained")
    for row, (name, image, truth, guess) in enumerate(zip(examples["image_ids"], examples["images"],
                                                          examples["truth"], examples["predicted"])):
        for axis, picture, caption in zip(axes[row], (image, truth, guess), (str(name), "Ground truth", "Prediction")):
            axis.imshow(picture, cmap=None if picture.ndim == 3 else colours, vmin=0, vmax=2)
            axis.set_title(caption, fontsize=9)
            axis.axis("off")
    figure.suptitle(f"{title}\norange = pet, grey = background, green = border")
    return figure


def save_figures(directory, gate, registration, records, comparison):
    """Write every TEST figure that the sealed records allow. Returns the list of file names."""
    import matplotlib.pyplot as plt

    from .instance_figures import plot_pet_iou_comparison
    from .final_test_runner import comparison_examples

    written = []

    def save(figure, name):
        try:
            figure.savefig(directory / name, dpi=160, bbox_inches="tight")
        finally:
            plt.close(figure)
        written.append(name)

    for model in registration["models"]:
        found = records.get(model["id"])
        if found is None:
            continue
        folder = Path(found["directory"])
        if model["task"] == "classification":
            matrix = read_json(folder / "confusion_matrix.json")
            save(plot_confusion(matrix["matrix"], matrix["class_names"],
                                f"TEST confusion matrix: {model['label']} ({model['id']})"),
                 f"test_confusion_{model['id']}.png")
            with np.load(folder / "examples.npz") as examples:
                save(plot_classification_examples(dict(examples), f"TEST predictions next to ground truth: "
                                                                  f"{model['label']}"), f"test_examples_{model['id']}.png")
        elif model["task"] == "semantic_segmentation":
            val = read_json(sealed_file(gate.source, SEMANTIC, "chosen_setting.json"))
            val_scores = {f"iou_{name}": val[f"val_iou_{name}"] for name in ("pet", "background", "border")}
            metrics = found["metrics"]
            save(plot_per_class_iou(val_scores, metrics["test_eligible"], metrics["test_all_including_excluded"],
                                    f"Per-class IoU of {model['id']}"), "test_per_class_iou.png")
            with np.load(folder / "examples.npz") as examples:
                save(plot_semantic_examples(dict(examples), "Semantic segmentation on TEST: prediction next to "
                                                            "ground truth"), "test_semantic_examples.png")
    if comparison is not None:
        examples = comparison_examples(gate, registration)
        save(plot_pet_iou_comparison(examples["images"], examples["truth"], examples["semantic"],
                                     examples["instance"], examples["image_ids"],
                                     "Pet IoU on TEST: semantic U-Net and Mask R-CNN on the same images (256 x 256)"),
             "test_pet_iou_comparison.png")
    return written


def publish_summary(gate, *, figures=False):
    """Write the tables (and, with figures=True, the figures) to a new sealed summary folder on Drive."""
    registration = gate.registration
    records = {model["id"]: gate.read_record(model["id"]) for model in registration["models"]}
    comparison = gate.read_record(COMPARISON_ID)
    tables = build_tables(gate.source, registration, records, comparison)
    root = gate.root / "summaries"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="final-summary-") as temporary:
        stage = Path(temporary)
        for name, rows in tables.items():
            write_table(stage / name, rows)
        if figures:
            save_figures(stage, gate, registration, records, comparison)
        (stage / "sources.json").write_text(json.dumps({
            "registration_sha256": gate.registration_sha256,
            "records": {name: (found["completion_sha256"] if found else None) for name, found in records.items()},
            "comparison": comparison["completion_sha256"] if comparison else None}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        inventory = {path.name: record(path) for path in stage.iterdir()}
        directory = root / f"summary-{uuid4().hex}"
        directory.mkdir()
        for name, expected in inventory.items():
            copy_new(stage / name, directory / name)
            if record(directory / name) != expected:
                raise OSError(f"Copy check failed for {name}")
    publish_json(directory / "completion.json", {"schema": 1, "files": inventory})
    return directory, tables

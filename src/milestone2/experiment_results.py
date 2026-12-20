"""Validation-only figures, metrics, publication and comparison."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from .experiment_storage import checkpoint_reference, publish_json, record, seal_final
from .files import copy_new, read_json, sha256_file, write_json
from .training_metrics import plot_history


BASELINE_CSV = "results/milestone1_comprehensive_v3/knn_grid_val.csv"
BASELINE_SHA256 = "7614b23577ad8f1abfb8da7a2a114263be849875e4cb1c16917f10e6d0463cdc"
KNN_TIMING = "Cached 768-dimensional ViT features, KNN prediction only, excludes feature extraction and neighbor setup"
FORWARD_TIMING = "Synchronized neural model forwards over preprocessed VAL image tensors, excluding decode, transfer and metrics"
PIPELINE_TIMING = "Best-checkpoint VAL wall time including image reads, integrity checks, decoding, transforms, device transfer, forwards and metrics"


def baseline(source):
    path = Path(source) / BASELINE_CSV
    if sha256_file(path) != BASELINE_SHA256:
        raise ValueError("Historical VAL comparison CSV fingerprint differs")
    with path.open(encoding="utf-8", newline="") as stream:
        row, = (row for row in csv.DictReader(stream)
                if (row["feature_key"], row["K"], row["distance"]) == ("vit", "9", "cosine"))
    return {"trial_id": "milestone1-vit-knn", "architecture": "Frozen ViT-B/16 + cosine KNN, K=9",
            "val_accuracy": float(row["VAL_accuracy"]), "val_macro_f1": float(row["VAL_macro_F1"]),
            "cached_knn_seconds_per_image": float(row["prediction_s_per_VAL_image"]),
            "timing_scope": KNN_TIMING}


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def per_class(matrix, names):
    predicted = [sum(column) for column in zip(*matrix)]
    results = []
    for index, name in enumerate(names):
        true = sum(matrix[index])
        positive = matrix[index][index]
        results.append({"class_id": index, "breed": name, "support": true, "predicted": predicted[index],
                        "precision": positive / predicted[index] if predicted[index] else 0.0,
                        "recall": positive / true if true else 0.0,
                        "f1": 2 * positive / (true + predicted[index]) if true + predicted[index] else 0.0})
    return results


def prediction_rows(dataset, predictions):
    if dataset.split != "val" or len(predictions) != len(dataset):
        raise PermissionError("Prediction evidence requires the complete VAL split")
    rows = []
    for position, prediction in enumerate(predictions):
        row = dataset.metadata(position)
        if (row.split, row.matrix_row, row.image_id, row.class_id) != (
                "val", position, prediction["image_id"], prediction["class_id"]):
            raise ValueError("Prediction does not match the historical validation row")
        rows.append({"split": "val", "matrix_row": position, **prediction,
                     "true_breed": dataset.class_names[row.class_id],
                     "predicted_breed": dataset.class_names[prediction["predicted_class_id"]]})
    return rows


def image_figure(dataset, preprocessing, examples, *, title):
    import matplotlib.pyplot as plt
    import torch

    if dataset.split not in ("train", "val"):
        raise PermissionError("Image examples require TRAIN or VAL")
    mean = torch.tensor(preprocessing["mean"]).view(3, 1, 1)
    std = torch.tensor(preprocessing["std"]).view(3, 1, 1)
    columns = 4
    figure, axes = plt.subplots(len(examples), columns, figsize=(12, 3.4 * len(examples)), squeeze=False,
                               layout="constrained")
    figure.suptitle(title)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        for axes_row, (label, entries) in zip(axes, examples):
            for axis in axes_row:
                axis.axis("off")
            if not entries:
                axes_row[0].text(0.5, 0.5, f"No {label.lower()} examples", ha="center")
            for axis, (index, caption) in zip(axes_row, entries):
                image, _ = dataset[index]
                axis.imshow((image * std + mean).clamp(0, 1).permute(1, 2, 0).numpy())
                axis.set_title(caption, fontsize=8)
            axes_row[0].text(0, 1.18, label, transform=axes_row[0].transAxes, weight="bold", fontsize=9)
    return figure


def _save_figures(stage, history, validation, predictions, dataset, preprocessing, best_epoch):
    import matplotlib.pyplot as plt

    def save(figure, filename):
        try:
            figure.savefig(stage / filename, dpi=180, bbox_inches="tight")
        finally:
            plt.close(figure)

    learning = plot_history(history)
    for axis in learning.axes:
        axis.axvline(best_epoch, color="0.55", linewidth=1, linestyle=":")
    save(learning, "learning_curves.png")
    figure, axis = plt.subplots(figsize=(11, 9), layout="constrained")
    image = axis.imshow(validation["confusion_matrix"], cmap="Blues")
    labels = [name.replace("_", " ") for name in dataset.class_names]
    axis.set(xticks=range(len(labels)), yticks=range(len(labels)), xlabel="Predicted breed", ylabel="True breed",
             title=f"VAL confusion matrix at selected epoch {best_epoch}")
    axis.set_xticklabels(labels, rotation=65, ha="right", fontsize=7)
    axis.set_yticklabels(labels, fontsize=7)
    figure.colorbar(image, ax=axis, label="Images")
    save(figure, "confusion_matrix.png")
    groups = []
    for correct, name in ((True, "Correctly classified"), (False, "Incorrectly classified")):
        examples = [(row["matrix_row"], f"{row['image_id']}\nTrue: {row['true_breed']}\nPred: {row['predicted_breed']}")
                    for row in predictions if (row["class_id"] == row["predicted_class_id"]) == correct]
        groups.append((name, examples[:4]))
    save(image_figure(dataset, preprocessing, groups, title=f"VAL predictions at selected epoch {best_epoch}"),
         "val_examples.png")


def finish_trial(trial, trainer, store, latest, dataset, preprocessing, counts, final_budget, *, attempt=None):
    import torch
    from .training_engine import evaluate

    selection = latest.history["selection"]
    if not selection["stop_reason"]:
        raise ValueError("Final artifacts require a stopped training history")
    best = trainer.restore_best(store, latest)
    history = latest.history["epochs"]
    validation = history[best.epoch - 1]["validation"]
    predictions = prediction_rows(dataset, validation["predictions"])
    start = perf_counter()
    replay = evaluate(trainer.model, trainer.val_loader, trainer.device, trainer.precision)
    pipeline_seconds = perf_counter() - start
    changes = sum(a["predicted_class_id"] != b["predicted_class_id"]
                  for a, b in zip(validation["predictions"], replay["predictions"]))
    train = [row["train"] for row in history]
    result = {
        "schema": 1, "trial_id": trial.id, "architecture": trial.architecture, "learning_rate": trial.learning_rate,
        "identity": latest.history["identity"], "val_accuracy": validation["accuracy"],
        "val_macro_f1": validation["macro_f1"], "best_epoch": best.epoch,
        "epochs_completed": latest.epoch, "stop_reason": selection["stop_reason"],
        "parameter_counts": counts, "model_tensor_bytes": counts["parameter_bytes"] + counts["buffer_bytes"],
        "training_seconds": sum(row["elapsed_seconds"] for row in train),
        "training_timing_scope": "Committed TRAIN epochs including data iteration, transfer and updates, excluding VAL, checkpoint I/O, setup and discarded work",
        "validation_forward_seconds": validation["inference_seconds"], "validation_forward_scope": FORWARD_TIMING,
        "validation_forward_seconds_per_image": validation["inference_seconds"] / validation["samples"],
        "validation_pipeline_seconds": pipeline_seconds, "validation_pipeline_scope": PIPELINE_TIMING,
        "validation_pipeline_seconds_per_image": pipeline_seconds / replay["samples"],
        "best_checkpoint_replay_forward_seconds": replay["inference_seconds"],
        "best_checkpoint_replay_prediction_changes": changes,
        "training_precision": trainer.precision, "inference_precision": trainer.precision,
        "val_samples": validation["samples"], "actual_test_tensors_loaded": 0, "actual_test_metrics_computed": 0,
        "latest_checkpoint": checkpoint_reference(latest),
        "best_checkpoint": checkpoint_reference(best),
        "best_checkpoint_bytes": best.marker["files"]["checkpoint.pt"]["size"],
        "latest_checkpoint_bytes": latest.marker["files"]["checkpoint.pt"]["size"],
    }
    if attempt is not None:
        result["finalization_runtime"] = read_json(attempt)["runtime"]
        result["runtime_attempt_records"] = {path.name: record(path) for path in sorted(store.root.glob("attempt-*.json"))}
    for key in ("attempted_steps", "successful_steps", "amp_skipped_steps"):
        result[key] = sum(row[key] for row in train)
    for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
        result[key] = max((row[key] for row in train if row[key] is not None), default=None)
    with TemporaryDirectory(prefix="classification-result-", dir=store.staging) as temporary:
        stage = Path(temporary)
        state_path = stage / "best_model_state.pt"
        full_state = trainer.model.state_dict()
        for key in full_state:
            full_state[key] = full_state[key].detach().cpu()
        torch.save(full_state, state_path)
        result["model_weights_bytes"] = state_path.stat().st_size
        write_json(stage / "result.json", result)
        write_json(stage / "history.json", latest.history)
        write_json(stage / "confusion_matrix.json", {"class_names": list(dataset.class_names),
                                                      "orientation": "rows=true, columns=predicted",
                                                      "matrix": validation["confusion_matrix"]})
        write_csv(stage / "per_class.csv", per_class(validation["confusion_matrix"], dataset.class_names))
        write_csv(stage / "val_predictions.csv", predictions)
        _save_figures(stage, history, validation, predictions, dataset, preprocessing, best.epoch)
        inventory = {path.name: record(path) for path in stage.iterdir()}
        if sum(entry["size"] for entry in inventory.values()) > final_budget:
            raise RuntimeError("Staged final evidence exceeds its storage allowance")
        directory = store.root / f"result-{uuid4().hex}"
        directory.mkdir()
        for name, expected in inventory.items():
            copy_new(stage / name, directory / name)
            if record(directory / name) != expected:
                raise OSError(f"Final artifact persistent readback failed: {name}")
    digest = seal_final(directory, result)
    return {**result, "directory": str(directory), "completion_sha256": digest}


def comparison(trials, statuses, reference):
    completed = [statuses[trial.id]["result"] for trial in trials if statuses[trial.id]["status"] == "completed"]
    order = {trial.id: index for index, trial in enumerate(trials)}
    completed.sort(key=lambda row: (-row["val_accuracy"], -row["val_macro_f1"], order[row["trial_id"]]))
    keys = ("trial_id", "architecture", "learning_rate", "val_accuracy", "val_macro_f1", "best_epoch",
            "epochs_completed", "stop_reason", "training_seconds", "validation_forward_seconds_per_image",
            "validation_pipeline_seconds_per_image", "model_weights_bytes", "best_checkpoint_bytes",
            "peak_allocated_bytes", "peak_reserved_bytes", "training_precision", "completion_sha256")
    rows = []
    for rank, result in enumerate(completed, start=1):
        row = {key: result[key] for key in keys}
        rows.append({"rank": rank, **row, "total_parameters": result["parameter_counts"]["total"],
                     "trainable_parameters": result["parameter_counts"]["trainable"],
                     "timing_scope": f"{FORWARD_TIMING}. {PIPELINE_TIMING}."})
    return {"rows": [*rows, reference], "best_trial": rows[0]["trial_id"] if rows else None,
            "trial_status": {trial.id: statuses[trial.id]["status"] for trial in trials}}


def save_comparison(root, summary):
    directory = root / "comparisons" / f"comparison-{uuid4().hex}"
    if directory.resolve() != directory:
        raise ValueError("Use a direct comparison output directory")
    directory.mkdir(parents=True)
    write_csv(directory / "comparison.csv", summary["rows"])
    write_json(directory / "comparison.json", summary)
    publish_json(directory / "completion.json", {"schema": 1, "files": {
        name: record(directory / name) for name in ("comparison.csv", "comparison.json")}})
    return directory

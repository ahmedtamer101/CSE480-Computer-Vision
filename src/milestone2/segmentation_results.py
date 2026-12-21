"""Final VAL results of one trial, the trials table (Table 2.2 precursor), the chosen setting and figures.

A finished trial gets one sealed folder result-<hex>/ that is never changed. Summaries are written
to new sealed folders from these saved results only: nothing is trained or re-evaluated there.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np

from .experiment_results import write_csv
from .experiment_storage import _verify_reference, checkpoint_reference, publish_json, record
from .files import copy_new, read_json, write_json
from .segmentation_config import CLASS_NAMES, choose_best, ranking_key
from .training_config import fingerprint


TEST_NOTE = "filled once at final evaluation"
FORWARD_SCOPE = ("Synchronized batched model forward on the GPU, FP16, batch 16, per VAL image; excludes image "
                 "reading, decoding, resizing, transfer to the GPU and metric computation")
PIPELINE_SCOPE = ("Wall time of one full VAL pass with the best weights, per image: reading and checking files, "
                  "decoding, resizing, transfer, forward and metrics")
TRAINING_SCOPE = "Sum of the TRAIN epoch times; excludes VAL, checkpoint saving and setup"
RESULT_FILES = {"result.json", "history.json", "confusion_matrix.json", "per_class_iou.csv", "val_per_image.csv",
                "val_predicted_masks.npz", "val_examples.npz", "best_model_state.pt"}
TRIAL_COLUMNS = (
    "rank", "trial_index", "trial_id", "status", "chosen", "learning_rate", "best_epoch", "epochs_run",
    "stop_reason", "val_mean_iou", "val_iou_pet", "val_iou_background", "val_iou_border", "val_pixel_accuracy",
    "val_loss", "training_seconds", "inference_ms_per_image", "pipeline_ms_per_image", "total_parameters",
    "pretrained_parameters", "new_parameters", "peak_allocated_bytes", "peak_reserved_bytes", "attempted_steps",
    "successful_steps", "amp_skipped_steps", "final_amp_scale", "training_precision", "best_checkpoint_sha256",
    "latest_checkpoint_sha256", "best_weights_sha256", "completion_sha256", "error_type", "error_text",
)


# ---- Fixed VAL examples ------------------------------------------------------------------------------

def example_positions(per_image, config):
    """Fixed VAL rows for the example figure, chosen from the ground truth only (never from predictions)."""
    rule = config["examples"]
    fixed = [position for position in rule["fixed_val_positions"] if position < len(per_image)]
    by_border = sorted(range(len(per_image)), key=lambda i: (-per_image[i]["border_share"], i))
    hard = [position for position in by_border if position not in fixed][:rule["highest_border_share"]]
    return [(position, "fixed position") for position in fixed] + [(position, "large border share") for position in hard]


def _example_arrays(dataset, predicted, per_image, config):
    """Images (uint8 RGB, 256 x 256, no augmentation), true masks and predicted masks of the fixed examples."""
    import torch

    mean = torch.tensor(config["preprocessing"]["mean"]).view(3, 1, 1)
    std = torch.tensor(config["preprocessing"]["std"]).view(3, 1, 1)
    chosen = example_positions(per_image, config)
    images, truths, ids, reasons = [], [], [], []
    for position, reason in chosen:
        image, mask, image_id = dataset[position]
        images.append(((image * std + mean).clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).numpy())
        truths.append(mask.numpy().astype(np.uint8))
        ids.append(image_id)
        reasons.append(reason)
    return {"positions": np.array([position for position, _ in chosen]), "image_ids": np.array(ids),
            "reasons": np.array(reasons), "images": np.stack(images), "true_masks": np.stack(truths),
            "predicted_masks": predicted[[position for position, _ in chosen]].numpy()}


# ---- Finishing one trial --------------------------------------------------------------------------------

def finish_trial(trial, trainer, store, latest, counts, final_budget, *, attempt=None):
    """Reload the best epoch, replay it on VAL, save all final files and seal them in a new folder."""
    import torch
    from .segmentation_training import evaluate

    selection = latest.history["selection"]
    if not selection["stop_reason"]:
        raise ValueError("Final results need a finished (stopped) training history")
    best = trainer.restore_best(store, latest)
    history = latest.history["epochs"]
    validation = history[best.epoch - 1]["validation"]
    start = perf_counter()
    replay = evaluate(trainer.model, trainer.val_loader, trainer.device, trainer.precision, keep_predictions=True)
    pipeline_seconds = perf_counter() - start
    differing = sum(abs(a - b) for row_a, row_b in zip(validation["confusion_matrix"], replay["confusion_matrix"])
                    for a, b in zip(row_a, row_b)) // 2
    train = [row["train"] for row in history]
    config = trainer.config
    result = {
        "schema": 1, "trial_id": trial.id, "trial_index": trial.index, "learning_rate": trial.learning_rate,
        "identity": latest.history["identity"], "best_epoch": best.epoch, "epochs_completed": latest.epoch,
        "stop_reason": selection["stop_reason"],
        "val_mean_iou": validation["mean_iou"], "val_pixel_accuracy": validation["pixel_accuracy"],
        "val_per_class_iou": dict(zip(CLASS_NAMES, validation["per_class_iou"])), "val_loss": validation["loss"],
        "val_samples": validation["samples"], "val_pixels": validation["pixels"],
        "parameter_counts": {key: counts[key] for key in ("total", "pretrained", "new", "trainable", "frozen",
                                                          "parameter_bytes", "buffer_bytes")},
        "training_seconds": sum(row["elapsed_seconds"] for row in train), "training_timing_scope": TRAINING_SCOPE,
        "inference_seconds_per_image": validation["inference_seconds_per_image"], "inference_timing_scope": FORWARD_SCOPE,
        "pipeline_seconds_per_image": pipeline_seconds / replay["samples"], "pipeline_timing_scope": PIPELINE_SCOPE,
        "replay_inference_seconds_per_image": replay["inference_seconds_per_image"],
        "replay_confusion_matrix_matches": replay["confusion_matrix"] == validation["confusion_matrix"],
        "replay_differing_pixels": differing,
        "training_precision": trainer.precision, "final_amp_scale": history[-1]["amp_scale_after_epoch"],
        "actual_test_tensors_loaded": 0, "actual_test_metrics_computed": 0,
        "latest_checkpoint": checkpoint_reference(latest), "best_checkpoint": checkpoint_reference(best),
    }
    for key in ("attempted_steps", "successful_steps", "amp_skipped_steps"):
        result[key] = sum(row[key] for row in train)
    for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
        result[key] = max((row[key] for row in train if row[key] is not None), default=None)
    if attempt is not None:
        result["finalization_runtime"] = read_json(attempt)["runtime"]
        result["runtime_attempt_records"] = {path.name: record(path) for path in sorted(store.root.glob("attempt-*.json"))}
    dataset = trainer.val_loader.dataset
    with TemporaryDirectory(prefix="segmentation-result-", dir=store.staging) as temporary:
        stage = Path(temporary)
        state = {key: value.detach().cpu() for key, value in trainer.model.state_dict().items()}
        torch.save(state, stage / "best_model_state.pt")
        result["model_weights_bytes"] = (stage / "best_model_state.pt").stat().st_size
        write_json(stage / "result.json", result)
        write_json(stage / "history.json", latest.history)
        write_json(stage / "confusion_matrix.json", {"class_names": list(CLASS_NAMES), "split": "val",
                                                      "orientation": "rows=true, columns=predicted, pixel counts",
                                                      "epoch": best.epoch, "matrix": validation["confusion_matrix"]})
        write_csv(stage / "per_class_iou.csv", [{"class_id": index, "class": name, "val_iou": iou}
                                                for index, (name, iou) in enumerate(zip(CLASS_NAMES,
                                                                                        validation["per_class_iou"]))])
        write_csv(stage / "val_per_image.csv", [{"position": index, **row} for index, row in enumerate(replay["per_image"])])
        ids = np.array([dataset.metadata(index).image_id for index in range(len(dataset))])
        np.savez_compressed(stage / "val_predicted_masks.npz", image_ids=ids, masks=replay["predicted_masks"].numpy())
        np.savez_compressed(stage / "val_examples.npz",
                            **_example_arrays(dataset, replay["predicted_masks"], replay["per_image"], config))
        inventory = {path.name: record(path) for path in stage.iterdir()}
        if set(inventory) != RESULT_FILES:
            raise RuntimeError("The final result files are incomplete")
        if sum(entry["size"] for entry in inventory.values()) > final_budget:
            raise RuntimeError("The final result files exceed their storage allowance")
        directory = store.root / f"result-{uuid4().hex}"
        directory.mkdir()
        for name, expected in inventory.items():
            copy_new(stage / name, directory / name)
            if record(directory / name) != expected:
                raise OSError(f"Copy verification failed for {name}")
    digest = publish_json(directory / "completion.json", {"schema": 1, "trial_id": trial.id, "files": inventory})
    return {**result, "directory": str(directory), "completion_sha256": digest}


def read_result(trial_root):
    """The sealed result of one trial after re-hashing every file, or None when there is none."""
    trial_root = Path(trial_root)
    if trial_root.resolve() != trial_root:
        raise ValueError("Use direct trial directories")
    sealed = [path for path in trial_root.glob("result-*") if (path / "completion.json").exists()]
    if len(sealed) > 1:
        raise ValueError(f"More than one sealed result in {trial_root}")
    if not sealed:
        return None
    directory = sealed[0]
    marker = read_json(directory / "completion.json")
    inventory = {path.name: record(path) for path in directory.iterdir() if path.name != "completion.json"}
    if marker != {"schema": 1, "trial_id": trial_root.name, "files": inventory} or set(inventory) != RESULT_FILES:
        raise ValueError(f"The sealed result in {directory} changed or is incomplete")
    result = read_json(directory / "result.json")
    if result["trial_id"] != trial_root.name or result["model_weights_bytes"] != inventory["best_model_state.pt"]["size"]:
        raise ValueError(f"The sealed result in {directory} belongs to another trial")
    for name, expected in result.get("runtime_attempt_records", {}).items():
        if not name.startswith("attempt-") or record(trial_root / name) != expected:
            raise ValueError(f"Runtime attempt record changed: {name}")
    for reference in {ref["name"]: ref for ref in (result["latest_checkpoint"], result["best_checkpoint"])}.values():
        _verify_reference(trial_root, reference)
    return {**result, "directory": str(directory), "completion_sha256": record(directory / "completion.json")["sha256"]}


# ---- Table, chosen setting and summary -----------------------------------------------------------------

def _completed_values(result):
    folder = Path(result["directory"])
    iou = result["val_per_class_iou"]
    counts = result["parameter_counts"]
    return {
        "best_epoch": result["best_epoch"], "epochs_run": result["epochs_completed"],
        "stop_reason": result["stop_reason"], "val_mean_iou": result["val_mean_iou"],
        "val_iou_pet": iou["pet"], "val_iou_background": iou["background"], "val_iou_border": iou["border"],
        "val_pixel_accuracy": result["val_pixel_accuracy"], "val_loss": result["val_loss"],
        "training_seconds": result["training_seconds"],
        "inference_ms_per_image": 1000 * result["inference_seconds_per_image"],
        "pipeline_ms_per_image": 1000 * result["pipeline_seconds_per_image"],
        "total_parameters": counts["total"], "pretrained_parameters": counts["pretrained"],
        "new_parameters": counts["new"], "final_amp_scale": result["final_amp_scale"],
        "best_checkpoint_sha256": result["best_checkpoint"]["checkpoint"]["sha256"],
        "latest_checkpoint_sha256": result["latest_checkpoint"]["checkpoint"]["sha256"],
        "best_weights_sha256": read_json(folder / "completion.json")["files"]["best_model_state.pt"]["sha256"],
        **{key: result[key] for key in ("peak_allocated_bytes", "peak_reserved_bytes", "attempted_steps",
                                        "successful_steps", "amp_skipped_steps", "training_precision",
                                        "completion_sha256")},
    }


def trial_rows(trials, statuses, plan_sha256):
    """One row per pre-registered trial, in plan order. Missing, incomplete and failed trials stay visible."""
    rows = []
    for trial in trials:
        state = statuses[trial.id]
        row = dict.fromkeys(TRIAL_COLUMNS)
        row.update(trial_index=trial.index, trial_id=trial.id, status=state["status"], learning_rate=trial.learning_rate,
                   chosen="")
        if state["status"] == "completed":
            identity = state["result"]["identity"]
            if identity["trial"] != {"index": trial.index, "id": trial.id, "learning_rate": trial.learning_rate} \
                    or identity["plan_sha256"] != plan_sha256:
                raise ValueError(f"The sealed result of {trial.id} does not match the pre-registered plan")
            row.update(_completed_values(state["result"]))
        elif state["status"] == "failed":
            failure = state["latest_recorded_failure"]
            row.update(error_type=failure["error_type"], error_text=failure["reason"])
        rows.append(row)
    for rank, row in enumerate(sorted((row for row in rows if row["status"] == "completed"), key=ranking_key), 1):
        row["rank"] = rank
    best = choose_best(rows)
    if best is not None:
        best["chosen"] = "yes"
    return rows


def chosen_setting(rows, config, plan_sha256):
    """The best completed trial. It is "final" only when no trial is still missing or incomplete."""
    best = choose_best(rows)
    counts = {name: sum(row["status"] == name for row in rows) for name in ("completed", "failed", "incomplete", "missing")}
    final = counts["missing"] + counts["incomplete"] == 0
    choice = {"schema": 1, "choice": "final" if final else "provisional", "trial_status_counts": counts,
              "selection_rule": config["selection"]["across_trials"], "selection_split": "val",
              "plan_sha256": plan_sha256, "test_mean_iou": None, "test_per_class_iou": None,
              "test_pixel_accuracy": None, "test_note": TEST_NOTE}
    if best is None:
        return {**choice, "trial_id": None, "note": "No trial is completed yet."}
    keys = ("trial_id", "trial_index", "learning_rate", "best_epoch", "epochs_run", "val_mean_iou", "val_iou_pet",
            "val_iou_background", "val_iou_border", "val_pixel_accuracy", "training_seconds",
            "inference_ms_per_image", "total_parameters", "pretrained_parameters", "new_parameters",
            "best_checkpoint_sha256", "best_weights_sha256", "completion_sha256")
    return {**choice, **{key: best[key] for key in keys}}


def table_2_2(rows):
    """Rows for the course's Table 2.2. The TEST cells stay empty until the final evaluation."""
    table = []
    for row in rows:
        table.append({
            "Trial": row["trial_index"], "Learning rate": row["learning_rate"], "Status": row["status"],
            "Best epoch": row["best_epoch"], "Epochs run": row["epochs_run"], "VAL mean IoU": row["val_mean_iou"],
            "VAL IoU pet": row["val_iou_pet"], "VAL IoU background": row["val_iou_background"],
            "VAL IoU border": row["val_iou_border"], "VAL pixel accuracy": row["val_pixel_accuracy"],
            "Training time (s)": row["training_seconds"],
            "Inference time (ms per image, GPU forward, FP16, batch 16)": row["inference_ms_per_image"],
            "Chosen setting": row["chosen"],
            f"TEST mean IoU ({TEST_NOTE})": None, f"TEST per-class IoU ({TEST_NOTE})": None,
            f"TEST pixel accuracy ({TEST_NOTE})": None,
        })
    return table


def save_figures(directory, rows, folders):
    """All figures of a summary, from the saved result folders of the completed trials."""
    import matplotlib.pyplot as plt
    from .segmentation_figures import plot_confusion, plot_examples, plot_per_class_iou, plot_training_curves

    def save(figure, name):
        try:
            figure.savefig(directory / name, dpi=160, bbox_inches="tight")
        finally:
            plt.close(figure)

    labels = {row["trial_id"]: f"trial {row['trial_index']}: LR {row['learning_rate']:g}" for row in rows}
    completed = [row for row in rows if row["trial_id"] in folders]
    histories = {labels[row["trial_id"]]: read_json(folders[row["trial_id"]] / "history.json")["epochs"]
                 for row in completed}
    save(plot_training_curves(histories, {labels[row["trial_id"]]: row["best_epoch"] for row in completed}),
         "training_curves.png")
    best = choose_best(rows)
    folder = folders[best["trial_id"]]
    title = f"chosen trial {best['trial_index']} (LR {best['learning_rate']:g}), epoch {best['best_epoch']}"
    save(plot_per_class_iou([best["val_iou_pet"], best["val_iou_background"], best["val_iou_border"]],
                            best["val_mean_iou"], f"VAL IoU per class, {title}"), "chosen_per_class_iou.png")
    save(plot_confusion(read_json(folder / "confusion_matrix.json")["matrix"],
                        f"VAL pixel confusion matrix (row-normalised)\n{title}"), "chosen_confusion_matrix.png")
    with np.load(folder / "val_examples.npz") as examples:
        captions = [f"VAL {image_id}\n({reason})" for image_id, reason in zip(examples["image_ids"], examples["reasons"])]
        save(plot_examples(examples["images"], examples["true_masks"], examples["predicted_masks"], captions,
                           f"VAL predictions next to the ground truth, {title}"), "chosen_val_examples.png")


def publish_summary(root, trials, statuses, config, plan_sha256, *, figures=False):
    """Write a new sealed summary folder from saved results. Earlier summaries stay unchanged."""
    rows = trial_rows(trials, statuses, plan_sha256)
    chosen = chosen_setting(rows, config, plan_sha256)
    folders = {trial.id: Path(statuses[trial.id]["result"]["directory"]) for trial in trials
               if statuses[trial.id]["status"] == "completed"}
    directory = Path(root) / "summaries" / f"summary-{uuid4().hex}"
    if directory.resolve() != directory:
        raise ValueError("Use a direct summary directory")
    directory.mkdir(parents=True)
    write_csv(directory / "segmentation_trials.csv", rows)
    write_csv(directory / "table_2_2.csv", table_2_2(rows))
    write_json(directory / "chosen_setting.json", chosen)
    if chosen["trial_id"] is not None:
        copy_new(folders[chosen["trial_id"]] / "per_class_iou.csv", directory / "chosen_per_class_iou.csv")
        copy_new(folders[chosen["trial_id"]] / "confusion_matrix.json", directory / "chosen_confusion_matrix.json")
        if figures:
            save_figures(directory, rows, folders)
    files = {path.name: record(path) for path in sorted(directory.iterdir())}
    publish_json(directory / "completion.json", {"schema": 1, "plan_sha256": plan_sha256,
                                                 "config_sha256": fingerprint(config), "files": files})
    return directory


def verify_summary(directory):
    """Recompute every hash in a sealed summary folder."""
    marker = read_json(Path(directory) / "completion.json")
    files = {path.name: record(path) for path in Path(directory).iterdir() if path.name != "completion.json"}
    if files != marker["files"]:
        raise ValueError(f"The sealed summary changed: {directory}")
    return marker

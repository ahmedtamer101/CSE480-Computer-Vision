"""Final VAL results of one Mask R-CNN trial, the trials table (Table 2.3 precursor), the chosen setting and figures.

A finished trial gets one sealed folder result-<hex>/ that is never changed. Summaries are written
to new sealed folders from these saved results only: nothing is trained or re-evaluated there.
"""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np

from .experiment_results import write_csv
from .experiment_storage import _verify_reference, checkpoint_reference, publish_json, record
from .files import copy_new, read_json, write_json
from .instance_config import choose_best, ranking_key
from .training_config import fingerprint


TEST_NOTE = "filled once at final evaluation"
FORWARD_SCOPE = ("Synchronized batched model forward on the GPU, FP16, per VAL image (batch val_batch_size), "
                 "including Mask R-CNN's own resizing, normalisation and mask pasting at the original size; "
                 "excludes image reading and decoding, transfer to the GPU, RLE encoding and COCO evaluation")
PIPELINE_SCOPE = ("Wall time of one full VAL pass with the best weights, per image: reading and checking files, "
                  "decoding, transfer, forward, RLE encoding and COCO evaluation")
TRAINING_SCOPE = "Sum of the TRAIN epoch times; excludes VAL, checkpoint saving and setup"
RESULT_FILES = {"result.json", "history.json", "coco_metrics.json", "val_per_image.csv", "val_detections.json",
                "val_examples.npz", "best_model_state.pt"}
TRIAL_COLUMNS = (
    "rank", "trial_index", "trial_id", "status", "chosen", "learning_rate", "best_epoch", "epochs_run",
    "stop_reason", "val_box_ap50", "val_box_ap", "val_mask_ap50", "val_mask_ap", "val_box_ap75", "val_mask_ap75",
    "val_loss", "training_seconds", "inference_ms_per_image", "pipeline_ms_per_image", "total_parameters",
    "pretrained_parameters", "new_parameters", "peak_allocated_bytes", "peak_reserved_bytes", "attempted_steps",
    "successful_steps", "amp_skipped_steps", "final_amp_scale", "training_precision", "best_checkpoint_sha256",
    "latest_checkpoint_sha256", "best_weights_sha256", "completion_sha256", "error_type", "error_text",
)


# ---- Fixed VAL examples ------------------------------------------------------------------------------

def example_positions(per_image, config):
    """Fixed VAL rows for the example figure, chosen from the ground truth only (never from predictions).

    Four fixed positions, then the images whose pet covers the smallest share of the image (hard cases).
    """
    rule = config["examples"]
    fixed = [position for position in rule["fixed_val_positions"] if position < len(per_image)]
    by_share = sorted(range(len(per_image)), key=lambda i: (per_image[i]["pet_share"], i))
    small = [position for position in by_share if position not in fixed][:rule["smallest_pet_share"]]
    return [(position, "fixed position") for position in fixed] + [(position, "small pet") for position in small]


def _example_arrays(dataset, detections, per_image, config):
    """Original-size image, true mask and box, and the predicted instances above the score threshold of each example."""
    from pycocotools import mask as mask_utils

    from .instance_data import mask_to_box

    threshold = config["examples"]["score_threshold"]
    chosen = example_positions(per_image, config)
    arrays = {"positions": np.array([position for position, _ in chosen]),
              "image_ids": np.array([dataset.metadata(position).image_id for position, _ in chosen]),
              "reasons": np.array([reason for _, reason in chosen]), "score_threshold": np.array(threshold)}
    for number, (position, _) in enumerate(chosen):
        image, truth = dataset.load_pair(position)
        rows = [row for row in detections if row["image_id"] == position + 1 and row["score"] >= threshold]
        masks = [mask_utils.decode({"size": row["segmentation"]["size"],
                                    "counts": row["segmentation"]["counts"].encode("ascii")}) for row in rows]
        arrays[f"image_{number}"] = np.array(image, dtype=np.uint8)
        arrays[f"true_mask_{number}"] = truth
        arrays[f"true_box_{number}"] = np.array(mask_to_box(truth))
        arrays[f"masks_{number}"] = (np.stack(masks) if masks else np.zeros((0, *truth.shape), dtype=np.uint8))
        arrays[f"boxes_{number}"] = np.array([[x, y, x + w, y + h] for x, y, w, h in (row["bbox"] for row in rows)]
                                             ).reshape(-1, 4)
        arrays[f"scores_{number}"] = np.array([row["score"] for row in rows])
    return arrays


def load_examples(path):
    """The saved examples as a list of dictionaries for plot_instance_examples."""
    with np.load(path) as saved:
        examples = []
        for number, (image_id, reason) in enumerate(zip(saved["image_ids"], saved["reasons"])):
            examples.append({"caption": f"VAL {image_id} ({reason})", "image": saved[f"image_{number}"],
                             "true_mask": saved[f"true_mask_{number}"], "true_box": saved[f"true_box_{number}"],
                             "masks": saved[f"masks_{number}"], "boxes": saved[f"boxes_{number}"],
                             "scores": saved[f"scores_{number}"]})
        return examples, float(saved["score_threshold"])


# ---- Finishing one trial --------------------------------------------------------------------------------

def _mean(values):
    values = [value for value in values if value is not None]
    return math.fsum(values) / len(values) if values else None


def finish_trial(trial, trainer, store, latest, counts, final_budget, *, attempt=None):
    """Reload the best epoch, replay it on VAL, save all final files and seal them in a new folder."""
    import torch
    from .instance_training import evaluate

    selection = latest.history["selection"]
    if not selection["stop_reason"]:
        raise ValueError("Final results need a finished (stopped) training history")
    best = trainer.restore_best(store, latest)
    history = latest.history["epochs"]
    validation = history[best.epoch - 1]["validation"]
    threshold = trainer.config["pet_iou_comparison"]["score_threshold"]
    start = perf_counter()
    replay = evaluate(trainer.model, trainer.val_loader, trainer.device, trainer.precision,
                      union_score_threshold=threshold, keep_predictions=True)
    pipeline_seconds = perf_counter() - start
    train = [row["train"] for row in history]
    result = {
        "schema": 1, "trial_id": trial.id, "trial_index": trial.index, "learning_rate": trial.learning_rate,
        "identity": latest.history["identity"], "best_epoch": best.epoch, "epochs_completed": latest.epoch,
        "stop_reason": selection["stop_reason"],
        **{f"val_{key}": validation[key] for key in ("box_ap", "box_ap50", "mask_ap", "mask_ap50")},
        "val_box_ap75": validation["box"]["ap75"], "val_mask_ap75": validation["mask"]["ap75"],
        "val_loss": validation["val_loss"], "val_samples": validation["samples"],
        "val_detections": validation["detections"],
        "val_mean_image_union_pet_iou": _mean(row["union_pet_iou"] for row in replay["per_image"]),
        "parameter_counts": {key: counts[key] for key in ("total", "pretrained", "new", "trainable", "frozen",
                                                          "parameter_bytes", "buffer_bytes")},
        "training_seconds": sum(row["elapsed_seconds"] for row in train), "training_timing_scope": TRAINING_SCOPE,
        "inference_seconds_per_image": validation["inference_seconds_per_image"], "inference_timing_scope": FORWARD_SCOPE,
        "pipeline_seconds_per_image": pipeline_seconds / replay["samples"], "pipeline_timing_scope": PIPELINE_SCOPE,
        "replay_inference_seconds_per_image": replay["inference_seconds_per_image"],
        "replay_mask_ap": replay["mask_ap"], "replay_box_ap": replay["box_ap"],
        "replay_ap_max_abs_difference": max(abs(replay[key] - validation[key])
                                            for key in ("box_ap", "box_ap50", "mask_ap", "mask_ap50")),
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
    with TemporaryDirectory(prefix="instance-result-", dir=store.staging) as temporary:
        stage = Path(temporary)
        state = {key: value.detach().cpu() for key, value in trainer.model.state_dict().items()}
        torch.save(state, stage / "best_model_state.pt")
        result["model_weights_bytes"] = (stage / "best_model_state.pt").stat().st_size
        write_json(stage / "result.json", result)
        write_json(stage / "history.json", latest.history)
        write_json(stage / "coco_metrics.json", {"split": "val", "epoch": best.epoch, "evaluator": "pycocotools",
                                                 "box": validation["box"], "mask": validation["mask"],
                                                 "replay_box": replay["box"], "replay_mask": replay["mask"]})
        write_csv(stage / "val_per_image.csv", replay["per_image"])
        write_json(stage / "val_detections.json", {"format": "COCO results, category 1 = pet, image_id = VAL position + 1",
                                                   "image_ids": [dataset.metadata(i).image_id for i in range(len(dataset))],
                                                   "detections": replay["coco_detections"]})
        np.savez_compressed(stage / "val_examples.npz",
                            **_example_arrays(dataset, replay["coco_detections"], replay["per_image"], trainer.config))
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
    counts = result["parameter_counts"]
    return {
        "best_epoch": result["best_epoch"], "epochs_run": result["epochs_completed"],
        "stop_reason": result["stop_reason"],
        **{key: result[key] for key in ("val_box_ap50", "val_box_ap", "val_mask_ap50", "val_mask_ap", "val_box_ap75",
                                        "val_mask_ap75", "val_loss", "training_seconds")},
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
              "plan_sha256": plan_sha256, "test_box_ap50": None, "test_box_ap": None, "test_mask_ap50": None,
              "test_mask_ap": None, "test_pet_iou_comparison": None, "test_note": TEST_NOTE}
    if best is None:
        return {**choice, "trial_id": None, "note": "No trial is completed yet."}
    keys = ("trial_id", "trial_index", "learning_rate", "best_epoch", "epochs_run", "val_box_ap50", "val_box_ap",
            "val_mask_ap50", "val_mask_ap", "training_seconds", "inference_ms_per_image", "total_parameters",
            "pretrained_parameters", "new_parameters", "best_checkpoint_sha256", "best_weights_sha256",
            "completion_sha256")
    return {**choice, **{key: best[key] for key in keys}}


def table_2_3(rows):
    """Rows for the course's Table 2.3. The TEST cells stay empty until the final evaluation."""
    table = []
    for row in rows:
        table.append({
            "Trial": row["trial_index"], "Learning rate": row["learning_rate"], "Status": row["status"],
            "Best epoch": row["best_epoch"], "Epochs run": row["epochs_run"],
            "VAL box AP (IoU 0.50)": row["val_box_ap50"], "VAL box AP (IoU 0.50:0.95)": row["val_box_ap"],
            "VAL mask AP (IoU 0.50)": row["val_mask_ap50"], "VAL mask AP (IoU 0.50:0.95)": row["val_mask_ap"],
            "Training time (s)": row["training_seconds"],
            "Inference time (ms per image, GPU forward, FP16)": row["inference_ms_per_image"],
            "Chosen setting": row["chosen"],
            f"TEST box AP (IoU 0.50) ({TEST_NOTE})": None, f"TEST box AP (IoU 0.50:0.95) ({TEST_NOTE})": None,
            f"TEST mask AP (IoU 0.50) ({TEST_NOTE})": None, f"TEST mask AP (IoU 0.50:0.95) ({TEST_NOTE})": None,
        })
    return table


FIGURES = ("training_curves.png", "val_ap_bars.png", "chosen_ap_per_iou_threshold.png", "chosen_val_examples.png")


def save_figures(directory, rows, folders):
    """All figures of a summary, from the saved result folders of the completed trials."""
    import matplotlib.pyplot as plt
    from .instance_figures import plot_ap_bars, plot_ap_per_threshold, plot_instance_examples, plot_training_curves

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
    bars = [{"label": labels[row["trial_id"]], **{key: row[f"val_{key}"] for key in
                                                   ("box_ap50", "box_ap", "mask_ap50", "mask_ap")}} for row in completed]
    save(plot_ap_bars(bars, labels[best["trial_id"]]), "val_ap_bars.png")
    folder = folders[best["trial_id"]]
    title = f"chosen trial {best['trial_index']} (LR {best['learning_rate']:g}), epoch {best['best_epoch']}"
    metrics = read_json(folder / "coco_metrics.json")
    save(plot_ap_per_threshold(metrics["box"]["ap_per_iou_threshold"], metrics["mask"]["ap_per_iou_threshold"],
                               f"VAL AP at each IoU threshold, {title}"), "chosen_ap_per_iou_threshold.png")
    examples, threshold = load_examples(folder / "val_examples.npz")
    save(plot_instance_examples(examples, f"VAL predictions (score >= {threshold:g}) next to the ground truth, {title}"),
         "chosen_val_examples.png")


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
    write_csv(directory / "instance_trials.csv", rows)
    write_csv(directory / "table_2_3.csv", table_2_3(rows))
    write_json(directory / "chosen_setting.json", chosen)
    if chosen["trial_id"] is not None:
        copy_new(folders[chosen["trial_id"]] / "coco_metrics.json", directory / "chosen_coco_metrics.json")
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

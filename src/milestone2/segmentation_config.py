"""Pre-registered plan and selection rules of the semantic segmentation trials.

The three trials differ only in their learning rate. They were written to a plan file with a
SHA-256 hash before any training. The same hash is stored in PLAN_SHA256 below, so any later
change to the plan or to the configuration is detected and training refuses to start.

This module needs only the standard library. It never opens an image, a mask or a split file.
"""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

from .experiment_protocol import AMP
from .files import read_json, write_json
from .training_config import fingerprint


CONFIG_PATH = "configs/milestone2/semantic_segmentation_v1.json"
PLAN_PATH = "configs/milestone2/semantic_segmentation_plan_v1.json"
PLAN_SHA256 = "ccbb4403649916f693d4ea1a6036d1156aa5c586dd3407f6ae27f998fcbf3052"

CLASS_NAMES = ("pet", "background", "border")
# Raw trimap value -> training label. Any other raw value is rejected.
RAW_TO_LABEL = {1: 0, 2: 1, 3: 2}
LEARNING_RATES = (0.0001, 0.0003, 0.001)


@dataclass(frozen=True)
class SegmentationTrial:
    """One pre-registered trial. Only the learning rate changes between trials."""

    index: int
    id: str
    learning_rate: float

    def settings(self):
        return {"learning_rate": self.learning_rate}


def _config_body(config):
    """The configuration without its own plan_sha256 field, which is what the plan hash covers."""
    return {key: value for key, value in config.items() if key != "plan_sha256"}


def load_config(source):
    """Read the configuration and check the decisions that must never change."""
    config = read_json(Path(source) / CONFIG_PATH)
    data, training = config["data"], config["training"]
    mapping = {int(raw): label for raw, label in data["label_mapping"]["raw_trimap_to_label"].items()}
    if (config["schema"] != 1 or config["task"] != "semantic_segmentation" or config["version"] != "1.0.0"
            or data["splits_used"] != ["train", "val"] or mapping != RAW_TO_LABEL
            or tuple(data["label_mapping"]["class_names"]) != CLASS_NAMES):
        raise ValueError("Unsupported semantic segmentation configuration")
    if (config["preprocessing"]["size"] != [256, 256] or config["preprocessing"]["mask_interpolation"] != "nearest"
            or config["model"]["num_classes"] != 3 or config["model"]["encoder_weights"] != "ResNet34_Weights.IMAGENET1K_V1"):
        raise ValueError("The PDF requires 256 x 256 inputs, nearest-neighbour masks and three classes")
    if (config["loss"] != {"name": "pixel-wise cross-entropy", "class_weights": None, "label_smoothing": 0.0,
                           "dice_term": False, "reduction": "mean over all pixels of a batch"}
            or config["optimizer"]["name"] != "adamw" or training["amp_grad_scaler"] != AMP
            or training["batch_size"] != 16 or training["seed"] != 42 or training["num_workers"] != 0
            or training["early_stopping"] != {"metric": "val_mean_iou", "patience": 5}
            or training["max_epochs"] != 25 or config["schedule"]["t_max_epochs"] != training["max_epochs"]):
        raise ValueError("The fixed training protocol differs from the registered decisions")
    if config["selection"]["split"] != "val":
        raise PermissionError("Settings are selected on VAL only")
    rates = tuple(row["learning_rate"] for row in config["trials"])
    if rates != LEARNING_RATES or [row["index"] for row in config["trials"]] != [1, 2, 3]:
        raise ValueError("The three registered trials must use learning rates 1e-4, 3e-4 and 1e-3 in this order")
    return config


def make_plan(config):
    """The plan body and its hash. The hash covers every trial and the whole configuration."""
    body = {"schema": 1, "task": "semantic_segmentation", "config_sha256": fingerprint(_config_body(config)),
            "trials": [dict(row) for row in config["trials"]]}
    return {**body, "plan_sha256": fingerprint(body)}


def check_plan(plan, config, expected_sha256=None):
    """Recompute the plan hash and reject any change to the plan or the configuration."""
    expected = PLAN_SHA256 if expected_sha256 is None else expected_sha256
    body = {key: value for key, value in plan.items() if key != "plan_sha256"}
    if plan.get("plan_sha256") != expected or fingerprint(body) != expected:
        raise ValueError("The segmentation plan differs from the pre-registered plan")
    if body["config_sha256"] != fingerprint(_config_body(config)) or config.get("plan_sha256") != expected:
        raise ValueError("The segmentation configuration changed after the plan was registered")
    if body["trials"] != config["trials"]:
        raise ValueError("The plan and the configuration list different trials")
    trials = tuple(SegmentationTrial(**row) for row in body["trials"])
    if len({trial.id for trial in trials}) != len(trials) or any(
            type(trial.learning_rate) is not float or not math.isfinite(trial.learning_rate)
            or trial.learning_rate <= 0 for trial in trials):
        raise ValueError("The plan has repeated trial names or invalid learning rates")
    return trials


def load_plan(source, expected_sha256=None):
    """Return (configuration, trials) after verifying the pre-registered plan file."""
    config = load_config(source)
    return config, check_plan(read_json(Path(source) / PLAN_PATH), config, expected_sha256)


def write_plan(source):
    """Create the plan file once. An existing plan is never replaced (the file is opened with mode "x")."""
    plan = make_plan(load_config(source))
    write_json(Path(source) / PLAN_PATH, plan)
    return plan


# ---- Selection rules -----------------------------------------------------------------------------

def _score(value):
    """An undefined mean IoU (None) ranks below every real value."""
    return -1.0 if value is None else value


def selection_state(history, patience, max_epochs):
    """Best epoch and early-stopping state of one trial, from its VAL history.

    The best epoch has the highest VAL mean IoU, then the highest VAL pixel accuracy. On an exact tie the
    earlier epoch is kept, because a later epoch must be strictly better to replace it. Training stops
    after `patience` epochs in a row without a better epoch, or after `max_epochs` epochs.
    """
    best, stale = None, 0
    for number, row in enumerate(history, start=1):
        validation = row["validation"]
        if row["epoch"] != number:
            raise ValueError("Epoch numbers must be 1, 2, 3, ... without gaps")
        if stale >= patience or number > max_epochs:
            raise ValueError("History extends beyond the configured stopping point")
        key = (_score(validation["mean_iou"]), validation["pixel_accuracy"])
        if best is None or key > (_score(best["mean_iou"]), best["pixel_accuracy"]):
            best = {"epoch": number, "mean_iou": validation["mean_iou"],
                    "pixel_accuracy": validation["pixel_accuracy"]}
            stale = 0
        else:
            stale += 1
    reason = "patience" if stale >= patience else "max_epochs" if len(history) == max_epochs else None
    return {"best": best, "epochs_without_improvement": stale, "stop_reason": reason}


def ranking_key(row):
    """Order of the trials: VAL mean IoU, then VAL pixel accuracy (both higher first), then lower trial index."""
    return -_score(row["val_mean_iou"]), -row["val_pixel_accuracy"], row["trial_index"]


def choose_best(rows):
    """The best completed trial, or None when no trial is completed yet."""
    completed = [row for row in rows if row["status"] == "completed"]
    return min(completed, key=ranking_key) if completed else None


def trial_record(trial):
    return asdict(trial)

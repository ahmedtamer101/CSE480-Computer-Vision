"""Pre-registered plan and selection rules of the instance segmentation trials (Mask R-CNN).

The three trials differ only in their learning rate. They were written to a plan file with a
SHA-256 hash before any training. The same hash is stored in PLAN_SHA256 below, so any later
change to the plan or to the configuration is detected and training refuses to start.

Main metric (from the course PDF): mask AP averaged over the IoU thresholds 0.50, 0.55, ..., 0.95.

This module needs only the standard library. It never opens an image, a mask or a split file.
"""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

from .experiment_protocol import AMP
from .files import read_json, write_json
from .training_config import fingerprint


CONFIG_PATH = "configs/milestone2/instance_segmentation_v1.json"
PLAN_PATH = "configs/milestone2/instance_segmentation_plan_v1.json"
PLAN_SHA256 = "a9a52be70ec35555ebf4f0f879270822e82a3aedba0d5f261fa8231568e9fd32"

# Model classes: 0 is the background (implicit in Mask R-CNN), 1 is the single "pet" class.
CLASS_NAMES = ("background", "pet")
PET_LABEL = 1
# The instance mask holds the pixels whose raw trimap value is 1 (pet). The border (3) is NOT merged.
RAW_PET_VALUE = 1
RAW_VALUES = frozenset({1, 2, 3})
LEARNING_RATES = (0.0025, 0.005, 0.01)
COCO_WEIGHT_ENUM = "MaskRCNN_ResNet50_FPN_Weights.COCO_V1"


@dataclass(frozen=True)
class InstanceTrial:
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
    data, training, model = config["data"], config["training"], config["model"]
    if (config["schema"] != 1 or config["task"] != "instance_segmentation" or config["version"] != "1.0.0"
            or data["splits_used"] != ["train", "val"]):
        raise ValueError("Unsupported instance segmentation configuration")
    targets = data["targets"]
    if (targets["raw_trimap_pet_value"] != RAW_PET_VALUE or targets["border_merged_into_mask"] is not False
            or targets["instances_per_image"] != 1 or targets["box"] != "tight box of the instance mask pixels"
            or tuple(targets["class_names"]) != CLASS_NAMES or targets["pet_label"] != PET_LABEL):
        raise ValueError("The registered instance targets are: pet pixels only, one instance, box from the mask")
    if (model["weights"] != COCO_WEIGHT_ENUM or model["num_classes"] != len(CLASS_NAMES)
            or model["trainable_backbone_layers"] != 5):
        raise ValueError("The model must be the COCO Mask R-CNN with new 2-class heads and every layer trained")
    if (config["optimizer"] != {"name": "sgd", "momentum": 0.9, "weight_decay": 0.0001, "nesterov": False}
            or training["amp_grad_scaler"] != AMP or training["seed"] != 42 or training["num_workers"] != 0
            or training["max_epochs"] != 10 or training["early_stopping"] != {"metric": "val_mask_ap", "patience": 3}
            or config["schedule"]["t_max_epochs"] != training["max_epochs"]):
        raise ValueError("The fixed training protocol differs from the registered decisions")
    if config["augmentation"]["train"] != {"horizontal_flip_probability": 0.5,
                                           "flip_applies_to": "image, mask and box together"}:
        raise ValueError("TRAIN augmentation is the paired horizontal flip only")
    if config["selection"]["split"] != "val":
        raise PermissionError("Settings are selected on VAL only")
    rates = tuple(row["learning_rate"] for row in config["trials"])
    if rates != LEARNING_RATES or [row["index"] for row in config["trials"]] != [1, 2, 3]:
        raise ValueError("The three registered trials must use learning rates 0.0025, 0.005 and 0.01 in this order")
    return config


def make_plan(config):
    """The plan body and its hash. The hash covers every trial and the whole configuration."""
    body = {"schema": 1, "task": "instance_segmentation", "config_sha256": fingerprint(_config_body(config)),
            "trials": [dict(row) for row in config["trials"]]}
    return {**body, "plan_sha256": fingerprint(body)}


def check_plan(plan, config, expected_sha256=None):
    """Recompute the plan hash and reject any change to the plan or the configuration."""
    expected = PLAN_SHA256 if expected_sha256 is None else expected_sha256
    body = {key: value for key, value in plan.items() if key != "plan_sha256"}
    if plan.get("plan_sha256") != expected or fingerprint(body) != expected:
        raise ValueError("The instance segmentation plan differs from the pre-registered plan")
    if body["config_sha256"] != fingerprint(_config_body(config)) or config.get("plan_sha256") != expected:
        raise ValueError("The instance segmentation configuration changed after the plan was registered")
    if body["trials"] != config["trials"]:
        raise ValueError("The plan and the configuration list different trials")
    trials = tuple(InstanceTrial(**row) for row in body["trials"])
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


# ---- Learning-rate schedule ------------------------------------------------------------------------

def learning_rate(base, epoch, iteration, iterations_per_epoch, schedule):
    """Learning rate of one TRAIN iteration (epoch counts from 1, iteration from 0).

    1. Cosine over the epochs: lr = base * 0.5 * (1 + cos(pi * (epoch - 1) / T)), constant within an epoch.
    2. Linear warm-up in the first epoch only, as in the torchvision detection reference: the factor
       grows from warmup_factor to 1 over the first min(warmup_max_iterations, iterations - 1) steps.
    """
    epochs = schedule["t_max_epochs"]
    if not 1 <= epoch <= epochs or not 0 <= iteration < iterations_per_epoch:
        raise ValueError("Epoch or iteration outside the registered schedule")
    rate = base * 0.5 * (1 + math.cos(math.pi * (epoch - 1) / epochs))
    warmup = min(schedule["warmup_max_iterations"], iterations_per_epoch - 1)
    if epoch == 1 and iteration < warmup:
        start = schedule["warmup_factor"]
        rate *= start + (1 - start) * iteration / warmup
    return rate


# ---- Selection rules -----------------------------------------------------------------------------

def selection_state(history, patience, max_epochs):
    """Best epoch and early-stopping state of one trial, from its VAL history.

    The best epoch has the highest VAL mask AP (0.50:0.95), then the highest VAL box AP (0.50:0.95). On an
    exact tie the earlier epoch is kept, because a later epoch must be strictly better to replace it.
    Training stops after `patience` epochs in a row without a better epoch, or after `max_epochs` epochs.
    """
    best, stale = None, 0
    for number, row in enumerate(history, start=1):
        validation = row["validation"]
        if row["epoch"] != number:
            raise ValueError("Epoch numbers must be 1, 2, 3, ... without gaps")
        if stale >= patience or number > max_epochs:
            raise ValueError("History extends beyond the configured stopping point")
        key = (validation["mask_ap"], validation["box_ap"])
        if best is None or key > (best["mask_ap"], best["box_ap"]):
            best = {"epoch": number, "mask_ap": validation["mask_ap"], "box_ap": validation["box_ap"]}
            stale = 0
        else:
            stale += 1
    reason = "patience" if stale >= patience else "max_epochs" if len(history) == max_epochs else None
    return {"best": best, "epochs_without_improvement": stale, "stop_reason": reason}


def ranking_key(row):
    """Order of the trials: VAL mask AP, then VAL box AP (both higher first), then the lower trial index."""
    return -row["val_mask_ap"], -row["val_box_ap"], row["trial_index"]


def choose_best(rows):
    """The best completed trial, or None when no trial is completed yet."""
    completed = [row for row in rows if row["status"] == "completed"]
    return min(completed, key=ranking_key) if completed else None


def trial_record(trial):
    return asdict(trial)

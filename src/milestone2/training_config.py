"""Versioned shared classification training settings and checkpoint identity helpers."""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from .files import read_json


CONFIG_PATH = "configs/milestone2/classification_training_v1.json"
PREPROCESSING_SHA256 = "0d5653e6198947ade979adba9c1a46c08fe52c13bf8637a3535a066ef0dce2f1"


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def fingerprint(value):
    return sha256(canonical_json(value)).hexdigest()


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    schema: int = 1
    version: str = "1.0.0"
    num_classes: int = 37
    loss: str = "cross_entropy"
    optimizer: str = "adamw"
    learning_rate: float = 0.0001
    weight_decay: float = 0.0001
    physical_batch_size: int = 16
    effective_batch_size: int = 16
    max_epochs: int = 15
    early_stopping_patience: int = 4
    seed: int = 42
    scheduler: str = "cosine_annealing"
    minimum_learning_rate: float = 0.0
    precision: str = "fp16"
    allow_fp32_fallback: bool = False
    preprocessing_version: str = "1.0.0"

    def __post_init__(self):
        if (type(self.schema) is not int or self.schema != 1 or self.version != "1.0.0"
                or type(self.num_classes) is not int or self.num_classes != 37
                or self.loss != "cross_entropy" or self.optimizer != "adamw"
                or self.scheduler != "cosine_annealing" or self.preprocessing_version != "1.0.0"):
            raise ValueError("Unsupported classification training protocol")
        counts = (self.physical_batch_size, self.effective_batch_size, self.max_epochs, self.early_stopping_patience)
        if any(type(value) is not int or value < 1 for value in counts):
            raise ValueError("Batch sizes, epoch limit and patience must be positive integers")
        if self.physical_batch_size > self.effective_batch_size:
            raise ValueError("Physical batch size must fit the effective batch size")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("Seed must be in [0, 2**63)")
        rates = (self.learning_rate, self.weight_decay, self.minimum_learning_rate)
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in rates):
            raise ValueError("Optimizer and scheduler rates must be finite numbers")
        if not (self.learning_rate > self.minimum_learning_rate >= 0 and self.weight_decay >= 0):
            raise ValueError("Require positive learning rate above the minimum and nonnegative weight decay")
        if self.precision not in ("fp16", "fp32") or type(self.allow_fp32_fallback) is not bool:
            raise ValueError("Expected fp16 or fp32 and an explicit boolean fallback flag")

    @classmethod
    def load(cls, source):
        values = read_json(Path(source) / CONFIG_PATH)
        if not isinstance(values, dict) or values.keys() != cls.__dataclass_fields__.keys():
            raise ValueError("Training configuration must specify exactly the versioned fields")
        return cls(**values)


def resolve_precision(requested, device_type, *, fp16_verified, allow_fp32_fallback):
    """Require a successful current-runtime AMP probe before enabling CUDA FP16."""
    if device_type not in ("cpu", "cuda") or requested not in ("fp16", "fp32"):
        raise ValueError("Unsupported device or precision")
    if requested == "fp32":
        return "fp32"
    if device_type == "cuda" and fp16_verified is True:
        return "fp16"
    if allow_fp32_fallback is True:
        return "fp32"
    raise RuntimeError("FP16 requires verified current-runtime CUDA AMP or explicitly configured FP32 fallback")


def selection_state(history, patience, max_epochs):
    """Rank by validation correct-count, then macro-F1, keeping the earliest exact tie."""
    best = None
    stale = 0
    validation_count = None
    for number, row in enumerate(history, start=1):
        metrics = row["validation"]
        correct, count, f1 = metrics["correct"], metrics["samples"], metrics["macro_f1"]
        if (type(row["epoch"]) is not int or row["epoch"] != number or type(count) is not int or count < 1
                or type(correct) is not int or not 0 <= correct <= count
                or type(f1) not in (float, int) or not 0 <= f1 <= 1
                or metrics["accuracy"] != correct / count or (validation_count is not None and count != validation_count)):
            raise ValueError("Invalid or noncontiguous validation history")
        if stale >= patience or number > max_epochs:
            raise ValueError("History extends beyond the configured stopping point")
        validation_count = count
        if best is None or (correct, f1) > (best["correct"], best["macro_f1"]):
            best = {"epoch": number, "correct": correct, "accuracy": correct / count, "macro_f1": f1}
            stale = 0
        else:
            stale += 1
    reason = "patience" if stale >= patience else "max_epochs" if len(history) == max_epochs else None
    return {"best": best, "epochs_without_improvement": stale, "stop_reason": reason}

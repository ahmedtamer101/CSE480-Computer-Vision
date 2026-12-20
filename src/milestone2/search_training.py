"""Model, loss and training loop for one random search trial.

The existing engine is reused wherever possible. Two things are new here:
1. The number of trainable ViT encoder blocks can be 1, 2 or 4.
2. The training loss can use label smoothing.
"""

from dataclasses import asdict, dataclass, replace
from time import perf_counter

import torch
from torch import nn

from .classification_models import ARCHITECTURES, PetClassifier, TransferSettings, create_classifier
from .experiment_protocol import AMP
from .model_inspection import parameter_counts
from .training_checkpoints import CheckpointError
from .training_config import fingerprint
from .training_engine import (ClassificationTrainer, _architecture, _autocast, _batch, _check_coverage, _check_logits,
                              _loader_split, _optimizer_step, _rng_state, _synchronize, evaluate)


ENCODER_BLOCKS = 12
TOTAL_PARAMETERS = 85_827_109
TRAINABLE_PARAMETERS = {1: 7_117_861, 2: 14_205_733, 4: 28_381_477}


def trainable_modules(depth):
    """Names of the last `depth` encoder blocks plus the final encoder layer norm."""
    if type(depth) is not int or not 1 <= depth <= ENCODER_BLOCKS:
        raise ValueError("The unfreezing depth must be between 1 and 12 encoder blocks")
    blocks = tuple(f"encoder.layers.encoder_layer_{index}" for index in range(ENCODER_BLOCKS - depth, ENCODER_BLOCKS))
    return (*blocks, "encoder.ln")


def build_search_model(trial, *, weights=None, verified_weight=None, inspection=None):
    """Create the standard ViT-B/16 classifier, then apply this trial's dropout and depth.

    The standard model is first compared with the sealed architecture inspection, when given.
    PetClassifier then sets requires_grad and keeps every frozen part in evaluation mode.
    The new head always starts from the same seed, so trials differ only in their settings.
    """
    standard = create_classifier("vit_b_16", weights=weights, verified_weight=verified_weight,
                                 transfer=TransferSettings())
    if inspection is not None:
        expected = inspection["model"]
        if (any(standard.provenance[key] != expected[key] for key in ("module_layout_sha256", "parameter_layout_sha256"))
                or parameter_counts(standard) != inspection["parameters"]):
            raise ValueError("The standard ViT-B/16 differs from the sealed architecture inspection")
    standard.backbone.heads[0].p = trial.dropout
    spec = replace(ARCHITECTURES["vit_b_16"], partial_modules=trainable_modules(trial.unfrozen_blocks))
    transfer = TransferSettings(head_dropout=trial.dropout)
    model = PetClassifier(standard.backbone, spec, transfer)
    provenance = {key: standard.provenance[key] for key in (
        "architecture", "torchvision", "weight_enum", "official_source_url", "weight_file", "pretrained_loaded",
        "head_initialization_seed")}
    provenance["configuration"] = {**standard.provenance["configuration"], **asdict(transfer),
                                   "unfrozen_blocks": trial.unfrozen_blocks}
    model.engine_identity = f"vit_b_16:{fingerprint(provenance)}"
    model.provenance = {**provenance, **_architecture(model, model.engine_identity)}
    counts = parameter_counts(model)
    if (counts["total"], counts["trainable"]) != (TOTAL_PARAMETERS, TRAINABLE_PARAMETERS[trial.unfrozen_blocks]):
        raise ValueError(f"Unexpected parameter counts for depth {trial.unfrozen_blocks}: {counts}")
    return model


class SmoothedCrossEntropy(nn.Module):
    """Sum of the label-smoothed cross-entropy over a batch.

    With smoothing s and K classes, the target is (1 - s) on the true class plus s / K on every class.
    With s = 0 this is the ordinary cross-entropy of the six initial trials.
    """

    def __init__(self, smoothing):
        super().__init__()
        if not 0 <= smoothing < 1:
            raise ValueError("Label smoothing must be in [0, 1)")
        self.loss = nn.CrossEntropyLoss(reduction="sum", label_smoothing=smoothing)

    def forward(self, logits, labels):
        return self.loss(logits, labels)


def train_epoch_smoothed(model, loader, optimizer, config, device, precision, scaler, smoothing):
    """One TRAIN epoch. Same steps as training_engine.train_epoch, with a label-smoothed training loss.

    The reported "loss" is the plain cross-entropy, so TRAIN curves can be compared with VAL curves
    and with other trials. "objective_loss" is the smoothed loss that the optimizer minimises.
    """
    _loader_split(loader, "train")
    if precision not in ("fp16", "fp32") or (precision == "fp16") != (scaler is not None):
        raise ValueError("FP16 requires its GradScaler and FP32 runs without one")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    objective = SmoothedCrossEntropy(smoothing)
    plain = nn.CrossEntropyLoss(reduction="sum")
    effective = config.effective_batch_size
    window = attempted = successful = correct = 0  # window = samples since the last optimizer update
    objective_losses, plain_losses, identities = [], [], []
    _synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for batch in loader:
        images, labels, batch_ids = _batch(batch, device)
        identities.extend(batch_ids)
        offset = 0
        while offset < len(labels):
            size = min(effective - window, len(labels) - offset)
            part = slice(offset, offset + size)
            targets = labels[part]
            with _autocast(precision):
                logits = model(images[part])
                _check_logits(logits, targets)
                loss_sum = objective(logits.float(), targets)
            if not torch.isfinite(loss_sum).item():
                raise FloatingPointError(f"Non-finite TRAIN loss at {batch_ids[offset]}")
            # Divide by the effective batch size, so several small batches add up to one mean gradient.
            normalized = loss_sum / effective
            (normalized if scaler is None else scaler.scale(normalized)).backward()
            objective_losses.append(loss_sum.detach().item())
            plain_losses.append(plain(logits.detach().float(), targets).item())
            correct += (logits.detach().argmax(dim=1) == targets).sum().item()
            offset += size
            window += size
            if window == effective:
                attempted += 1
                successful += _optimizer_step(optimizer, scaler, window, effective)
                window = 0
    _check_coverage(loader, identities)
    if window:  # A smaller last window is rescaled to the mean over its actual samples.
        attempted += 1
        successful += _optimizer_step(optimizer, scaler, window, effective)
    _synchronize(device)
    elapsed = perf_counter() - start
    memory = {"peak_allocated_bytes": None, "peak_reserved_bytes": None}
    if device.type == "cuda":
        memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    return {"samples": len(identities), "correct": correct, "accuracy": correct / len(identities),
            "loss": sum(plain_losses) / len(identities), "objective_loss": sum(objective_losses) / len(identities),
            "sample_order_sha256": fingerprint(identities), "attempted_steps": attempted,
            "successful_steps": successful, "amp_skipped_steps": attempted - successful,
            "elapsed_seconds": elapsed, **memory}


class SearchTrainer(ClassificationTrainer):
    """The existing trainer with label smoothing and the AMP scaler settings of the initial trials."""

    def __init__(self, *arguments, label_smoothing, **options):
        super().__init__(*arguments, **options)
        self.label_smoothing = label_smoothing
        self.context["training_objective"] = {"loss": "cross_entropy", "label_smoothing": label_smoothing}
        if self.scaler is not None:
            self.scaler = torch.amp.GradScaler("cuda", **AMP)

    def fit(self, store, *, resume=False, through_epoch=None):
        """Train, validate and commit one epoch at a time, like ClassificationTrainer.fit."""
        if store.identity != {**self.context, "experiment_id": store.root.name}:
            raise CheckpointError("Checkpoint store and trainer identity differ")
        if getattr(self, "_fit_started", False):
            raise RuntimeError("Create a fresh trainer to resume or restart")
        self._fit_started = True
        limit = self.config.max_epochs if through_epoch is None else through_epoch
        if type(limit) is not int or not 1 <= limit <= self.config.max_epochs:
            raise ValueError("through_epoch must be within the configured epoch limit")
        generation = store.latest()
        history = []
        if generation is not None:
            if not resume:
                raise CheckpointError("Existing experiment requires explicit resume")
            state = store.load(generation)
            self._restore(state)
            history = state["log"]["epochs"]
        for epoch in range(len(history) + 1, limit + 1):
            if generation and generation.history["selection"]["stop_reason"]:
                break
            used_lr = self.optimizer.param_groups[0]["lr"]
            train = train_epoch_smoothed(self.model, self.train_loader, self.optimizer, self.config, self.device,
                                         self.precision, self.scaler, self.label_smoothing)
            validation = evaluate(self.model, self.val_loader, self.device, self.precision)
            advanced = train["successful_steps"] > 0
            if advanced:
                self.scheduler.step()
            history.append({"epoch": epoch, "train": train, "validation": validation, "learning_rate_used": used_lr,
                            "learning_rate_next": self.optimizer.param_groups[0]["lr"], "scheduler_advanced": advanced})
            state = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                     "scheduler": self.scheduler.state_dict(),
                     "scaler": self.scaler.state_dict() if self.scaler else None,
                     "rng": _rng_state(self.train_loader, self.val_loader, self.device)}
            generation = store.commit(state, history, generation)
        return generation


@dataclass(frozen=True)
class SearchModelFactory:
    """Give the trainer a fresh model for every start, resume and trial."""

    trial: object
    weights: str | None = None
    verified_weight: object = None
    inspection: dict | None = None

    def __call__(self):
        return build_search_model(self.trial, weights=self.weights, verified_weight=self.verified_weight,
                                  inspection=self.inspection)

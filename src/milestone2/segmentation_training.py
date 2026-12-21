"""Training loop, VAL evaluation and append-only epoch checkpoints for semantic segmentation.

One epoch:
1. TRAIN: for each batch, compute the pixel-wise cross-entropy (mean over all pixels of the batch),
   back-propagate and let AdamW update every weight. With FP16 the GradScaler skips an update whose
   gradients contain inf or NaN and lowers the loss scale.
2. VAL: predict every VAL pixel without augmentation, accumulate one 3 x 3 confusion matrix and
   compute mean IoU, per-class IoU and pixel accuracy.
3. Save a new checkpoint folder for the epoch (model, AdamW, scheduler, scaler, random-number
   states and the full history, which contains the early-stopping state). Nothing is overwritten.

The file layout and seal format are the same as for the classification trials
(epoch-000001-<12 hex>/checkpoint.pt, history.json, completion.json), so the existing
checkpoint reference checks of experiment_storage work for these folders too.
"""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import torch
from torch import nn

from .experiment_protocol import AMP
from .files import copy_new, regular_file, sha256_file, write_json
from .segmentation_config import selection_state
from .segmentation_data import SemanticSegmentationDataset, make_loader
from .segmentation_metrics import NUM_CLASSES, confusion_matrix, segmentation_scores
from .training_checkpoints import (EXPERIMENT_ID, GENERATION, CheckpointError, Generation, IncompatibleCheckpoint,
                                   _reference_epoch)
from .training_config import canonical_json, fingerprint, is_digest, resolve_precision
from .training_engine import _autocast, _environment, _restore_rng, _rng_state, _synchronize, seed_training


ARTIFACTS = {"checkpoint.pt", "history.json"}


# ---- One TRAIN epoch and one VAL pass ------------------------------------------------------------------

def _batch(batch, device):
    """Check one (images, masks, ids) batch from the loader and move it to the device."""
    images, masks, identities = batch
    if (images.dtype != torch.float32 or images.ndim != 4 or images.shape[1] != 3
            or masks.dtype != torch.int64 or masks.shape != (images.shape[0], *images.shape[2:])
            or len(identities) != len(images)):
        raise ValueError("Expected float32 images [B, 3, H, W], int64 masks [B, H, W] and one ID per image")
    if masks.min() < 0 or masks.max() >= NUM_CLASSES:
        raise ValueError("Mask labels must be 0, 1 or 2")
    return images.to(device), masks.to(device), list(identities)


def _check_logits(logits, masks):
    if logits.shape != (masks.shape[0], NUM_CLASSES, *masks.shape[1:]):
        raise ValueError(f"The model must return logits [B, 3, H, W], got {list(logits.shape)}")
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("Non-finite model logits")


def optimizer_step(optimizer, scaler):
    """Apply one AdamW update. Returns False when the FP16 scaler skipped it because of inf/NaN gradients."""
    if scaler is None:
        gradients = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        if not all(torch.isfinite(gradient).all().item() for gradient in gradients):
            raise FloatingPointError("Non-finite FP32 gradients")
        optimizer.step()
        return True
    scale_before = scaler.get_scale()
    scaler.step(optimizer)    # Skips the update if any gradient is inf or NaN.
    scaler.update()           # Halves the scale after a skipped update.
    return scaler.get_scale() >= scale_before


def train_epoch(model, loader, optimizer, scaler, device, precision):
    """One pass over TRAIN. Returns the mean pixel loss, the TRAIN pixel accuracy, update counts and time."""
    if loader.dataset.split != "train":
        raise PermissionError("train_epoch requires the TRAIN loader")
    model.train()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss_sum, correct, pixels, attempted, successful, identities = 0.0, 0, 0, 0, 0, []
    _synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for batch in loader:
        images, masks, batch_ids = _batch(batch, device)
        identities.extend(batch_ids)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(precision):
            logits = model(images)
            _check_logits(logits, masks)
            batch_loss = criterion(logits.float(), masks)
        if not torch.isfinite(batch_loss).item():
            raise FloatingPointError(f"Non-finite TRAIN loss at {batch_ids[0]}")
        loss = batch_loss / masks.numel()  # Mean cross-entropy over every pixel of the batch.
        (loss if scaler is None else scaler.scale(loss)).backward()
        attempted += 1
        successful += optimizer_step(optimizer, scaler)
        loss_sum += batch_loss.item()
        correct += (logits.detach().argmax(dim=1) == masks).sum().item()
        pixels += masks.numel()
    _synchronize(device)
    elapsed = perf_counter() - start
    if len(identities) != len(loader.dataset) or set(identities) != loader.dataset.ids:
        raise ValueError("TRAIN skipped or repeated an image")
    memory = {"peak_allocated_bytes": None, "peak_reserved_bytes": None}
    if device.type == "cuda":
        memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    return {"samples": len(identities), "pixels": pixels, "loss": loss_sum / pixels, "pixel_accuracy": correct / pixels,
            "sample_order_sha256": fingerprint(identities), "attempted_steps": attempted,
            "successful_steps": successful, "amp_skipped_steps": attempted - successful,
            "elapsed_seconds": elapsed, **memory}


def evaluate(model, loader, device, precision, *, keep_predictions=False):
    """Predict all VAL pixels in the original order. Only the synchronized model forward is timed.

    With keep_predictions=True it also returns the predicted masks (uint8) and one row per image with
    its pixel accuracy, pet IoU and the share of border pixels in the ground truth.
    """
    if loader.dataset.split != "val":
        raise PermissionError("evaluate requires the VAL loader. TEST is locked.")
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    matrix = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64)
    loss_sum, forward_seconds, identities, per_image, predictions = 0.0, 0.0, [], [], []
    with torch.inference_mode():
        for batch in loader:
            images, masks, batch_ids = _batch(batch, device)
            identities.extend(batch_ids)
            with _autocast(precision):
                _synchronize(device)
                start = perf_counter()
                logits = model(images)
                _synchronize(device)
                forward_seconds += perf_counter() - start
                _check_logits(logits, masks)
                loss_sum += criterion(logits.float(), masks).item()
            predicted = logits.argmax(dim=1)
            matrix += confusion_matrix(predicted, masks)
            if keep_predictions:
                predictions.append(predicted.to(torch.uint8).cpu())
                for image_id, one_prediction, one_mask in zip(batch_ids, predicted, masks):
                    scores = segmentation_scores(confusion_matrix(one_prediction, one_mask))
                    per_image.append({"image_id": image_id, "pixel_accuracy": scores["pixel_accuracy"],
                                      "pet_iou": scores["per_class_iou"][0],
                                      "border_share": (one_mask == 2).float().mean().item()})
    expected = [loader.dataset.metadata(index).image_id for index in range(len(loader.dataset))]
    if identities != expected:
        raise ValueError("VAL must cover every image once, in the original order")
    scores = segmentation_scores(matrix)
    result = {**scores, "samples": len(identities), "loss": loss_sum / scores["pixels"],
              "inference_seconds": forward_seconds, "inference_seconds_per_image": forward_seconds / len(identities)}
    if keep_predictions:
        result["per_image"] = per_image
        result["predicted_masks"] = torch.cat(predictions)
    return result


# ---- Append-only checkpoints -----------------------------------------------------------------------------

class SegmentationCheckpoints:
    """One folder per finished epoch. completion.json is written last and seals the two other files."""

    def __init__(self, root, staging, identity, *, epoch_budget=None, progress=None):
        self.root, self.staging = Path(root).absolute(), Path(staging).absolute()
        self.identity = json.loads(canonical_json(identity))
        name = self.identity.get("experiment_id")
        if (not isinstance(name, str) or not EXPERIMENT_ID.fullmatch(name) or name != self.root.name
                or self.root.resolve() != self.root or self.staging.resolve() != self.staging
                or self.staging.is_relative_to(self.root) or self.root.is_relative_to(self.staging)):
            raise ValueError("Use a direct trial directory and a separate runtime-local staging directory")
        training = self.identity["configuration"]["training"]
        self.patience, self.max_epochs = training["early_stopping"]["patience"], training["max_epochs"]
        self.identity_sha256 = fingerprint(self.identity)
        self.epoch_budget, self.progress = epoch_budget, progress
        self.root.mkdir(parents=True, exist_ok=True)
        self.staging.mkdir(parents=True, exist_ok=True)

    def _read_generation(self, name, expected_sha256=None):
        """Verify every byte of one epoch folder and return it as a Generation."""
        match = GENERATION.fullmatch(name)
        directory = self.root / name
        try:
            if match is None or directory.resolve() != directory:
                raise ValueError("Invalid or unsafe generation folder")
            if {path.name for path in directory.iterdir()} != ARTIFACTS | {"completion.json"}:
                raise ValueError("Unexpected files in the generation folder")
            raw = (directory / "completion.json").read_bytes()
            digest = sha256(raw).hexdigest()
            marker = json.loads(raw)
            epoch = int(match[1])
            if (expected_sha256 is not None and digest != expected_sha256 or marker["schema"] != 1
                    or marker["status"] != "COMPLETE" or marker["generation"] != name or marker["epoch"] != epoch
                    or not is_digest(marker["identity_sha256"]) or marker["files"].keys() != ARTIFACTS
                    or (epoch == 1) != (marker["parent"] is None)
                    or (epoch > 1 and _reference_epoch(marker["parent"]) != epoch - 1)):
                raise ValueError("Invalid completion record")
            for filename in sorted(ARTIFACTS):
                path, expected = directory / filename, marker["files"][filename]
                if (not regular_file(path) or path.stat().st_size != expected["size"]
                        or sha256_file(path) != expected["sha256"]):
                    raise ValueError(f"{filename} size or SHA-256 differs from the seal")
            log = json.loads((directory / "history.json").read_bytes())
            state = selection_state(log["epochs"], self.patience, self.max_epochs)
            best_epoch = epoch if marker["best"] is None else _reference_epoch(marker["best"])
            if (fingerprint(log["identity"]) != marker["identity_sha256"] or len(log["epochs"]) != epoch
                    or state != log["selection"] or state["best"]["epoch"] != best_epoch or best_epoch > epoch):
                raise ValueError("Inconsistent history or best-epoch reference")
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as error:
            raise CheckpointError(f"Invalid generation {name}: {error}") from error
        if log["identity"] != self.identity or marker["identity_sha256"] != self.identity_sha256:
            raise IncompatibleCheckpoint(f"{name} belongs to a different run identity")
        return Generation(name, epoch, digest, marker, log)

    def best(self, generation):
        """The generation of the best epoch recorded in this generation's history."""
        reference = generation.marker["best"]
        if reference is None:
            return generation
        selected = self._read_generation(reference["name"], reference["sha256"])
        if selected.history["epochs"] != generation.history["epochs"][:selected.epoch]:
            raise CheckpointError("The best checkpoint does not match the later history")
        return selected

    def latest(self):
        """The newest intact epoch. A folder without completion.json is an interrupted write and is ignored."""
        by_epoch = {}
        for path in self.root.iterdir():
            match = GENERATION.fullmatch(path.name)
            if match and (path / "completion.json").exists():
                by_epoch.setdefault(int(match[1]), []).append(path.name)
        problems = []
        for epoch in sorted(by_epoch, reverse=True):
            valid = []
            for name in by_epoch[epoch]:
                try:
                    valid.append(self._read_generation(name))
                except IncompatibleCheckpoint:
                    raise
                except CheckpointError as error:
                    problems.append(str(error))
            if len(valid) > 1:
                raise CheckpointError(f"Two completed folders for epoch {epoch}")
            if valid:
                return valid[0]
        if problems:
            raise CheckpointError("No intact epoch checkpoint: " + problems[0])
        return None

    def commit(self, state, history, parent):
        """Write the next epoch folder: stage locally, copy, verify, then write the seal last."""
        latest = self.latest()
        if (latest.reference() if latest else None) != (parent.reference() if parent else None):
            raise CheckpointError("Another epoch was saved in the meantime")
        epoch = len(history)
        if history[:-1] != (latest.history["epochs"] if latest else []):
            raise CheckpointError("The history must grow by exactly one epoch")
        selection = selection_state(history, self.patience, self.max_epochs)
        best = None if selection["best"]["epoch"] == epoch else (latest.marker["best"] or latest.reference())
        log = {"schema": 1, "identity": self.identity, "selection": selection, "epochs": history}
        name = f"epoch-{epoch:06d}-{uuid4().hex[:12]}"
        destination = self.root / name
        start = perf_counter()
        with TemporaryDirectory(prefix="segmentation-stage-", dir=self.staging) as temporary:
            stage = Path(temporary)
            torch.save({**state, "log": log, "completed_epoch": epoch}, stage / "checkpoint.pt")
            write_json(stage / "history.json", log)
            files = {filename: {"size": (stage / filename).stat().st_size, "sha256": sha256_file(stage / filename)}
                     for filename in sorted(ARTIFACTS)}
            destination.mkdir()
            for filename, expected in files.items():
                copy_new(stage / filename, destination / filename)
                if sha256_file(destination / filename) != expected["sha256"]:
                    raise CheckpointError(f"Copy verification failed for {filename}")
            write_json(stage / "completion.json", {
                "schema": 1, "status": "COMPLETE", "generation": name, "epoch": epoch,
                "identity_sha256": self.identity_sha256, "files": files,
                "parent": latest.reference() if latest else None, "best": best})
            digest = sha256_file(stage / "completion.json")
            copy_new(stage / "completion.json", destination / "completion.json")
        committed = self._read_generation(name, digest)
        self.best(committed)
        if self.progress is not None:
            self.progress(committed, perf_counter() - start)
        if self.epoch_budget is not None and sum(f["size"] for f in files.values()) > self.epoch_budget:
            raise CheckpointError("The epoch checkpoint is larger than its Drive allowance. Recheck the space.")
        return committed

    def load(self, generation):
        """Copy the verified checkpoint to local staging and read it with PyTorch's restricted loader."""
        checked = self._read_generation(generation.name, generation.completion_sha256)
        expected = checked.marker["files"]["checkpoint.pt"]
        with TemporaryDirectory(prefix="segmentation-read-", dir=self.staging) as temporary:
            staged = Path(temporary) / "checkpoint.pt"
            copy_new(self.root / checked.name / "checkpoint.pt", staged)
            if sha256_file(staged) != expected["sha256"]:
                raise CheckpointError("The checkpoint changed while it was read")
            state = torch.load(staged, map_location="cpu", weights_only=True)
        if state.get("log") != checked.history or state.get("completed_epoch") != checked.epoch:
            raise CheckpointError("Checkpoint content does not match its seal")
        return state


# ---- Trainer ---------------------------------------------------------------------------------------------

class SegmentationTrainer:
    """Build loaders, model, AdamW, cosine schedule and FP16 scaler for one trial, then train it."""

    def __init__(self, config, trial, model_factory, train_dataset, val_dataset, *, plan_sha256,
                 dataset_provenance, source_sha256, device="cpu", fp16_verified=False):
        for dataset, split in ((train_dataset, "train"), (val_dataset, "val")):
            if not isinstance(dataset, SemanticSegmentationDataset) or dataset.split != split:
                raise PermissionError("The trainer needs the TRAIN and VAL segmentation datasets. TEST is locked.")
        if train_dataset.ids & val_dataset.ids:
            raise ValueError("TRAIN and VAL share an image")
        if not is_digest(source_sha256) or not is_digest(plan_sha256) or not is_digest(
                dataset_provenance.get("dataset_sha256")):
            raise ValueError("Source, plan and dataset fingerprints are required")
        training = config["training"]
        self.config, self.trial = config, trial
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.precision = resolve_precision(training["precision"], self.device.type, fp16_verified=fp16_verified,
                                           allow_fp32_fallback=self.device.type == "cpu")
        self.train_loader = make_loader(train_dataset, batch_size=training["batch_size"], seed=training["seed"])
        self.val_loader = make_loader(val_dataset, batch_size=training["batch_size"], seed=training["seed"])
        seed_training(training["seed"])
        self.model = model_factory().to(self.device)
        optimizer = config["optimizer"]
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=trial.learning_rate,
                                           weight_decay=optimizer["weight_decay"], betas=tuple(optimizer["betas"]),
                                           eps=optimizer["eps"], foreach=False, fused=False)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config["schedule"]["t_max_epochs"], eta_min=config["schedule"]["minimum_learning_rate"])
        self.scaler = torch.amp.GradScaler("cuda", **AMP) if self.precision == "fp16" else None
        self.context = json.loads(canonical_json({
            "schema": 1, "task": "semantic_segmentation", "trial": {"index": trial.index, "id": trial.id,
                                                                    "learning_rate": trial.learning_rate},
            "plan_sha256": plan_sha256, "configuration": config, "model": self.model.provenance,
            "dataset": dataset_provenance, "source_bundle_sha256": source_sha256,
            "splits": {split: {"samples": len(dataset), "ordered_ids_sha256": fingerprint(
                [dataset.metadata(i).image_id for i in range(len(dataset))])}
                for split, dataset in (("train", train_dataset), ("val", val_dataset))},
            "device": str(self.device), "precision": self.precision, "amp": AMP if self.scaler else None,
            "environment": _environment(self.device),
        }))

    def identity(self, experiment_id):
        return {**self.context, "experiment_id": experiment_id}

    def _restore(self, state):
        self.model.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if (self.scaler is None) != (state["scaler"] is None):
            raise CheckpointError("The checkpoint precision differs from this run")
        if self.scaler is not None:
            self.scaler.load_state_dict(state["scaler"])
        _restore_rng(state["rng"], self.train_loader, self.val_loader, self.device)

    def fit(self, store, *, resume=False, through_epoch=None):
        """Train and save one epoch at a time until early stopping, the epoch limit or through_epoch."""
        if store.identity != self.identity(store.root.name):
            raise CheckpointError("Checkpoint store and trainer identity differ")
        if getattr(self, "_fit_started", False):
            raise RuntimeError("Create a fresh trainer to resume")
        self._fit_started = True
        limit = self.config["training"]["max_epochs"] if through_epoch is None else through_epoch
        generation, history = store.latest(), []
        if generation is not None:
            if not resume:
                raise CheckpointError("This trial already has saved epochs. Use resume.")
            state = store.load(generation)
            self._restore(state)
            history = state["log"]["epochs"]
        for epoch in range(len(history) + 1, limit + 1):
            if generation is not None and generation.history["selection"]["stop_reason"]:
                break
            used_lr = self.optimizer.param_groups[0]["lr"]
            train = train_epoch(self.model, self.train_loader, self.optimizer, self.scaler, self.device,
                                self.precision)
            validation = evaluate(self.model, self.val_loader, self.device, self.precision)
            if train["successful_steps"] > 0:
                self.scheduler.step()
            history.append({"epoch": epoch, "train": train, "validation": validation, "learning_rate_used": used_lr,
                            "learning_rate_next": self.optimizer.param_groups[0]["lr"],
                            "amp_scale_after_epoch": self.scaler.get_scale() if self.scaler else None})
            state = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                     "scheduler": self.scheduler.state_dict(),
                     "scaler": self.scaler.state_dict() if self.scaler else None,
                     "rng": _rng_state(self.train_loader, self.val_loader, self.device)}
            generation = store.commit(state, history, generation)
        return generation

    def restore_best(self, store, latest):
        """Load the weights of the best epoch for the final VAL evaluation."""
        best = store.best(latest)
        self.model.load_state_dict(store.load(best)["model"], strict=True)
        self.model.eval()
        return best

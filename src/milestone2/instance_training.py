"""Training loop, VAL evaluation and append-only epoch checkpoints for Mask R-CNN.

One epoch:
1. TRAIN: for each batch, Mask R-CNN returns its five built-in losses (RPN objectness and box offsets,
   box classification and box offsets, mask). Their plain sum is back-propagated and SGD updates every
   weight. The learning rate follows the registered schedule (warm-up in epoch 1, cosine over epochs).
   With FP16 the GradScaler skips an update whose gradients contain inf or NaN and lowers the scale.
2. VAL loss: the same five losses on VAL, in training mode without gradients and with a separate
   random-number state, so the training run itself is unchanged (for the validation curve).
3. VAL AP: predict every VAL image in evaluation mode, convert boxes and masks to the COCO format and
   compute box and mask AP with pycocotools.
4. Save a new checkpoint folder for the epoch (model, SGD state, scaler, random-number states and the
   full history, which contains the early-stopping state). Nothing is overwritten.

The folder layout and seal format are the same as for the semantic segmentation trials
(epoch-000001-<12 hex>/checkpoint.pt, history.json, completion.json).
"""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

from .experiment_protocol import AMP
from .files import copy_new, regular_file, sha256_file, write_json
from .instance_config import PET_LABEL, learning_rate, selection_state
from .instance_data import InstanceSegmentationDataset, make_loader
from .instance_metrics import coco_average_precision, detection_records, ground_truth_record, instance_union_mask
from .segmentation_training import ARTIFACTS, SegmentationCheckpoints, optimizer_step
from .training_checkpoints import GENERATION, CheckpointError, Generation, IncompatibleCheckpoint, _reference_epoch
from .training_config import canonical_json, fingerprint, is_digest, resolve_precision
from .training_engine import _autocast, _environment, _restore_rng, _rng_state, _synchronize, seed_training


LOSS_TERMS = ("loss_classifier", "loss_box_reg", "loss_mask", "loss_objectness", "loss_rpn_box_reg")


# ---- Batches --------------------------------------------------------------------------------------------

def _batch(images, targets, device):
    """Check one batch from the loader and move it to the device."""
    if len(images) != len(targets) or not images:
        raise ValueError("Expected one target per image")
    moved = []
    for image, target in zip(images, targets):
        boxes, masks = target["boxes"], target["masks"]
        if (image.dtype != torch.float32 or image.ndim != 3 or image.shape[0] != 3 or boxes.shape != (1, 4)
                or masks.shape != (1, *image.shape[1:]) or masks.dtype != torch.uint8
                or target["labels"].tolist() != [PET_LABEL]):
            raise ValueError("Expected a float32 image [3, H, W] with one pet box [1, 4] and one uint8 mask [1, H, W]")
        if not (boxes[:, 2] > boxes[:, 0]).all() or not (boxes[:, 3] > boxes[:, 1]).all():
            raise ValueError("Every box must have a positive width and height")
        moved.append({key: value.to(device) if isinstance(value, torch.Tensor) else value
                      for key, value in target.items()})
    return [image.to(device) for image in images], moved


def _names(loader, targets):
    """Image names of a batch, from the target image_id (position in the split + 1)."""
    return [loader.dataset.metadata(target["image_id"] - 1).image_id for target in targets]


def _loss_sum(losses):
    """Plain sum of the five built-in losses, in FP32."""
    if set(losses) != set(LOSS_TERMS):
        raise ValueError(f"Unexpected Mask R-CNN losses {sorted(losses)}")
    return sum(losses[name].float() for name in LOSS_TERMS)


# ---- One TRAIN epoch, the VAL loss and the VAL evaluation -----------------------------------------------

def train_epoch(model, loader, optimizer, scaler, device, precision, *, base_lr, epoch, schedule):
    """One pass over TRAIN. Returns the mean losses per image, update counts, time and peak GPU memory."""
    if loader.dataset.split != "train":
        raise PermissionError("train_epoch requires the TRAIN loader")
    model.train()
    sums = dict.fromkeys(("loss", *LOSS_TERMS), 0.0)
    attempted, successful, identities, rates = 0, 0, [], []
    iterations = len(loader)
    _synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for iteration, (images, targets) in enumerate(loader):
        rate = learning_rate(base_lr, epoch, iteration, iterations, schedule)
        for group in optimizer.param_groups:
            group["lr"] = rate
        rates.append(rate)
        identities.extend(_names(loader, targets))
        images, targets = _batch(images, targets, device)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(precision):
            losses = model(images, targets)
        loss = _loss_sum(losses)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Non-finite TRAIN loss at epoch {epoch}, iteration {iteration}")
        (loss if scaler is None else scaler.scale(loss)).backward()
        attempted += 1
        successful += optimizer_step(optimizer, scaler)
        count = len(images)  # Each loss is a batch mean, so weight it by the batch size.
        sums["loss"] += loss.item() * count
        for name in LOSS_TERMS:
            sums[name] += losses[name].item() * count
    _synchronize(device)
    elapsed = perf_counter() - start
    if len(identities) != len(loader.dataset) or set(identities) != loader.dataset.ids:
        raise ValueError("TRAIN skipped or repeated an image")
    memory = {"peak_allocated_bytes": None, "peak_reserved_bytes": None}
    if device.type == "cuda":
        memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    return {"samples": len(identities), **{name: value / len(identities) for name, value in sums.items()},
            "sample_order_sha256": fingerprint(identities), "attempted_steps": attempted,
            "successful_steps": successful, "amp_skipped_steps": attempted - successful,
            "learning_rate_first": rates[0], "learning_rate_last": rates[-1],
            "elapsed_seconds": elapsed, **memory}


def validation_loss(model, loader, device, precision):
    """The built-in losses on VAL: training mode (the only mode that returns losses), no gradients, no update.

    Training mode samples regions at random, so the random-number state is saved and restored: computing
    the VAL loss does not change the TRAIN run. The backbone BatchNorm is frozen, so no statistic changes.
    """
    if loader.dataset.split != "val":
        raise PermissionError("validation_loss requires the VAL loader. TEST is locked.")
    devices = [device] if device.type == "cuda" else []
    sums, count = dict.fromkeys(("loss", *LOSS_TERMS), 0.0), 0
    was_training = model.training
    try:
        model.train()
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.manual_seed(0)
            for images, targets in loader:
                images, targets = _batch(images, targets, device)
                with _autocast(precision):
                    losses = model(images, targets)
                loss = _loss_sum(losses)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Non-finite VAL loss")
                sums["loss"] += loss.item() * len(images)
                for name in LOSS_TERMS:
                    sums[name] += losses[name].item() * len(images)
                count += len(images)
    finally:
        model.train(was_training)
    return {name: value / count for name, value in sums.items()}


def _mask_iou(first, second):
    union = np.logical_or(first, second).sum()
    return float(np.logical_and(first, second).sum() / union) if union else None


def evaluate(model, loader, device, precision, *, union_score_threshold=0.5, keep_predictions=False):
    """Predict all VAL images in order and compute box and mask AP. Only the synchronized model forward is timed.

    The forward includes Mask R-CNN's own resizing, normalisation and the pasting of the masks at the
    original image size. Masks are thresholded at 0.5 and encoded as COCO RLE after the timed forward.
    With keep_predictions=True it also returns every detection (COCO format) and one row per image.
    """
    if loader.dataset.split != "val":
        raise PermissionError("evaluate requires the VAL loader. TEST is locked.")
    model.eval()
    truths, detections, per_image, identities, forward_seconds = [], [], [], [], 0.0
    with torch.inference_mode():
        for images, targets in loader:
            names = _names(loader, targets)
            identities.extend(names)
            images, targets = _batch(images, targets, device)
            with _autocast(precision):
                _synchronize(device)
                start = perf_counter()
                outputs = model(images)
                _synchronize(device)
                forward_seconds += perf_counter() - start
            for name, target, output in zip(names, targets, outputs):
                boxes, scores = output["boxes"].float(), output["scores"].float()
                if not torch.isfinite(boxes).all().item() or not torch.isfinite(scores).all().item():
                    raise FloatingPointError(f"Non-finite prediction for {name}")
                masks = (output["masks"][:, 0] > 0.5).cpu().numpy()        # [N, H, W] binary at the original size
                truth = target["masks"][0].cpu().numpy().astype(bool)
                image_id = target["image_id"]
                truths.append(ground_truth_record(image_id, truth, target["boxes"][0].tolist()))
                scores_cpu = scores.cpu().numpy()
                detections.extend(detection_records(image_id, boxes.cpu().numpy(), scores_cpu, masks))
                union = instance_union_mask(masks, scores_cpu, union_score_threshold, shape=truth.shape)
                per_image.append({"position": image_id - 1, "image_id": name, "height": truth.shape[0],
                                  "width": truth.shape[1], "pet_share": float(truth.mean()),
                                  "detections": len(scores_cpu),
                                  "top_score": float(scores_cpu.max()) if len(scores_cpu) else None,
                                  "best_mask_iou": max((_mask_iou(mask, truth) for mask in masks), default=None),
                                  "union_pet_iou": _mask_iou(union, truth)})
    expected = [loader.dataset.metadata(index).image_id for index in range(len(loader.dataset))]
    if identities != expected:
        raise ValueError("VAL must cover every image once, in the original order")
    scores = coco_average_precision(truths, detections)
    result = {"samples": len(identities), "detections": len(detections),
              "box_ap": scores["box"]["ap"], "box_ap50": scores["box"]["ap50"],
              "mask_ap": scores["mask"]["ap"], "mask_ap50": scores["mask"]["ap50"],
              "box": scores["box"], "mask": scores["mask"],
              "inference_seconds": forward_seconds, "inference_seconds_per_image": forward_seconds / len(identities)}
    if keep_predictions:
        result["per_image"] = per_image
        result["coco_detections"] = detections
    return result


# ---- Append-only checkpoints -----------------------------------------------------------------------------

class InstanceCheckpoints(SegmentationCheckpoints):
    """The semantic segmentation checkpoint store, with the instance selection rule (mask AP, then box AP).

    _read_generation and commit are the same as in SegmentationCheckpoints except for the selection
    function they call. latest, best and load are reused unchanged.
    """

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

    def commit(self, state, history, parent):
        """Write the next epoch folder: stage locally, copy, verify, then write the seal last."""
        latest = self.latest()
        if (latest.reference() if latest else None) != (parent.reference() if parent else None):
            raise CheckpointError("Another epoch was saved in the meantime")
        epoch = len(history)
        if history[:-1] != (latest.history["epochs"] if latest else []):
            raise CheckpointError("The history must grow by exactly one epoch")
        if history[-1]["train"]["successful_steps"] == 0:
            raise FloatingPointError("No optimizer update succeeded in this epoch (every FP16 step overflowed)")
        selection = selection_state(history, self.patience, self.max_epochs)
        best = None if selection["best"]["epoch"] == epoch else (latest.marker["best"] or latest.reference())
        log = {"schema": 1, "identity": self.identity, "selection": selection, "epochs": history}
        name = f"epoch-{epoch:06d}-{uuid4().hex[:12]}"
        destination = self.root / name
        start = perf_counter()
        with TemporaryDirectory(prefix="instance-stage-", dir=self.staging) as temporary:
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


# ---- Trainer ---------------------------------------------------------------------------------------------

class InstanceTrainer:
    """Build loaders, Mask R-CNN, SGD and the FP16 scaler for one trial, then train it."""

    def __init__(self, config, trial, model_factory, train_dataset, val_dataset, *, plan_sha256,
                 dataset_provenance, source_sha256, device="cpu", fp16_verified=False):
        for dataset, split in ((train_dataset, "train"), (val_dataset, "val")):
            if not isinstance(dataset, InstanceSegmentationDataset) or dataset.split != split:
                raise PermissionError("The trainer needs the TRAIN and VAL instance datasets. TEST is locked.")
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
        self.val_loader = make_loader(val_dataset, batch_size=training["val_batch_size"], seed=training["seed"])
        seed_training(training["seed"])
        self.model = model_factory().to(self.device)
        settings = config["optimizer"]
        self.optimizer = torch.optim.SGD([p for p in self.model.parameters() if p.requires_grad],
                                         lr=trial.learning_rate, momentum=settings["momentum"],
                                         weight_decay=settings["weight_decay"], nesterov=settings["nesterov"],
                                         foreach=False)
        self.scaler = torch.amp.GradScaler("cuda", **AMP) if self.precision == "fp16" else None
        self.context = json.loads(canonical_json({
            "schema": 1, "task": "instance_segmentation", "trial": {"index": trial.index, "id": trial.id,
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
        threshold = self.config["pet_iou_comparison"]["score_threshold"]
        for epoch in range(len(history) + 1, limit + 1):
            if generation is not None and generation.history["selection"]["stop_reason"]:
                break
            train = train_epoch(self.model, self.train_loader, self.optimizer, self.scaler, self.device,
                                self.precision, base_lr=self.trial.learning_rate, epoch=epoch,
                                schedule=self.config["schedule"])
            losses = validation_loss(self.model, self.val_loader, self.device, self.precision)
            validation = evaluate(self.model, self.val_loader, self.device, self.precision,
                                  union_score_threshold=threshold)
            validation.update({f"val_{name}": value for name, value in losses.items()})
            history.append({"epoch": epoch, "train": train, "validation": validation,
                            "amp_scale_after_epoch": self.scaler.get_scale() if self.scaler else None})
            state = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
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

"""Architecture-independent TRAIN and VAL loops with epoch-boundary recovery."""

from contextlib import nullcontext
from dataclasses import asdict
import json
import platform
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .classification_config import LoaderSettings
from .training_checkpoints import CheckpointError, CheckpointStore
from .training_config import PREPROCESSING_SHA256, TrainingConfig, canonical_json, fingerprint, is_digest, resolve_precision
from .training_metrics import classification_scores


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


class IdentifiedDataset(Dataset):
    """Attach immutable split, row and label identities to existing (image, label) samples."""

    def __init__(self, dataset, split):
        if split not in ("train", "val") or getattr(dataset, "split", None) != split:
            raise PermissionError(f"Training engine requires a {split.upper()} dataset and forbids TEST")
        self.dataset = dataset
        self.split = split
        self.rows = []
        for index in range(len(dataset)):
            row = dataset.metadata(index)
            if (row.split != split or row.matrix_row != index or type(row.class_id) is not int
                    or not 0 <= row.class_id < 37 or not isinstance(row.image_id, str) or not row.image_id):
                raise ValueError(f"Invalid {split} row metadata at index {index}")
            self.rows.append((row.image_id, row.class_id))
        self.rows = tuple(self.rows)
        self.ids = frozenset(image for image, _ in self.rows)
        if not self.rows or len(self.rows) != len(self.ids):
            raise ValueError(f"{split} requires a nonempty split of unique identities")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        image_id, class_id = self.rows[index]
        if (not isinstance(label, torch.Tensor) or label.dtype != torch.int64 or label.ndim != 0
                or label.device.type != "cpu" or label.item() != class_id):
            raise ValueError(f"{self.split} sample {image_id} requires its matching scalar CPU int64 label")
        return image, label, image_id


def make_engine_loader(dataset, split, config):
    """A private seeded generator controls TRAIN sampling and DataLoader iterator seeds."""
    settings = LoaderSettings.for_split(split, batch_size=config.physical_batch_size, seed=config.seed)
    return DataLoader(IdentifiedDataset(dataset, split), batch_size=settings.batch_size, shuffle=settings.shuffle,
                      generator=torch.Generator(device="cpu").manual_seed(settings.seed),
                      num_workers=0, persistent_workers=False, drop_last=False)


def _batch(batch, device):
    images, labels, identities = batch
    if (not isinstance(images, torch.Tensor) or images.device.type != "cpu" or images.ndim < 2
            or images.dtype != torch.float32 or not torch.isfinite(images).all().item()):
        raise ValueError("Expected finite CPU float32 inputs with a batch dimension")
    count = len(images)
    if (not isinstance(labels, torch.Tensor) or not count or labels.shape != (count,)
            or labels.dtype != torch.int64 or labels.device.type != "cpu" or len(identities) != count
            or ((labels < 0) | (labels >= 37)).any().item()):
        raise ValueError("Expected CPU int64 labels of shape [B] in [0, 36] and matching identities")
    return images.to(device), labels.to(device), identities


def _check_logits(logits, labels):
    if (not isinstance(logits, torch.Tensor) or logits.shape != (len(labels), 37)
            or not logits.is_floating_point() or logits.device != labels.device):
        raise ValueError("Model must return floating-point logits of shape [B, 37] on the batch device")
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("Non-finite model logits")


def _autocast(precision):
    return torch.autocast(device_type="cuda", dtype=torch.float16) if precision == "fp16" else nullcontext()


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _loader_split(loader, split):
    if not isinstance(loader.dataset, IdentifiedDataset) or loader.dataset.split != split:
        raise PermissionError(f"Expected the engine's {split.upper()} loader")


def _check_coverage(loader, identities):
    if len(identities) != len(loader.dataset) or set(identities) != loader.dataset.ids:
        raise ValueError(f"{loader.dataset.split} omitted or duplicated sample identities")


def _optimizer_step(optimizer, scaler, window_samples, effective_batch_size):
    if scaler is not None:
        scaler.unscale_(optimizer)
    gradients = [parameter.grad for group in optimizer.param_groups for parameter in group["params"]
                 if parameter.grad is not None]
    if not gradients or any(gradient.is_sparse for gradient in gradients):
        raise ValueError("AdamW requires at least one dense parameter gradient")
    finite = torch.stack([torch.isfinite(gradient).all() for gradient in gradients]).all().item()
    if not finite and scaler is None:
        raise FloatingPointError("Non-finite FP32 gradients")
    if finite and window_samples != effective_batch_size:
        correction = effective_batch_size / window_samples
        for gradient in gradients:
            gradient.mul_(correction)
        if not torch.stack([torch.isfinite(gradient).all() for gradient in gradients]).all().item():
            raise FloatingPointError("Non-finite gradients after accumulation normalization")
    if scaler is None:
        optimizer.step()
    else:
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        scale_after = scaler.get_scale()
        if not 0 < scale_after < float("inf") or (scale_after < scale_before) == finite:
            raise FloatingPointError("GradScaler update disagrees with the unscaled gradient check")
    optimizer.zero_grad(set_to_none=True)
    return finite


def train_epoch(model, loader, optimizer, config, device, precision="fp32", scaler=None):
    """Perform one TRAIN epoch. Each optimizer update uses the mean over its actual sample window."""
    _loader_split(loader, "train")
    if precision not in ("fp16", "fp32") or (precision == "fp16") != (scaler is not None):
        raise ValueError("FP16 requires its GradScaler and FP32 runs without one")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    effective = config.effective_batch_size
    window = attempted = successful = correct = 0
    losses, identities = [], []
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
                loss_sum = criterion(logits.float(), targets)
            if not torch.isfinite(loss_sum).item():
                raise FloatingPointError(f"Non-finite TRAIN cross-entropy at {batch_ids[offset]}")
            normalized = loss_sum / effective
            (normalized if scaler is None else scaler.scale(normalized)).backward()
            losses.append(loss_sum.detach().item())
            correct += (logits.detach().argmax(dim=1) == targets).sum().item()
            offset += size
            window += size
            if window == effective:
                attempted += 1
                successful += _optimizer_step(optimizer, scaler, window, effective)
                window = 0
    _check_coverage(loader, identities)
    if window:
        attempted += 1
        successful += _optimizer_step(optimizer, scaler, window, effective)
    _synchronize(device)
    elapsed = perf_counter() - start
    memory = {"peak_allocated_bytes": None, "peak_reserved_bytes": None}
    if device.type == "cuda":
        memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    return {"samples": len(identities), "correct": correct, "accuracy": correct / len(identities),
            "loss": sum(losses) / len(identities), "sample_order_sha256": fingerprint(identities),
            "attempted_steps": attempted, "successful_steps": successful, "amp_skipped_steps": attempted - successful,
            "elapsed_seconds": elapsed, **memory}


def evaluate(model, loader, device, precision="fp32"):
    """Run ordered VAL inference with frozen weights. Time only each synchronized model forward."""
    _loader_split(loader, "val")
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    confusion = torch.zeros(37 * 37, dtype=torch.int64)
    loss_sum, inference_seconds = 0.0, 0.0
    rows = []
    with torch.inference_mode():
        for batch in loader:
            images, labels, identities = _batch(batch, device)
            with _autocast(precision):
                _synchronize(device)
                start = perf_counter()
                logits = model(images)
                _synchronize(device)
                inference_seconds += perf_counter() - start
                _check_logits(logits, labels)
                loss = criterion(logits.float(), labels).item()
            if not np.isfinite(loss):
                raise FloatingPointError(f"Non-finite VAL cross-entropy at {identities[0]}")
            loss_sum += loss
            targets = labels.cpu()
            predicted = logits.argmax(dim=1).cpu()
            confusion += torch.bincount(targets * 37 + predicted, minlength=37 * 37)
            rows.extend({"image_id": image_id, "class_id": label, "predicted_class_id": prediction}
                        for image_id, label, prediction in zip(identities, targets.tolist(), predicted.tolist()))
    _check_coverage(loader, [row["image_id"] for row in rows])
    if [(row["image_id"], row["class_id"]) for row in rows] != list(loader.dataset.rows):
        raise ValueError("VAL requires stable original row order and labels")
    scores = classification_scores(confusion.reshape(37, 37).tolist())
    return {**scores, "loss": loss_sum / len(rows), "inference_seconds": inference_seconds, "predictions": rows}


def _rng_state(train_loader, val_loader, device):
    numpy = np.random.get_state()
    return {"python": random.getstate(), "numpy": (numpy[0], numpy[1].tolist(), *numpy[2:]),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "train_generator": train_loader.generator.get_state(), "val_generator": val_loader.generator.get_state()}


def _restore_rng(state, train_loader, val_loader, device):
    random.setstate(state["python"])
    algorithm, values, position, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state((algorithm, np.asarray(values, dtype=np.uint32), position, has_gauss, cached_gaussian))
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    train_loader.generator.set_state(state["train_generator"])
    val_loader.generator.set_state(state["val_generator"])


def _architecture(model, architecture_id):
    def describe(name, tensor):
        return {"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype), "layout": str(tensor.layout)}

    parameters = [{**describe(name, tensor), "trainable": tensor.requires_grad}
                  for name, tensor in model.named_parameters()]
    layout = {"parameters": parameters, "state": [describe(name, tensor)
                                                  for name, tensor in model.state_dict().items()]}
    modules = [{"name": name, "type": f"{type(module).__module__}.{type(module).__qualname__}",
                "settings": module.extra_repr()} for name, module in model.named_modules()]
    return {"id": architecture_id, "parameter_layout_sha256": fingerprint(layout),
            "module_layout_sha256": fingerprint(modules),
            "total_parameters": sum(tensor.numel() for tensor in model.parameters()),
            "trainable_parameters": sum(tensor.numel() for tensor in model.parameters() if tensor.requires_grad)}


def _environment(device):
    result = {"device": str(device), "python": platform.python_version(), "platform": platform.platform(),
              "torch": str(torch.__version__), "numpy": str(np.__version__), "cuda_build": torch.version.cuda,
              "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
              "cpu_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
              "float32_matmul_precision": torch.get_float32_matmul_precision()}
    if device.type == "cuda":
        result.update(cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(device),
                      capability=list(torch.cuda.get_device_capability(device)), cuda_devices=torch.cuda.device_count(),
                      cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
                      cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
    return result


class ClassificationTrainer:
    """Inject a fresh model factory and identified datasets. Resume before consuming either loader."""

    def __init__(self, config, model_factory, train_dataset, val_dataset, *, architecture_id, dataset_provenance,
                 source_sha256, preprocessing_sha256, device="cpu", fp16_verified=False):
        if not isinstance(config, TrainingConfig) or not isinstance(architecture_id, str) or not architecture_id.strip():
            raise ValueError("Expected a validated TrainingConfig and a nonempty architecture identity")
        if not is_digest(source_sha256) or not is_digest(preprocessing_sha256):
            raise ValueError("Expected source and preprocessing SHA-256 fingerprints")
        if not isinstance(dataset_provenance, dict) or dataset_provenance.get("kind") not in ("synthetic", "oxford-iiit-pet"):
            raise ValueError("Explicit dataset provenance is required")
        if not is_digest(dataset_provenance.get("dataset_sha256")):
            raise ValueError("Dataset fingerprint is required")
        if dataset_provenance["kind"] == "oxford-iiit-pet" and preprocessing_sha256 != PREPROCESSING_SHA256:
            raise ValueError("Oxford Pet training requires the pinned preprocessing protocol")
        self.config = config
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Only CPU and CUDA are supported")
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable. Select an available device explicitly.")
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
        else:
            self.device = torch.device("cpu")
        self.precision = resolve_precision(config.precision, self.device.type, fp16_verified=fp16_verified,
                                           allow_fp32_fallback=config.allow_fp32_fallback)
        self.train_loader = make_engine_loader(train_dataset, "train", config)
        self.val_loader = make_engine_loader(val_dataset, "val", config)
        if self.train_loader.dataset.ids & self.val_loader.dataset.ids:
            raise ValueError("TRAIN and VAL identities overlap")
        seed_training(config.seed)
        model = model_factory()
        if not isinstance(model, nn.Module):
            raise TypeError("Model factory must return a PyTorch module")
        self.model = model.to(self.device)
        architecture = _architecture(self.model, architecture_id)
        parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        if not parameters or any(parameter.dtype != torch.float32 for parameter in parameters):
            raise ValueError("AdamW requires trainable FP32 parameters")
        self.optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay,
                                           betas=(0.9, 0.999), eps=1e-8, amsgrad=False, foreach=False, fused=False)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.max_epochs, eta_min=config.minimum_learning_rate)
        self.scaler = torch.amp.GradScaler("cuda") if self.precision == "fp16" else None
        splits = {}
        for loader in (self.train_loader, self.val_loader):
            dataset = loader.dataset
            splits[dataset.split] = {"samples": len(dataset), "ordered_rows_sha256": fingerprint(dataset.rows)}
        if dataset_provenance["kind"] == "oxford-iiit-pet":
            from .classification import OxfordPetClassificationDataset

            if (not isinstance(train_dataset, OxfordPetClassificationDataset)
                    or not isinstance(val_dataset, OxfordPetClassificationDataset)
                    or train_dataset.class_names != val_dataset.class_names):
                raise ValueError("Oxford Pet training requires the paired verified Phase 1C datasets")
            for split, dataset, size in (("train", train_dataset, 2944), ("val", val_dataset, 736)):
                if len(dataset) != size:
                    raise ValueError(f"Oxford Pet {split} requires all {size} historical samples")
                splits[split]["ordered_image_sha256"] = fingerprint(
                    [dataset.metadata(index).image_sha256 for index in range(len(dataset))])
            dataset_provenance = {**dataset_provenance, "class_names": list(train_dataset.class_names)}
        configuration = asdict(config)
        self.context = json.loads(canonical_json({
            "schema": 1, "architecture": architecture, "configuration": configuration,
            "configuration_sha256": fingerprint(configuration), "preprocessing_sha256": preprocessing_sha256,
            "source_bundle_sha256": source_sha256, "dataset": dataset_provenance, "splits": splits,
            "device": str(self.device), "precision": self.precision, "environment": _environment(self.device),
        }))

    def checkpoint_store(self, directory, staging, *, trusted_project_directory):
        identity = {**self.context, "experiment_id": Path(directory).name}
        return CheckpointStore(directory, staging, identity, trusted_project_directory=trusted_project_directory)

    def _restore(self, state):
        self.model.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if self.scaler is not None:
            self.scaler.load_state_dict(state["scaler"])
        elif state["scaler"] is not None:
            raise CheckpointError("FP32 checkpoint unexpectedly contains an AMP scaler")
        _restore_rng(state["rng"], self.train_loader, self.val_loader, self.device)

    def fit(self, store, *, resume=False, through_epoch=None):
        """Commit each epoch before progressing. A deliberate pause leaves the configured schedule intact."""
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
            train = train_epoch(self.model, self.train_loader, self.optimizer, self.config,
                                self.device, self.precision, self.scaler)
            validation = evaluate(self.model, self.val_loader, self.device, self.precision)
            advanced = train["successful_steps"] > 0
            if advanced:
                self.scheduler.step()
            history.append({"epoch": epoch, "train": train, "validation": validation, "learning_rate_used": used_lr,
                            "learning_rate_next": self.optimizer.param_groups[0]["lr"], "scheduler_advanced": advanced})
            state = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                     "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict() if self.scaler else None,
                     "rng": _rng_state(self.train_loader, self.val_loader, self.device)}
            generation = store.commit(state, history, generation)
        return generation

    def restore_best(self, store, latest):
        """Load only the selected model weights for inference. Resume always restores the latest full state."""
        if store.identity != {**self.context, "experiment_id": store.root.name}:
            raise CheckpointError("Checkpoint store and trainer identity differ")
        best = store.best(latest)
        self.model.load_state_dict(store.load(best)["model"], strict=True)
        self.model.eval()
        return best

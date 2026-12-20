"""Bounded Phase 2 toy-network demonstrations and exact CPU recovery verification."""

from dataclasses import dataclass, replace
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from .training_config import TrainingConfig, fingerprint
from .training_engine import ClassificationTrainer, evaluate, train_epoch


@dataclass(frozen=True)
class ToyRow:
    split: str
    matrix_row: int
    image_id: str
    class_id: int


class ToyDataset:
    """Explicit identities and three populated classes in the engine's fixed 37-class space."""

    def __init__(self, split, *, size=None, augment=True):
        self.split = split
        self.size = (11 if split == "train" else 7) if size is None else size
        self.augment = augment

    def __len__(self):
        return self.size

    def metadata(self, index):
        return ToyRow(self.split, index, f"toy-{self.split}-{index:02d}", index % 3)

    def __getitem__(self, index):
        label = self.metadata(index).class_id
        inputs = torch.tensor([index / 12, label / 4, (index % 4) / 4, 1], dtype=torch.float32)
        if self.split == "train" and self.augment:
            inputs[:3] += 0.01 * (torch.rand(3) + random.random() + np.random.random())
        return inputs, torch.tensor(label, dtype=torch.int64)


def toy_model():
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Dropout(0.2), nn.Linear(8, 37))


def toy_config(config=None, **overrides):
    settings = {"physical_batch_size": 4, "effective_batch_size": 5, "max_epochs": 4,
                "early_stopping_patience": 4, "precision": "fp32"}
    return replace(config or TrainingConfig(), **(settings | overrides))


def toy_trainer(config, source_sha256, *, device="cpu", fp16_verified=False, model_factory=toy_model,
                architecture_id="phase2-toy-mlp-v1"):
    return ClassificationTrainer(
        config, model_factory, ToyDataset("train"), ToyDataset("val"), architecture_id=architecture_id,
        dataset_provenance={"kind": "synthetic", "fixture": "phase2-toy-data-v1",
                            "dataset_sha256": fingerprint("phase2-toy-data-v1")},
        source_sha256=source_sha256, preprocessing_sha256=fingerprint("phase2-toy-features-v1"),
        device=device, fp16_verified=fp16_verified)


def _store(trainer, directory, staging):
    return trainer.checkpoint_store(directory, staging, trusted_project_directory=True)


def training_demo(config, source_sha256, directory, staging, *, device="cpu", fp16_verified=False):
    trainer = toy_trainer(config, source_sha256, device=device, fp16_verified=fp16_verified)
    structure = [{"name": name, "module": repr(layer)} for name, layer in trainer.model.named_children()]
    shapes, optimizer_observation, forward = {}, {}, {}
    hooks = []

    def inspect_forward(module, args, output):
        if not forward:
            forward.update(input_shape=list(args[0].shape), logits=output[0].detach().float().cpu().tolist(),
                           output_shape=list(output.shape), training_mode=module.training,
                           gradients_enabled=torch.is_grad_enabled())

    def inspect_layer(name):
        def capture(module, args, output):
            shapes.setdefault(name, list(output.shape))
        return capture

    for name, layer in trainer.model.named_children():
        hooks.append(layer.register_forward_hook(inspect_layer(name)))
    hooks.append(trainer.model.register_forward_hook(inspect_forward))
    parameter = trainer.model[0].weight

    def before_step(optimizer, args, kwargs):
        if "parameter_before" not in optimizer_observation:
            optimizer_observation.update(parameter_before=parameter.detach().flatten().cpu().tolist(),
                                         gradient_l2=parameter.grad.detach().norm().item(),
                                         gradient_values=parameter.grad.detach().flatten()[:5].cpu().tolist())

    def after_step(optimizer, args, kwargs):
        if "parameter_after" not in optimizer_observation:
            optimizer_observation["parameter_after"] = parameter.detach().flatten().cpu().tolist()

    hooks.extend((trainer.optimizer.register_step_pre_hook(before_step), trainer.optimizer.register_step_post_hook(after_step)))
    store = _store(trainer, directory, staging)
    try:
        latest = trainer.fit(store)
    finally:
        for hook in hooks:
            hook.remove()
    before, after = (optimizer_observation[key] for key in ("parameter_before", "parameter_after"))
    changed = next(index for index, values in enumerate(zip(before, after)) if values[0] != values[1])
    optimizer_observation.update(parameter_index=changed, parameter_before=before[changed], parameter_after=after[changed])

    best = trainer.restore_best(store, latest)
    val_modes, val_logits = [], []

    def inspect_validation(module, args, output):
        val_modes.append({"training_mode": module.training, "gradients_enabled": torch.is_grad_enabled()})
        if not val_logits:
            val_logits.append(output[:1].float().cpu())

    hook = trainer.model.register_forward_hook(inspect_validation)
    try:
        validation = evaluate(trainer.model, trainer.val_loader, trainer.device, trainer.precision)
    finally:
        hook.remove()
    first = validation["predictions"][0]
    input_tensor, label = trainer.val_loader.dataset.dataset[0]
    logits = val_logits[0]
    cross_entropy = torch.nn.functional.cross_entropy(logits, label.unsqueeze(0)).item()
    manual = (-logits.log_softmax(dim=1)[0, label]).item()
    if abs(cross_entropy - manual) > 1e-7 or first["class_id"] != label.item() or not val_modes:
        raise AssertionError("Toy cross-entropy or validation contract differs")
    state = store.load(latest)
    if latest.history["epochs"][0]["train"]["attempted_steps"] != 3:
        raise AssertionError("Unexpected number of toy accumulation windows")
    return {"status": "PASS", "synthetic": True, "device": str(trainer.device), "precision": trainer.precision,
            "structure": structure, "layer_output_shapes": shapes, "first_training_forward": forward,
            "one_validation_sample": {"input": input_tensor.tolist(), "logits": logits[0].tolist(),
                                      "image_id": first["image_id"], "true_label": label.item(),
                                      "cross_entropy": cross_entropy, "negative_log_softmax_of_label": manual},
            "validation_mode": val_modes[0], "first_optimizer_step": optimizer_observation,
            "epochs": [{"epoch": row["epoch"], "used_lr": row["learning_rate_used"],
                        "next_lr": row["learning_rate_next"], "train_loss": row["train"]["loss"],
                        "val_loss": row["validation"]["loss"], "train_accuracy": row["train"]["accuracy"],
                        "val_accuracy": row["validation"]["accuracy"], "val_macro_f1": row["validation"]["macro_f1"],
                        "attempted_steps": row["train"]["attempted_steps"],
                        "successful_steps": row["train"]["successful_steps"],
                        "amp_skipped_steps": row["train"]["amp_skipped_steps"]}
                       for row in latest.history["epochs"]],
            "checkpoint_keys": sorted(state), "rng_keys": sorted(state["rng"]),
            "selection": latest.history["selection"], "latest": latest.reference(), "best": best.reference(),
            "completed_epoch": state["completed_epoch"], "next_epoch": state["next_epoch"],
            "amp_scaler_reload_matches": state["scaler"] == (trainer.scaler.state_dict() if trainer.scaler else None)}


def exact_equal(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left, right)
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(exact_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(exact_equal(a, b) for a, b in zip(left, right))
    return left == right


def _without_timing(history):
    return [{**row,
             "train": {key: value for key, value in row["train"].items() if key != "elapsed_seconds"},
             "validation": {key: value for key, value in row["validation"].items() if key != "inference_seconds"}}
            for row in history]


def verify_recovery(config, source_sha256, baseline_path, resumed_path, staging):
    """Compare CPU runs with stochastic augmentation, dropout and a simulated torn write."""
    baseline = toy_trainer(config, source_sha256)
    baseline_store = _store(baseline, baseline_path, staging)
    end_baseline = baseline.fit(baseline_store)
    first = toy_trainer(config, source_sha256)
    first_store = _store(first, resumed_path, staging)
    checkpoint = first.fit(first_store, through_epoch=2)
    incomplete = first_store.root / "epoch-000003-eeeeeeeeeeee"
    incomplete.mkdir()
    with (incomplete / "checkpoint.pt").open("xb") as stream:
        stream.write(b"Simulated interrupted write; completion.json was never published.\n")
    resumed = toy_trainer(config, source_sha256)
    reopened = _store(resumed, resumed_path, staging)
    fallback = reopened.latest().reference()
    # Deliberately perturb global and loader states. Only checkpoint restoration may correct them.
    random.random()
    np.random.random()
    torch.rand(7)
    resumed.train_loader.generator.manual_seed(555)
    resumed.val_loader.generator.manual_seed(777)
    end_resumed = resumed.fit(reopened, resume=True)
    left, right = baseline_store.load(end_baseline), reopened.load(end_resumed)
    left_rows, right_rows = left["log"]["epochs"], right["log"]["epochs"]
    comparisons = {key: exact_equal(left[key], right[key]) for key in ("model", "optimizer", "scheduler", "scaler", "rng")}
    comparisons.update(
        sampler_order=[row["train"]["sample_order_sha256"] for row in left_rows]
        == [row["train"]["sample_order_sha256"] for row in right_rows],
        early_stopping=left["log"]["selection"] == right["log"]["selection"],
        metrics_and_learning_rates=_without_timing(left_rows) == _without_timing(right_rows),
        contiguous_epochs=[row["epoch"] for row in right_rows] == list(range(1, config.max_epochs + 1)),
        incomplete_fallback=fallback == checkpoint.reference() and (incomplete / "checkpoint.pt").is_file(),
        best_model=exact_equal(baseline_store.load(baseline_store.best(end_baseline))["model"],
                               reopened.load(reopened.best(end_resumed))["model"]),
    )
    if not all(comparisons.values()):
        raise AssertionError(f"Exact synthetic CPU recovery differs: {comparisons}")
    best = resumed.restore_best(reopened, end_resumed)
    if not exact_equal(resumed.model.state_dict(), reopened.load(best)["model"]):
        raise AssertionError("Selected best model was not restored")
    return {"status": "PASS", "synthetic": True, "comparison": "exact except timing",
            "comparisons": comparisons, "interruption_boundary": checkpoint.epoch,
            "sample_order_sha256_by_epoch": [row["train"]["sample_order_sha256"] for row in right_rows],
            "resumed_latest": end_resumed.reference(), "resumed_best": best.reference(),
            "persistent_relative_experiment": Path(resumed_path).name,
            "checkpoint_integrity": end_resumed.marker, "selection": end_resumed.history["selection"]}


def verify_stopping(config, source_sha256, directory, staging):
    settings = replace(config, learning_rate=1e-12, weight_decay=0, early_stopping_patience=1)
    trainer = toy_trainer(settings, source_sha256)
    store = _store(trainer, directory, staging)
    latest = trainer.fit(store)
    best = trainer.restore_best(store, latest)
    if latest.epoch != 2 or best.epoch != 1 or latest.history["selection"]["stop_reason"] != "patience":
        raise AssertionError("Expected a stable validation tie and patience stop after epoch 2")
    return {"status": "PASS", "synthetic": True, "latest_epoch": latest.epoch, "restored_best_epoch": best.epoch,
            "selection": latest.history["selection"], "best": best.reference(), "latest": latest.reference()}


def verify_amp(config, source_sha256, directory, staging, device):
    """Run real CUDA FP16, test a controlled overflow, and restore the scaler across a resume."""
    settings = replace(config, precision="fp16", max_epochs=2)
    trainer = toy_trainer(settings, source_sha256, device=device, fp16_verified=True)
    store = _store(trainer, directory, staging)
    initial = trainer.fit(store, through_epoch=1)
    initial_scale_state = store.load(initial)["scaler"]
    resumed = toy_trainer(settings, source_sha256, device=device, fp16_verified=True)
    reopened = _store(resumed, directory, staging)
    resumed.fit(reopened, resume=True, through_epoch=1)
    scaler_restored = resumed.scaler.state_dict() == initial_scale_state
    continued = toy_trainer(settings, source_sha256, device=device, fp16_verified=True)
    latest = continued.fit(_store(continued, directory, staging), resume=True)
    successful = sum(row["train"]["successful_steps"] for row in latest.history["epochs"])
    if not scaler_restored or latest.epoch != 2 or successful == 0:
        raise AssertionError("FP16 checkpoint resume or parameter updates failed")

    check = toy_trainer(settings, source_sha256, device=device, fp16_verified=True)
    parameter = check.model[0].weight
    before = {name: value.detach().clone() for name, value in check.model.state_dict().items()}
    hook = parameter.register_hook(lambda gradient: torch.full_like(gradient, float("inf")))
    scale_before = check.scaler.get_scale()
    try:
        result = train_epoch(check.model, check.train_loader, check.optimizer, settings,
                             check.device, check.precision, check.scaler)
    finally:
        hook.remove()
    scale_after = check.scaler.get_scale()
    if (not exact_equal(before, dict(check.model.state_dict())) or result["successful_steps"] != 0
            or result["amp_skipped_steps"] != result["attempted_steps"] or scale_after >= scale_before):
        raise AssertionError("AMP overflow either updated parameters or failed to record skipped steps")
    return {"status": "PASS", "synthetic": True, "device": str(continued.device),
            "scaler_restored": scaler_restored, "successful_steps": successful, "latest": latest.reference(),
            "completed_epochs": [row["epoch"] for row in latest.history["epochs"]],
            "controlled_overflow": {"attempted_steps": result["attempted_steps"], "successful_steps": 0,
                                    "skipped_steps": result["amp_skipped_steps"], "parameters_unchanged": True,
                                    "scale_before": scale_before, "scale_after": scale_after}}

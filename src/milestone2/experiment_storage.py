"""Lossless compact checkpoints and sealed, append-only experiment artifacts."""

from collections import OrderedDict
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from .experiment_protocol import OVERFLOW_LIMIT
from .files import read_json, regular_file, sha256_file, write_json
from .training_checkpoints import CheckpointError, CheckpointStore, GENERATION
from .training_config import fingerprint


def record(path):
    if not regular_file(path) or path.resolve() != path:
        raise ValueError(f"Missing or unsafe artifact: {path}")
    return {"size": path.stat().st_size, "sha256": sha256_file(path)}


def publish_json(path, payload):
    """Publish a finalized marker only after its temporary bytes can be read back."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    staged = path.with_name(f".{path.name}-{uuid4().hex}")
    write_json(staged, payload)
    original = record(staged)
    staged.rename(path)
    if record(path) != original:
        raise OSError(f"Persistent marker readback failed: {path}")
    return original["sha256"]


@contextmanager
def writer(root):
    """One explicit writer for the project. A crashed session may leave the lease directory."""
    if root.resolve() != root:
        raise ValueError("Use the direct project experiment directory")
    root.mkdir(parents=True, exist_ok=True)
    lease = root / ".writer"
    try:
        lease.mkdir()
    except FileExistsError as error:
        raise RuntimeError(f"Writer lease exists at {lease}. Check for an active runtime before recovery.") from error
    try:
        yield
    finally:
        lease.rmdir()


def _tensor_hash(tensor):
    import torch

    bytes_view = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return sha256(memoryview(bytes_view)).hexdigest()


def _state_subset(state, keys):
    subset = OrderedDict((key, state[key]) for key in keys)
    if hasattr(state, "_metadata"):
        subset._metadata = state._metadata
    return subset


class FrozenState:
    """Bind omitted parameters to fresh initialization and verify frozen BatchNorm buffers."""

    def __init__(self, model):
        from torch.nn.modules.batchnorm import _BatchNorm

        self.parameter_keys = tuple(name for name, tensor in model.named_parameters() if not tensor.requires_grad)
        self.buffer_keys = tuple(
            f"{name}.{field}" for name, module in model.named_modules()
            if name in getattr(model, "frozen_modules", ()) and isinstance(module, _BatchNorm)
            for field, _ in module.named_buffers(recurse=False)
        )
        state = model.state_dict()
        self.keys = tuple(state)
        omitted = set(self.parameter_keys)
        self.saved_keys = tuple(key for key in self.keys if key not in omitted)
        self.hashes = {key: _tensor_hash(state[key]) for key in (*self.parameter_keys, *self.buffer_keys)}
        self.identity = {"format": "frozen-parameters-v1", "sha256": fingerprint(self.hashes),
                         "omitted_parameters": list(self.parameter_keys), "checked_batchnorm_buffers": list(self.buffer_keys)}

    def validate(self, state, keys):
        for key in keys:
            if _tensor_hash(state[key]) != self.hashes[key]:
                raise CheckpointError(f"Frozen tensor changed: {key}")


class ExperimentCheckpoints(CheckpointStore):
    """Store all mutable state and all epoch history using the shared checkpoint protocol."""

    def __init__(self, root, staging, trainer, frozen, *, progress, epoch_budget):
        self.model = trainer.model
        self.frozen = frozen
        self.progress = progress
        self.epoch_budget = epoch_budget
        super().__init__(root, staging, {**trainer.context, "experiment_id": root.name},
                         trusted_project_directory=True)

    def commit(self, state, history, parent):
        row = history[-1]
        train = row["train"]
        attempted = train["attempted_steps"]
        successful = train["successful_steps"]
        skipped = train["amp_skipped_steps"]
        if not attempted or attempted != successful + skipped or not successful:
            raise NumericalInstability("Epoch has no successful optimizer updates or invalid counters", row)
        recent = history[-OVERFLOW_LIMIT["consecutive_epochs"]:]
        if len(recent) == OVERFLOW_LIMIT["consecutive_epochs"] and all(
            item["train"]["amp_skipped_steps"] / item["train"]["attempted_steps"]
            > OVERFLOW_LIMIT["skipped_fraction_strictly_above"] for item in recent
        ):
            raise NumericalInstability("Persistent AMP overflow across two consecutive epochs", row)
        row["amp_scale_after_epoch"] = state["scaler"]["scale"] if state["scaler"] is not None else None
        self.frozen.validate(state["model"], self.frozen.hashes)
        compact = _state_subset(state["model"], self.frozen.saved_keys)
        start = perf_counter()
        generation = super().commit({**state, "model": compact}, history, parent)
        self.progress(generation, perf_counter() - start)
        if sum(item["size"] for item in generation.marker["files"].values()) > self.epoch_budget:
            raise CheckpointError("Verified epoch exceeded its storage allowance. Recheck Drive budget before resuming.")
        return generation

    def load(self, generation):
        state = super().load(generation)
        compact = state["model"]
        if tuple(compact) != self.frozen.saved_keys:
            raise CheckpointError("The compact model state has an incompatible tensor inventory")
        base = self.model.state_dict()
        self.frozen.validate(base, self.frozen.parameter_keys)
        self.frozen.validate(compact, self.frozen.buffer_keys)
        reconstructed = OrderedDict(
            (key, compact[key] if key in compact else base[key].detach().cpu()) for key in self.frozen.keys
        )
        reconstructed._metadata = compact._metadata
        return {**state, "model": reconstructed}


class NumericalInstability(FloatingPointError):
    def __init__(self, reason, row):
        super().__init__(reason)
        self.epoch = row["epoch"]
        self.counters = {key: row["train"][key] for key in ("attempted_steps", "successful_steps", "amp_skipped_steps")}


def checkpoint_reference(generation):
    return {"name": generation.name, "sha256": generation.completion_sha256,
            "checkpoint": generation.marker["files"]["checkpoint.pt"],
            "history": generation.marker["files"]["history.json"]}


def _verify_reference(root, reference):
    name = reference["name"]
    if not GENERATION.fullmatch(name):
        raise ValueError("Invalid checkpoint reference")
    generation = root / name
    if record(generation / "completion.json")["sha256"] != reference["sha256"]:
        raise ValueError("Checkpoint completion fingerprint differs")
    marker = read_json(generation / "completion.json")
    if (marker["generation"] != name or marker["status"] != "COMPLETE"
            or marker["files"] != {"checkpoint.pt": reference["checkpoint"], "history.json": reference["history"]}):
        raise ValueError("Checkpoint reference and marker differ")
    for filename, expected in marker["files"].items():
        if record(generation / filename) != expected:
            raise ValueError(f"Referenced checkpoint artifact changed: {filename}")


FINAL_FILES = {
    "result.json", "history.json", "per_class.csv", "val_predictions.csv", "confusion_matrix.json",
    "learning_curves.png", "confusion_matrix.png", "val_examples.png", "best_model_state.pt",
}


def _final_inventory(directory):
    return {path.name: record(path) for path in directory.iterdir() if path.name != "completion.json"}


def seal_final(directory, result):
    if (directory / "completion.json").exists():
        raise FileExistsError(directory / "completion.json")
    files = _final_inventory(directory)
    if set(files) != FINAL_FILES or read_json(directory / "result.json") != result:
        raise ValueError("Cannot seal an incomplete final artifact set")
    for reference in (result["latest_checkpoint"], result["best_checkpoint"]):
        _verify_reference(directory.parent, reference)
    return publish_json(directory / "completion.json", {
        "schema": 1, "trial_id": result["trial_id"], "files": files,
    })


def read_completed(root):
    if root.resolve() != root:
        raise ValueError("Use direct trial directories")
    candidates = [path for path in root.glob("result-*") if (path / "completion.json").exists()
                  or (path / "completion.json").is_symlink()]
    if len(candidates) > 1:
        raise ValueError(f"Conflicting sealed results for {root.name}")
    if not candidates:
        return None
    directory = candidates[0]
    marker_path = directory / "completion.json"
    seal = record(marker_path)
    marker = read_json(marker_path)
    inventory = _final_inventory(directory)
    if marker != {"schema": 1, "trial_id": root.name, "files": inventory} or set(inventory) != FINAL_FILES:
        raise ValueError(f"Invalid completed result inventory in {directory}")
    result = read_json(directory / "result.json")
    if result["trial_id"] != root.name or result["model_weights_bytes"] != inventory["best_model_state.pt"]["size"]:
        raise ValueError(f"Invalid completed trial identity in {directory}")
    for name, expected in result.get("runtime_attempt_records", {}).items():
        if (not name.startswith("attempt-") or Path(name).name != name or record(root / name) != expected):
            raise ValueError(f"Runtime attempt record changed: {name}")
    for reference in {ref["name"]: ref for ref in (result["latest_checkpoint"], result["best_checkpoint"])}.values():
        _verify_reference(root, reference)
    return {**result, "directory": str(directory), "completion_sha256": seal["sha256"]}

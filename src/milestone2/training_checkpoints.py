"""Append-only, verified epoch generations in a trusted project-owned directory."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

from .files import copy_new, regular_file, sha256_file, write_json
from .training_config import canonical_json, fingerprint, is_digest, selection_state


GENERATION = re.compile(r"epoch-(\d{6,})-[0-9a-f]{12}")
EXPERIMENT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")
ARTIFACTS = {"checkpoint.pt", "history.json"}


class CheckpointError(RuntimeError):
    """A checkpoint cannot be safely committed or recovered."""


class IncompatibleCheckpoint(CheckpointError):
    """The generation does not belong to the requested experiment identity."""


@dataclass(frozen=True)
class Generation:
    name: str
    epoch: int
    completion_sha256: str
    marker: dict
    history: dict

    def reference(self):
        return {"name": self.name, "sha256": self.completion_sha256}


def _reference_epoch(reference):
    if not isinstance(reference, dict) or reference.keys() != {"name", "sha256"}:
        raise ValueError("Invalid generation reference")
    name = reference["name"]
    match = GENERATION.fullmatch(name) if isinstance(name, str) else None
    if match is None or not is_digest(reference["sha256"]):
        raise ValueError("Invalid generation reference")
    return int(match[1])


class CheckpointStore:
    """Use one writer per experiment. Completion records are integrity seals, not signatures."""

    def __init__(self, root, staging, identity, *, trusted_project_directory):
        if trusted_project_directory is not True:
            raise PermissionError("Checkpoint reads require a trusted project-owned experiment directory")
        self.root = Path(root).absolute()
        self.staging = Path(staging).absolute()
        self.identity = json.loads(canonical_json(identity))
        experiment_id = self.identity["experiment_id"]
        if (not isinstance(experiment_id, str) or not EXPERIMENT_ID.fullmatch(experiment_id)
                or experiment_id != self.root.name or self.root.resolve() != self.root
                or self.staging.resolve() != self.staging or self.staging.is_relative_to(self.root)
                or self.root.is_relative_to(self.staging)):
            raise ValueError("Use a direct experiment directory and a separate runtime-local staging directory")
        self.identity_sha256 = fingerprint(self.identity)
        self.root.mkdir(parents=True, exist_ok=True)
        self.staging.mkdir(parents=True, exist_ok=True)

    def _read_generation(self, name, expected_sha256=None):
        match = GENERATION.fullmatch(name)
        if match is None:
            raise CheckpointError("Invalid generation name")
        directory = self.root / name
        completion = directory / "completion.json"
        try:
            if directory.resolve() != directory or not regular_file(completion):
                raise ValueError("Missing or unsafe completion record")
            if {path.name for path in directory.iterdir()} != ARTIFACTS | {"completion.json"}:
                raise ValueError("Unexpected generation inventory")
            raw = completion.read_bytes()
            digest = sha256(raw).hexdigest()
            marker = json.loads(raw)
            epoch = int(match[1])
            if (expected_sha256 is not None and digest != expected_sha256
                    or marker["schema"] != 1 or marker["status"] != "COMPLETE"
                    or marker["generation"] != name or marker["epoch"] != epoch or epoch < 1
                    or not is_digest(marker["identity_sha256"]) or marker["files"].keys() != ARTIFACTS
                    or (epoch == 1 and marker["parent"] is not None)
                    or (epoch > 1 and _reference_epoch(marker["parent"]) != epoch - 1)):
                raise ValueError("Invalid completion record")
            checkpoint = directory / "checkpoint.pt"
            record = marker["files"][checkpoint.name]
            if (not regular_file(checkpoint) or checkpoint.stat().st_size != record["size"]
                    or sha256_file(checkpoint) != record["sha256"]):
                raise ValueError("Checkpoint size or SHA-256 mismatch")
            history_path = directory / "history.json"
            if not regular_file(history_path):
                raise ValueError("Missing or unsafe history")
            history_bytes = history_path.read_bytes()
            record = marker["files"][history_path.name]
            if len(history_bytes) != record["size"] or sha256(history_bytes).hexdigest() != record["sha256"]:
                raise ValueError("History size or SHA-256 mismatch")
            log = json.loads(history_bytes)
            config = log["identity"]["configuration"]
            state = selection_state(log["epochs"], config["early_stopping_patience"], config["max_epochs"])
            best = marker["best"]
            best_epoch = epoch if best is None else _reference_epoch(best)
            if (fingerprint(log["identity"]) != marker["identity_sha256"] or log["schema"] != 1
                    or len(log["epochs"]) != epoch or state != log["selection"]
                    or state["best"]["epoch"] != best_epoch or (best is not None and best_epoch >= epoch)):
                raise ValueError("Inconsistent history or best-generation reference")
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as error:
            raise CheckpointError(f"Invalid generation {name}: {error}") from error
        if log["identity"] != self.identity or marker["identity_sha256"] != self.identity_sha256:
            raise IncompatibleCheckpoint(f"Incompatible configuration or experiment provenance in {name}")
        return Generation(name, epoch, digest, marker, log)

    def best(self, generation):
        reference = generation.marker["best"]
        if reference is None:
            return generation
        selected = self._read_generation(reference["name"], reference["sha256"])
        if (selected.marker["best"] is not None
                or selected.history["selection"]["best"] != generation.history["selection"]["best"]
                or selected.history["epochs"] != generation.history["epochs"][:selected.epoch]):
            raise CheckpointError("Best checkpoint does not match the selected epoch and history")
        return selected

    def latest(self):
        """Find the newest intact generation, rejecting incompatible and ambiguous histories."""
        directories = {}
        for path in self.root.iterdir():
            match = GENERATION.fullmatch(path.name)
            if match:
                if not path.is_dir() or path.resolve() != path:
                    raise CheckpointError(f"Unsafe checkpoint generation path: {path}")
                directories.setdefault(int(match[1]), []).append(path)
        invalid = []
        for epoch in sorted(directories, reverse=True):
            valid = []
            for path in directories[epoch]:
                marker = path / "completion.json"
                if not marker.exists() and not marker.is_symlink():
                    continue
                try:
                    generation = self._read_generation(path.name)
                    self.best(generation)
                    valid.append(generation)
                except IncompatibleCheckpoint:
                    raise
                except CheckpointError as error:
                    invalid.append(str(error))
            if len(valid) > 1:
                raise CheckpointError(f"Conflicting completed generations for epoch {epoch}")
            if valid:
                return valid[0]
        if invalid:
            raise CheckpointError("No intact completed generation: " + invalid[0])
        return None

    def commit(self, state, history, parent):
        import torch

        latest = self.latest()
        if (latest.reference() if latest else None) != (parent.reference() if parent else None):
            raise CheckpointError("The committed experiment head changed")
        epoch = len(history)
        previous_history = latest.history["epochs"] if latest else []
        if len(previous_history) != epoch - 1 or history[:-1] != previous_history:
            raise CheckpointError("Checkpoint history must append exactly one epoch")
        config = self.identity["configuration"]
        selection = selection_state(history, config["early_stopping_patience"], config["max_epochs"])
        best = None if selection["best"]["epoch"] == epoch else latest.marker["best"] or latest.reference()
        log = {"schema": 1, "identity": self.identity, "selection": selection, "epochs": history}
        if set(state) & {"log", "completed_epoch", "next_epoch"}:
            raise ValueError("Checkpoint state contains reserved keys")
        name = f"epoch-{epoch:06d}-{uuid4().hex[:12]}"
        destination = self.root / name
        with TemporaryDirectory(prefix="phase2-stage-", dir=self.staging) as temporary:
            stage = Path(temporary)
            torch.save({**state, "log": log, "completed_epoch": epoch, "next_epoch": epoch + 1},
                       stage / "checkpoint.pt")
            write_json(stage / "history.json", log)
            files = {filename: {"size": (stage / filename).stat().st_size,
                                "sha256": sha256_file(stage / filename)} for filename in sorted(ARTIFACTS)}
            destination.mkdir()
            for filename, record in files.items():
                target = destination / filename
                copy_new(stage / filename, target)
                if target.stat().st_size != record["size"] or sha256_file(target) != record["sha256"]:
                    raise CheckpointError(f"Persistent copy verification failed for {filename}")
            write_json(stage / "completion.json", {
                "schema": 1, "status": "COMPLETE", "generation": name, "epoch": epoch,
                "identity_sha256": self.identity_sha256, "files": files,
                "parent": latest.reference() if latest else None, "best": best,
            })
            completion_sha256 = sha256_file(stage / "completion.json")
            copy_new(stage / "completion.json", destination / "completion.json")
        committed = self._read_generation(name, completion_sha256)
        self.best(committed)
        return committed

    def load(self, generation):
        """Read only the exact verified bytes using PyTorch's restricted weights-only loader."""
        import torch

        checked = self._read_generation(generation.name, generation.completion_sha256)
        record = checked.marker["files"]["checkpoint.pt"]
        with TemporaryDirectory(prefix="phase2-read-", dir=self.staging) as temporary:
            staged = Path(temporary) / "checkpoint.pt"
            copy_new(self.root / checked.name / "checkpoint.pt", staged)
            if staged.stat().st_size != record["size"] or sha256_file(staged) != record["sha256"]:
                raise CheckpointError("Checkpoint changed during verified readback")
            try:
                state = torch.load(staged, map_location="cpu", weights_only=True)
            except Exception as error:
                raise CheckpointError("Restricted checkpoint decoding failed") from error
        if (not isinstance(state, dict) or state.get("log") != checked.history
                or state.get("completed_epoch") != checked.epoch or state.get("next_epoch") != checked.epoch + 1):
            raise CheckpointError("Checkpoint state does not match its verified completion record")
        return state

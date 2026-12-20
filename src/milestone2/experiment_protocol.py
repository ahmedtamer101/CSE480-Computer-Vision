"""Fixed trial order, prior verification, explicit launch controls and storage budgeting."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .files import read_json, sha256_file
from .model_evidence import _expected_files, verify_model_evidence
from .training_config import TrainingConfig


MANIFEST = "configs/milestone2/classification_experiments_v1.json"
PRIOR_ZIP = "results/milestone2/CSE480_M2_Phase3_Colab_Evidence.zip"
PRIOR_RUN = "models-20261211T235941Z-d2296b187b01"
PRIOR_ZIP_SHA256 = "be43aee3be6994f6c14c5496ca9604d388a42048f14c7e2aeb4986a84d727b2b"
PRIOR_COMPLETION_SHA256 = "4bf82ea03cab2ca9412e571b13c6902e21d8a0f17d93062b8e685c385cef86c8"
PRIOR_SOURCE_SHA256 = "8d47adeb8775fad7e1390760f00967c689e153d116e57d0d9829d8ac01e3272f"
AMP = {"init_scale": 1.0, "growth_factor": 2.0, "backoff_factor": 0.5, "growth_interval": 2000}
OVERFLOW_LIMIT = {"skipped_fraction_strictly_above": 0.10, "consecutive_epochs": 2}
FALLBACKS = ("fp16-b16", "fp16-b8", "fp16-b4", "fp32-b16", "fp32-b8", "fp32-b4")


@dataclass(frozen=True)
class Trial:
    id: str
    architecture: str
    learning_rate: float


def load_trials(source):
    value = read_json(Path(source) / MANIFEST)
    expected = [
        asdict(Trial(f"{prefix}-{suffix}", architecture, rate))
        for architecture, prefix in (
            ("resnet50", "resnet50"), ("vit_b_16", "vit-b16"), ("efficientnet_b0", "efficientnet-b0"))
        for suffix, rate in (("lr1e-4", 0.0001), ("lr3e-4", 0.0003))
    ]
    if value != {"schema": 1, "trials": expected}:
        raise ValueError("The manifest must contain the six predefined trials in their stable order")
    return tuple(Trial(**row) for row in value["trials"])


@dataclass(frozen=True)
class Launch:
    selected: tuple[str, ...] = ("resnet50-lr1e-4",)
    start_new: bool = True
    resume: bool = False
    all_remaining: bool = False
    authorize_actual_training: bool = False
    drive_free_bytes: int | None = None
    profile: str = FALLBACKS[0]
    fallback_reason: str = ""

    def validate(self, trials):
        ids = {trial.id for trial in trials}
        flags = (self.start_new, self.resume, self.all_remaining, self.authorize_actual_training)
        if any(type(flag) is not bool for flag in flags):
            raise ValueError("Training controls must be explicit booleans")
        if self.start_new == self.resume or (self.all_remaining and not self.start_new):
            raise ValueError("Choose exactly one of start or resume. All remaining starts new trials only.")
        if (type(self.selected) is not tuple or (not self.selected and not self.all_remaining)
                or len(set(self.selected)) != len(self.selected) or not set(self.selected) <= ids):
            raise ValueError("Select unique predefined trial IDs")
        if (self.profile not in FALLBACKS or not isinstance(self.fallback_reason, str)
                or (self.profile != FALLBACKS[0] and not self.fallback_reason.strip())):
            raise ValueError("Choose an explicit supported execution profile and record any fallback reason")
        if self.all_remaining and self.profile != FALLBACKS[0]:
            raise ValueError("Select the specific trials that need an alternative execution profile")


def config_for(source, trial, launch):
    base = TrainingConfig.load(source)
    if base != TrainingConfig():
        raise ValueError("The shared initial training protocol differs from its fixed settings")
    precision, batch = launch.profile.split("-b")
    return replace(base, learning_rate=trial.learning_rate, precision=precision, physical_batch_size=int(batch))


def verified_prior(source):
    path = Path(source) / PRIOR_ZIP
    if path.stat().st_size != 24946 or sha256_file(path) != PRIOR_ZIP_SHA256:
        raise ValueError("The sealed prior architecture evidence archive differs")
    names = _expected_files() | {"completion.json"}
    with TemporaryDirectory(prefix="verified-architecture-evidence-") as temporary, ZipFile(path) as archive:
        directory = Path(temporary) / PRIOR_RUN
        directory.mkdir()
        if sorted(archive.namelist()) != sorted(f"{PRIOR_RUN}/{name}" for name in names):
            raise ValueError("Prior evidence ZIP inventory differs")
        for name in names:
            (directory / name).write_bytes(archive.read(f"{PRIOR_RUN}/{name}"))
        seal = verify_model_evidence(directory, PRIOR_COMPLETION_SHA256)
        source_record = read_json(directory / "source.json")
        if source_record["source_bundle_sha256"] != PRIOR_SOURCE_SHA256:
            raise ValueError("Prior source fingerprint differs")
        reports = {name: read_json(directory / f"{name}.json") for name in seal["pretrained_architectures"]}
        if any(report["fp16_feasibility"][-1]["physical_batch_size"] != 16 for report in reports.values()):
            raise ValueError("Missing prior physical batch-size verification")
        return reports


def storage_estimate(plan, reports):
    """Estimate additional bytes for each (trial, verified epoch count, final-only) entry."""
    rows = []
    local_bytes = 0
    for trial, completed_epochs, final_only in plan:
        inspection = reports[trial.architecture]["inspection"]
        estimate = inspection["checkpoint_estimate"]
        compact = estimate["estimated_epoch_tensor_bytes"] - 4 * inspection["parameters"]["frozen"]
        epoch_budget = (compact * 112 + 99) // 100 + 8_000_000
        model_bytes = estimate["model_state_bytes"]
        final_budget = (model_bytes * 112 + 99) // 100 + 32_000_000
        remaining = 0 if final_only else 15 - completed_epochs
        required = (remaining + bool(remaining)) * epoch_budget + 2 * final_budget
        local_bytes = max(local_bytes, epoch_budget + final_budget + 64_000_000)
        rows.append({"trial_id": trial.id, "remaining_epochs": remaining, "compact_tensor_bytes_per_epoch": compact,
                     "epoch_budget_bytes": epoch_budget, "final_budget_bytes": final_budget,
                     "additional_drive_bytes": required})
    return {"policy": "append-only compact checkpoints", "trials": rows,
            "additional_drive_bytes": sum(row["additional_drive_bytes"] for row in rows),
            "runtime_local_bytes": local_bytes}


def check_storage(estimate, drive_free_bytes, staging):
    if (type(drive_free_bytes) is not int or drive_free_bytes < estimate["additional_drive_bytes"]):
        raise RuntimeError(f"Confirm at least {estimate['additional_drive_bytes']:,} additional free Drive bytes "
                           "and enter that confirmed capacity in DRIVE_FREE_BYTES.")
    anchor = Path(staging).absolute()
    while not anchor.exists():
        anchor = anchor.parent
    local_free = disk_usage(anchor).free
    if local_free < estimate["runtime_local_bytes"]:
        raise RuntimeError(f"Runtime staging needs {estimate['runtime_local_bytes']:,} free bytes")
    return {**estimate, "drive_free_bytes_confirmed_by_user": drive_free_bytes, "runtime_free_bytes": local_free}

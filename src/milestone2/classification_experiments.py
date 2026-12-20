"""Run the predefined Oxford-IIIT Pet TRAIN and VAL classification trials."""

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import PIL
import torch

from .classification import OxfordPetClassificationDataset
from .classification_config import load_preprocessing
from .classification_models import ClassifierFactory, TransferSettings, load_model_protocol, weight_source
from .classification_provenance import AUDIT_RUN_ID, open_classification_data
from .experiment_protocol import (AMP, OVERFLOW_LIMIT, PRIOR_COMPLETION_SHA256, Launch, check_storage, config_for,
                                  load_trials, storage_estimate, verified_prior)
from .experiment_results import baseline, comparison, finish_trial, save_comparison
from .experiment_storage import ExperimentCheckpoints, FrozenState, publish_json, read_completed, writer
from .files import read_json
from .gpu_environment import cuda_report, driver_report, float32_cuda, mixed_precision, probe
from .model_inspection import parameter_counts
from .model_weights import cached_weight
from .training_checkpoints import CheckpointError, CheckpointStore, IncompatibleCheckpoint
from .training_config import fingerprint, is_digest
from .training_engine import ClassificationTrainer
from .training_provenance import verify_training_preprocessing


def runtime_report():
    cuda = cuda_report(torch)
    if cuda["status"] != "PASS":
        raise RuntimeError(cuda.get("reason", "NVIDIA CUDA is unavailable"))
    device = cuda["selected_device"]
    fp32 = probe(float32_cuda, torch, device)
    fp16 = probe(lambda: mixed_precision(torch, device, torch.float16, scale_gradients=True))
    if fp32["status"] != "PASS":
        raise RuntimeError(f"Current-runtime CUDA FP32 check failed: {fp32}")
    return {"device": device, "cuda": cuda, "driver": driver_report(), "fp32": fp32, "fp16": fp16}


def make_datasets(verified, preprocessing):
    return tuple(OxfordPetClassificationDataset(verified, split, preprocessing) for split in ("train", "val"))


def _status(root):
    result = read_completed(root)
    if result is not None:
        return {"status": "completed", "result": result}
    if not root.exists():
        return {"status": "missing"}
    if not root.is_dir():
        raise ValueError(f"Unexpected trial path: {root}")
    failures = sorted(root.glob("failure-*.json"), reverse=True)
    if failures:
        return {"status": "blocked", "latest_recorded_failure": read_json(failures[0])}
    return {"status": "incomplete"}


def _choose(trials, statuses, launch):
    launch.validate(trials)
    selected = []
    for trial in trials:
        if not launch.all_remaining and trial.id not in launch.selected:
            continue
        state = statuses[trial.id]["status"]
        if state == "completed" or (launch.all_remaining and state != "missing"):
            continue
        if launch.resume == (state == "missing"):
            raise ValueError(f"{trial.id} is {state}. Select the appropriate start or resume control.")
        selected.append(trial)
    return selected


def _resume_point(root):
    path = root / "run.json"
    if path.is_symlink():
        raise ValueError(f"Unsafe run provenance: {path}")
    if not path.exists():
        return 0, False
    with TemporaryDirectory(prefix="classification-preflight-") as staging:
        store = CheckpointStore(root, staging, read_json(path)["identity"], trusted_project_directory=True)
        latest = store.latest()
    return ((latest.epoch, bool(latest.history["selection"]["stop_reason"])) if latest else (0, False))


def _progress(trial, generation, commit_seconds):
    row = generation.history["epochs"][-1]
    train, val = row["train"], row["validation"]
    selection = generation.history["selection"]
    print(f"{trial.id} | epoch {generation.epoch:02d} | TRAIN loss {train['loss']:.4f}, "
          f"accuracy {train['accuracy']:.2%} | VAL loss {val['loss']:.4f}, accuracy {val['accuracy']:.2%}, "
          f"macro-F1 {val['macro_f1']:.5f} | LR {row['learning_rate_used']:.2g} | "
          f"TRAIN {train['elapsed_seconds']:.1f}s, VAL forward {val['inference_seconds']:.2f}s | "
          f"GPU peak allocated/reserved {train['peak_allocated_bytes'] / 2**20:.0f}/"
          f"{train['peak_reserved_bytes'] / 2**20:.0f} MiB | updates "
          f"{train['successful_steps']}/{train['attempted_steps']} successful, {train['amp_skipped_steps']} skipped | "
          f"AMP scale {row['amp_scale_after_epoch']} | best epoch {selection['best']['epoch']}, "
          f"patience {selection['epochs_without_improvement']} | checkpoint verified ({commit_seconds:.1f}s)",
          flush=True)


class ClassificationExperiments:
    def __init__(self, source, project, cache, staging, source_sha256):
        self.source = Path(source).resolve()
        self.project, self.cache, self.staging = (Path(path).absolute() for path in (project, cache, staging))
        self.root = self.project / "experiments/classification"
        if (not self.project.is_dir() or self.project.resolve() != self.project or self.root.resolve() != self.root
                or any(path.resolve() != path or path.is_relative_to(self.project) or self.project.is_relative_to(path)
                       for path in (self.cache, self.staging)) or self.staging.is_relative_to(self.cache)
                or self.cache.is_relative_to(self.staging)):
            raise ValueError("Use the existing project and separate direct runtime-local cache and staging paths")
        if not is_digest(source_sha256):
            raise ValueError("Supply the independently verified source bundle SHA-256")
        self.source_sha256 = source_sha256
        self.trials = load_trials(self.source)
        self.reports = verified_prior(self.source)
        self.transfer = load_model_protocol(self.source)
        if self.transfer != TransferSettings():
            raise ValueError("The verified partial transfer policy differs")
        self.preprocessing = load_preprocessing(self.source)
        self.preprocessing_sha256 = verify_training_preprocessing(self.source)
        self.baseline = baseline(self.source)

    def prepare_data(self):
        verified, report = open_classification_data(
            self.source, self.project / f"dataset/audit/{AUDIT_RUN_ID}", self.cache,
            archive_directory=self.project / "dataset/archives",
        )
        provenance = {
            "kind": "oxford-iiit-pet", "dataset_sha256": fingerprint({
                key: report[key] for key in ("completion_sha256", "cache_inventory_sha256", "splits")}),
            "audit_completion_sha256": report["completion_sha256"],
            "cache_inventory_sha256": report["cache_inventory_sha256"],
            "fixed_splits": report["splits"], "historical_seed": 42,
            "archive_specs": read_json(self.source / "configs/milestone2/phase1b.json")["archives"],
            "historical_test_exposure": report["historical_test_exposure"],
        }
        return make_datasets(verified, self.preprocessing), provenance

    def weight(self, architecture):
        source = weight_source(architecture)
        weight = cached_weight(self.project / "model_weights/torchvision", source)
        expected = self.reports[architecture]["inspection"]["model"]["weight_file"]
        if weight.provenance() != expected:
            raise ValueError(f"The full pinned pretrained cache fingerprint differs for {architecture}")
        return weight

    def statuses(self):
        return {trial.id: _status(self.root / trial.id) for trial in self.trials}

    def summary(self):
        return comparison(self.trials, self.statuses(), self.baseline)

    def plan(self, launch, statuses=None):
        chosen = _choose(self.trials, self.statuses() if statuses is None else statuses, launch)
        work = [(trial, *(_resume_point(self.root / trial.id) if launch.resume else (0, False))) for trial in chosen]
        return storage_estimate(work, self.reports)

    def publish_comparison(self):
        """Publish a verified snapshot of existing results without running optimization."""
        with writer(self.root):
            return save_comparison(self.root, self.summary())

    def _run_trial(self, trial, launch, datasets, provenance, runtime, storage):
        directory = self.root / trial.id
        directory.mkdir(exist_ok=launch.resume)
        config = config_for(self.source, trial, launch)
        weight = self.weight(trial.architecture)
        inspection = self.reports[trial.architecture]["inspection"]
        factory = ClassifierFactory(trial.architecture, weight.source.enum, weight, self.transfer)

        def checked_factory():
            model = factory()
            fields = ("module_layout_sha256", "parameter_layout_sha256")
            if (not model.provenance["pretrained_loaded"] or model.engine_identity != factory.architecture_id
                    or any(model.provenance[key] != inspection["model"][key] for key in fields)
                    or parameter_counts(model) != inspection["parameters"]
                    or list(model.trainable_roots) != inspection["trainable_roots"]):
                raise ValueError(f"Architecture and trainable layout verification failed for {trial.architecture}")
            return model

        trainer = ClassificationTrainer(
            config, checked_factory, *datasets, architecture_id=factory.architecture_id, dataset_provenance=provenance,
            source_sha256=self.source_sha256, preprocessing_sha256=self.preprocessing_sha256,
            device=runtime["device"], fp16_verified=runtime["fp16"]["status"] == "PASS",
        )
        if trainer.scaler is not None:
            trainer.scaler = torch.amp.GradScaler("cuda", **AMP)
        frozen = FrozenState(trainer.model)
        trainer.context["experiment_protocol"] = {
            "trial": asdict(trial), "ordered_manifest_sha256": fingerprint([asdict(item) for item in self.trials]),
            "architecture_evidence_sha256": PRIOR_COMPLETION_SHA256, "model": trainer.model.provenance,
            "profile": launch.profile, "fallback_reason": launch.fallback_reason,
            "amp": AMP if trainer.scaler is not None else None, "overflow_limit": OVERFLOW_LIMIT,
            "checkpoint_format": frozen.identity,
            "gpu_total_memory_bytes": runtime["cuda"]["devices"][trainer.device.index]["memory"]["total_bytes"],
            "pillow_version": PIL.__version__,
        }
        store = ExperimentCheckpoints(directory, self.staging, trainer, frozen,
                                      progress=lambda head, elapsed: _progress(trial, head, elapsed),
                                      epoch_budget=storage["epoch_budget_bytes"])
        run_path = directory / "run.json"
        identity = store.identity
        if run_path.exists() or run_path.is_symlink():
            if run_path.is_symlink() or read_json(run_path)["identity"] != identity:
                raise IncompatibleCheckpoint("Run identity differs. Restore the exact original profile and runtime.")
        else:
            if store.latest() is not None:
                raise CheckpointError("A committed generation exists without its run provenance")
            publish_json(run_path, {"identity": identity, "runtime": runtime, "storage_preflight": storage,
                                    "execution_scope": {"train": True, "val": True, "test": False}})
        attempt = directory / f"attempt-{uuid4().hex}.json"
        publish_json(attempt, {"started_utc": datetime.now(timezone.utc).isoformat(), "resume": launch.resume,
                               "runtime": runtime, "storage_preflight": storage})
        print(f"{trial.id} | {'resume' if launch.resume else 'start'} | {trainer.device} | AdamW | "
              f"LR {config.learning_rate:g} | {trainer.precision.upper()} | "
              f"physical/effective batch {config.physical_batch_size}/{config.effective_batch_size}", flush=True)
        latest = trainer.fit(store, resume=launch.resume)
        if latest is None:
            raise RuntimeError("Expected a verified checkpoint before final evaluation")
        return finish_trial(trial, trainer, store, latest, datasets[1], self.preprocessing,
                            inspection["parameters"], storage["final_budget_bytes"], attempt=attempt)

    def execute(self, launch=Launch(), *, prepared=None, runtime=None):
        """Side effects are gated before runtime probes, data access and trial directory creation."""
        launch.validate(self.trials)
        if launch.authorize_actual_training is not True:
            return {"status": "authorization_required", "results": []}
        statuses = self.statuses()
        chosen = _choose(self.trials, statuses, launch)
        if not chosen:
            return {"status": "no_eligible_trials", "results": [], "comparison": comparison(self.trials, statuses, self.baseline)}
        check_storage(self.plan(launch, statuses), launch.drive_free_bytes, self.staging)
        runtime = runtime_report() if runtime is None else runtime
        if runtime["fp16"]["status"] != "PASS" and launch.profile.startswith("fp16"):
            raise RuntimeError(f"Current-runtime FP16 check failed: {runtime['fp16']}")
        datasets, provenance = self.prepare_data() if prepared is None else prepared
        if tuple(dataset.split for dataset in datasets) != ("train", "val"):
            raise PermissionError("The experiments require TRAIN and VAL and reject TEST")
        import matplotlib.pyplot  # Verify figure support before committing to training.

        results = []
        with writer(self.root):
            statuses = self.statuses()
            selected_now = _choose(self.trials, statuses, launch)
            if [trial.id for trial in chosen] != [trial.id for trial in selected_now]:
                raise RuntimeError("Trial status changed after preflight. Inspect the updated plan.")
            budget = check_storage(self.plan(launch, statuses), launch.drive_free_bytes, self.staging)
            for trial, allocation in zip(chosen, budget["trials"]):
                torch.cuda.empty_cache()
                try:
                    result = self._run_trial(trial, launch, datasets, provenance, runtime, {
                        **allocation, "drive_free_bytes_confirmed_by_user": launch.drive_free_bytes,
                        "runtime_free_bytes": budget["runtime_free_bytes"],
                    })
                except (Exception, KeyboardInterrupt) as error:
                    trial_dir = self.root / trial.id
                    if trial_dir.is_dir() and trial_dir.resolve() == trial_dir:
                        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                        detail = {"error_type": type(error).__name__, "reason": str(error), "trial_id": trial.id}
                        if hasattr(error, "counters"):
                            detail.update(epoch=error.epoch, optimizer_updates=error.counters)
                        try:
                            publish_json(trial_dir / f"failure-{timestamp}-{uuid4().hex}.json", detail)
                        except OSError as persistence_error:
                            error.add_note(f"Failure record could not be published: {persistence_error}")
                    raise
                results.append(result)
                print(f"{trial.id} | completed | {result['directory']} | SHA-256 {result['completion_sha256']}", flush=True)
                statuses[trial.id] = {"status": "completed", "result": result}
                summary = comparison(self.trials, statuses, self.baseline)
                comparison_directory = save_comparison(self.root, summary)
        return {"status": "completed", "results": results, "comparison": summary,
                "comparison_directory": str(comparison_directory)}

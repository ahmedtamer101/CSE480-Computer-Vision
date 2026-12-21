"""Run, resume and report the three pre-registered Mask R-CNN trials on TRAIN and VAL.

Results live under <project>/experiments/instance_segmentation/:
    registered_plan.json, registered_config.json   copies of the plan, made before the first trial
    pretrained_coco_weight.json                    full SHA-256 and size of the COCO Mask R-CNN file
    maskrcnn-lr2p5e-3/ ...                         one folder per trial: run.json, attempt-*.json,
                                                   epoch-*/ checkpoints, failure-*.json, result-*/
    summaries/summary-*/                           sealed tables and figures
    .writer                                        exists only while a session is writing

Safety rules enforced here (the same as for the semantic segmentation trials):
- Nothing trains unless authorize_actual_training is True.
- A completed trial is never rerun: it is skipped, and a new trial must not find an existing folder.
- Only one session may write at a time (the .writer lease).
- A resumed trial must have exactly the same run identity (source, data, weights, GPU, versions).
- TEST is never opened: only the TRAIN and VAL datasets exist.
"""

from datetime import datetime, timezone
import gc
from pathlib import Path
from shutil import disk_usage
from uuid import uuid4

import torch

from .classification_experiments import _choose, runtime_report  # noqa: F401  (runtime_report is used by the notebook)
from .experiment_protocol import FALLBACKS, Launch, check_storage
from .experiment_storage import publish_json, writer
from .files import read_json
from .instance_config import COCO_WEIGHT_ENUM, CONFIG_PATH, PLAN_PATH, PLAN_SHA256, load_plan
from .instance_data import InstanceSegmentationDataset, open_instance_data
from .instance_models import (acquire_coco_weight, build_maskrcnn, checkpoint_estimate, coco_weight_source,
                              factory_from_config, parameter_report)
from .instance_results import finish_trial, publish_summary, read_result, trial_rows
from .instance_training import InstanceCheckpoints, InstanceTrainer
from .model_weights import cached_weight
from .training_checkpoints import CheckpointError, IncompatibleCheckpoint
from .training_config import is_digest


EXPERIMENT_DIRECTORY = "experiments/instance_segmentation"
WEIGHT_PIN = "pretrained_coco_weight.json"
PIN_PURPOSE = "Pinned after the first verified download"
# These errors belong to one trial's settings, so "run all remaining" continues with the next trial.
TRIAL_ERRORS = (torch.cuda.OutOfMemoryError, FloatingPointError)
FINAL_EXTRA_BYTES = 192_000_000  # VAL detections (COCO RLE), examples and small files, on top of the weights.


def trial_status(directory):
    """completed, failed, incomplete or missing, for one trial folder."""
    result = read_result(directory)
    if result is not None:
        return {"status": "completed", "result": result}
    if not directory.exists():
        return {"status": "missing"}
    failures = sorted(directory.glob("failure-*.json"))
    if failures:
        return {"status": "failed", "latest_recorded_failure": read_json(failures[-1])}
    return {"status": "incomplete"}


def saved_epochs(directory):
    """Number of the last sealed epoch folder (0 when none), read without loading any checkpoint."""
    epochs = [int(path.name.split("-")[1]) for path in directory.glob("epoch-*") if (path / "completion.json").exists()]
    return max(epochs, default=0)


def storage_plan(trials, statuses, root, epoch_bytes, model_bytes, max_epochs):
    """Worst-case Drive allowance for the trials of one launch (all epochs still to run, plus final files)."""
    epoch_budget = (epoch_bytes * 112 + 99) // 100 + 8_000_000        # +12% and 8 MB for metadata
    final_budget = (model_bytes * 112 + 99) // 100 + FINAL_EXTRA_BYTES
    rows = []
    for trial in trials:
        remaining = max_epochs - saved_epochs(root / trial.id) if statuses[trial.id]["status"] != "missing" else max_epochs
        required = (remaining + bool(remaining)) * epoch_budget + 2 * final_budget
        rows.append({"trial_id": trial.id, "remaining_epochs": remaining, "epoch_budget_bytes": epoch_budget,
                     "final_budget_bytes": final_budget, "additional_drive_bytes": required})
    return {"policy": "append-only: every epoch checkpoint is kept", "trials": rows,
            "additional_drive_bytes": sum(row["additional_drive_bytes"] for row in rows),
            "runtime_local_bytes": epoch_budget + final_budget + 64_000_000}


def require_train_and_val(datasets):
    if (tuple(getattr(dataset, "split", None) for dataset in datasets) != ("train", "val")
            or not all(isinstance(dataset, InstanceSegmentationDataset) for dataset in datasets)):
        raise PermissionError("Instance segmentation uses TRAIN and VAL only and rejects TEST")


def reported_free_bytes(path):
    """Free bytes that the operating system reports for a folder, or None if it cannot tell (e.g. Drive not mounted)."""
    anchor = Path(path)
    while not anchor.exists() and anchor != anchor.parent:
        anchor = anchor.parent
    try:
        return disk_usage(anchor).free
    except OSError:
        return None


class InstanceSegmentationExperiments:
    """The three pre-registered Mask R-CNN trials."""

    def __init__(self, source, project, cache, staging, source_sha256):
        self.source = Path(source).resolve()
        self.project, self.cache, self.staging = (Path(path).absolute() for path in (project, cache, staging))
        self.root = self.project / EXPERIMENT_DIRECTORY
        if (not self.project.is_dir() or self.project.resolve() != self.project or self.root.resolve() != self.root
                or any(path.resolve() != path or path.is_relative_to(self.project) or self.project.is_relative_to(path)
                       for path in (self.cache, self.staging))
                or self.staging.is_relative_to(self.cache) or self.cache.is_relative_to(self.staging)):
            raise ValueError("Use the existing project folder and separate runtime-local cache and staging folders")
        if not is_digest(source_sha256):
            raise ValueError("Supply the independently verified source bundle SHA-256")
        self.source_sha256 = source_sha256
        self.config, self.trials = load_plan(self.source)
        self.weight_cache = self.project / "model_weights/torchvision"
        settings = self.config["preprocessing"]
        reference = build_maskrcnn(min_size=settings["min_size"], max_size=settings["max_size"])  # Counts only.
        self.counts = parameter_report(reference)
        self.sizes = checkpoint_estimate(reference)
        self._verified = {}

    # ---- Prerequisites ------------------------------------------------------------------------------

    def prepare_data(self):
        """Verify the dataset and build the TRAIN (2,937) and VAL (736) datasets. No TEST dataset exists."""
        data, provenance = open_instance_data(self.source, self.project, self.cache, self.config)
        datasets = tuple(InstanceSegmentationDataset(data, split, self.config) for split in ("train", "val"))
        return datasets, provenance

    def acquire_weight(self, *, allow_download=False):
        """Reuse or (only with allow_download=True) download the COCO file, then pin its full SHA-256.

        The first verified file is pinned in pretrained_coco_weight.json. Every later session must find
        exactly the same file, otherwise this raises and training cannot start.
        """
        self.staging.mkdir(parents=True, exist_ok=True)
        weight = acquire_coco_weight(self.weight_cache, self.staging, allow_download=allow_download)
        pin = {"schema": 1, "purpose": PIN_PURPOSE, **weight.provenance()}
        path = self.root / WEIGHT_PIN
        if path.exists() or path.is_symlink():
            if path.is_symlink() or read_json(path) != pin:
                raise ValueError(f"The COCO weight file differs from the pinned record {path}")
        else:
            self.root.mkdir(parents=True, exist_ok=True)
            publish_json(path, pin)
        return weight

    def pinned_weight(self):
        """The cached COCO weight, required to match the pinned record exactly."""
        path = self.root / WEIGHT_PIN
        if not path.is_file() or path.is_symlink():
            raise ValueError("The COCO weight is not pinned yet. Run the weight acquisition cell first.")
        weight = cached_weight(self.weight_cache, coco_weight_source())
        if read_json(path) != {"schema": 1, "purpose": PIN_PURPOSE, **weight.provenance()}:
            raise ValueError("The cached COCO weight differs from the pinned record")
        return weight

    # ---- Status and storage -------------------------------------------------------------------------

    def statuses(self):
        """Status of each trial. A completed trial is fully re-hashed once per session."""
        states = {}
        for trial in self.trials:
            if trial.id not in self._verified:
                states[trial.id] = trial_status(self.root / trial.id)
                if states[trial.id]["status"] == "completed":
                    self._verified[trial.id] = states[trial.id]
            else:
                states[trial.id] = self._verified[trial.id]
        return states

    def progress(self, statuses=None):
        """A small status table for the notebook."""
        rows = trial_rows(self.trials, self.statuses() if statuses is None else statuses, PLAN_SHA256)
        for row in rows:
            row["saved_epochs"] = saved_epochs(self.root / row["trial_id"])
        names = ("trial_index", "trial_id", "learning_rate", "status", "saved_epochs", "best_epoch", "val_mask_ap",
                 "val_box_ap", "chosen", "error_text")
        return [{name: row[name] for name in names} for row in rows]

    def plan(self, launch, statuses=None):
        statuses = self.statuses() if statuses is None else statuses
        chosen = _choose(self.trials, statuses, launch)
        return storage_plan(chosen, statuses, self.root, self.sizes["epoch_checkpoint_bytes"],
                            self.sizes["model_state_bytes"], self.config["training"]["max_epochs"])

    def drive_space_estimate(self, expected_epochs=8):
        """Space for all three trials: expected (about 8 epochs each) and worst case (10 epochs each)."""
        epoch = self.sizes["epoch_checkpoint_bytes"]
        final = self.sizes["model_state_bytes"] + FINAL_EXTRA_BYTES
        maximum = self.config["training"]["max_epochs"]
        statuses = self.statuses()
        remaining = [trial for trial in self.trials if statuses[trial.id]["status"] != "completed"]
        return {"epoch_checkpoint_bytes": epoch, "final_result_bytes": final,
                "all_trials_expected_bytes": len(self.trials) * (expected_epochs * epoch + final),
                "all_trials_maximum_bytes": len(self.trials) * (maximum * epoch + final),
                "remaining_trials": len(remaining),
                "remaining_maximum_bytes": sum((maximum - saved_epochs(self.root / t.id)) * epoch + final
                                               for t in remaining),
                "reported_free_bytes": reported_free_bytes(self.project)}

    # ---- Training -----------------------------------------------------------------------------------

    def _register_plan(self):
        """Copy the plan and configuration to Drive before the first trial. Later sessions must match them."""
        for name, source in (("registered_plan.json", PLAN_PATH), ("registered_config.json", CONFIG_PATH)):
            path, registered = self.root / name, read_json(self.source / source)
            if path.exists() or path.is_symlink():
                if path.is_symlink() or read_json(path) != registered:
                    raise ValueError(f"{name} on Drive differs from this source bundle")
            else:
                publish_json(path, registered)

    def _run_trial(self, trial, launch, datasets, provenance, runtime, weight, storage):
        """Start or resume one trial, then seal its final VAL results."""
        directory = self.root / trial.id
        directory.mkdir(exist_ok=launch.resume)  # A new trial must not find an existing folder.
        trainer = InstanceTrainer(
            self.config, trial, factory_from_config(self.config, COCO_WEIGHT_ENUM, weight), *datasets,
            plan_sha256=PLAN_SHA256, dataset_provenance=provenance, source_sha256=self.source_sha256,
            device=runtime["device"], fp16_verified=runtime["fp16"]["status"] == "PASS")
        if not trainer.model.provenance["pretrained_loaded"]:
            raise ValueError("Training requires the COCO weights")
        store = InstanceCheckpoints(directory, self.staging, trainer.identity(trial.id),
                                    epoch_budget=storage["epoch_budget_bytes"],
                                    progress=lambda generation, seconds: print_epoch(trial, generation, seconds))
        run_path = directory / "run.json"
        if run_path.exists() or run_path.is_symlink():
            if run_path.is_symlink() or read_json(run_path)["identity"] != store.identity:
                raise IncompatibleCheckpoint("Run identity differs. Use the same source ZIP, GPU type and versions.")
        else:
            if store.latest() is not None:
                raise CheckpointError("Saved epochs exist without their run.json")
            publish_json(run_path, {"identity": store.identity, "runtime": runtime, "storage_preflight": storage,
                                    "execution_scope": {"train": True, "val": True, "test": False}})
        attempt = directory / f"attempt-{uuid4().hex}.json"
        publish_json(attempt, {"started_utc": datetime.now(timezone.utc).isoformat(), "resume": launch.resume,
                               "runtime": runtime, "storage_preflight": storage})
        print(f"{trial.id} | {'resume' if launch.resume else 'start'} | LR {trial.learning_rate:g} | "
              f"{trainer.precision.upper()} | batch {self.config['training']['batch_size']}", flush=True)
        latest = trainer.fit(store, resume=launch.resume)
        if latest is None:
            raise RuntimeError("Expected a saved epoch before the final evaluation")
        return finish_trial(trial, trainer, store, latest, self.counts, storage["final_budget_bytes"], attempt=attempt)

    def _record_problem(self, trial, error):
        """Save the error text. An interruption stays resumable and is not counted as a failed trial."""
        kind = "interruption" if isinstance(error, KeyboardInterrupt) else "failure"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        detail = {"error_type": type(error).__name__, "reason": str(error), "trial_id": trial.id}
        try:
            publish_json(self.root / trial.id / f"{kind}-{stamp}-{uuid4().hex}.json", detail)
        except OSError as problem:
            error.add_note(f"The {kind} record could not be saved: {problem}")
        print(f"{trial.id} | {kind} recorded | {type(error).__name__}: {error}", flush=True)

    def execute(self, launch=Launch(selected=("maskrcnn-lr2p5e-3",)), *, prepared=None, runtime=None):
        """Train the selected trials. Nothing happens unless training is explicitly authorized."""
        launch.validate(self.trials)
        if launch.profile != FALLBACKS[0]:
            # The profile field belongs to the shared launch controls of the classification trials. The instance
            # trials always use the registered FP16 setting and batch size, so it must stay at its default.
            raise ValueError("The instance trials use the registered FP16 settings only. Keep the default profile.")
        if launch.authorize_actual_training is not True:
            return {"status": "authorization_required", "completed": [], "failed": []}
        statuses = self.statuses()
        chosen = _choose(self.trials, statuses, launch)
        if not chosen:
            return {"status": "no_eligible_trials", "completed": [], "failed": []}
        check_storage(self.plan(launch, statuses), launch.drive_free_bytes, self.staging)
        runtime = runtime_report() if runtime is None else runtime
        if runtime["fp16"]["status"] != "PASS":
            raise RuntimeError(f"Current-runtime FP16 check failed: {runtime['fp16']}")
        weight = self.pinned_weight()
        datasets, provenance = self.prepare_data() if prepared is None else prepared
        require_train_and_val(datasets)
        import matplotlib.pyplot  # noqa: F401  Check figure support before training.
        import pycocotools.cocoeval  # noqa: F401  Check the AP evaluator before training.

        completed, failed, summary = [], [], None
        with writer(self.root):
            self._register_plan()
            statuses = self.statuses()
            if _choose(self.trials, statuses, launch) != chosen:
                raise RuntimeError("Trial status changed after the storage check. Inspect the status table.")
            budget = check_storage(self.plan(launch, statuses), launch.drive_free_bytes, self.staging)
            for trial, allocation in zip(chosen, budget["trials"]):
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                try:
                    result = self._run_trial(trial, launch, datasets, provenance, runtime, weight, allocation)
                except (Exception, KeyboardInterrupt) as error:
                    if (self.root / trial.id).is_dir():
                        self._record_problem(trial, error)
                    if not isinstance(error, TRIAL_ERRORS):
                        raise  # Storage, identity and interruption problems stop the session.
                    failed.append(trial.id)
                    statuses[trial.id] = trial_status(self.root / trial.id)
                else:
                    completed.append(trial.id)
                    statuses[trial.id] = self._verified[trial.id] = {"status": "completed", "result": result}
                    print(f"{trial.id} | completed | VAL mask AP {result['val_mask_ap']:.4f}, box AP "
                          f"{result['val_box_ap']:.4f} | SHA-256 {result['completion_sha256']}", flush=True)
                summary = publish_summary(self.root, self.trials, statuses, self.config, PLAN_SHA256)
        return {"status": "finished", "completed": completed, "failed": failed, "summary_directory": str(summary)}

    # ---- Reporting ----------------------------------------------------------------------------------

    def summary(self):
        """All three trials, from saved results only."""
        return trial_rows(self.trials, self.statuses(), PLAN_SHA256)

    def publish(self):
        """Save tables and figures from sealed results. No model is trained or evaluated."""
        with writer(self.root):
            return publish_summary(self.root, self.trials, self.statuses(), self.config, PLAN_SHA256, figures=True)


def print_epoch(trial, generation, commit_seconds):
    """One progress line per saved epoch."""
    row = generation.history["epochs"][-1]
    train, val = row["train"], row["validation"]
    selection = generation.history["selection"]
    memory = ("n/a" if train["peak_allocated_bytes"] is None
              else f"{train['peak_allocated_bytes'] / 2**20:.0f}/{train['peak_reserved_bytes'] / 2**20:.0f} MiB")
    print(f"{trial.id} | epoch {generation.epoch:02d} | TRAIN loss {train['loss']:.4f} (mask {train['loss_mask']:.4f}) | "
          f"VAL loss {val['val_loss']:.4f} | VAL mask AP {val['mask_ap']:.4f} (AP50 {val['mask_ap50']:.4f}), "
          f"box AP {val['box_ap']:.4f} (AP50 {val['box_ap50']:.4f}) | LR {train['learning_rate_last']:.3g} | "
          f"TRAIN {train['elapsed_seconds']:.0f}s | GPU peak {memory} | AMP scale {row['amp_scale_after_epoch']}, "
          f"skipped {train['amp_skipped_steps']}/{train['attempted_steps']} | best epoch {selection['best']['epoch']}, "
          f"no improvement {selection['epochs_without_improvement']} | saved ({commit_seconds:.1f}s)", flush=True)

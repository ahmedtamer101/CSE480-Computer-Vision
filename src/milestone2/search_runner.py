"""Run, resume and report the pre-registered ViT-B/16 random search on TRAIN and VAL.

Data access, weights, checkpoints, result files and seals come from the existing experiment code.
TEST is never opened: only TRAIN and VAL datasets are built, and every other split is rejected.
"""

from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import gc
from pathlib import Path
from shutil import disk_usage
from uuid import uuid4

import PIL
import torch

from .classification_experiments import ClassificationExperiments, _choose, _progress, _resume_point, _status, runtime_report
from .classification_models import weight_source
from .classification_search import (PLAN_SHA256, SEARCH_PLAN, SEARCH_SELECTION, load_plan, load_selection, ranking_key,
                                    training_config)
from .experiment_protocol import AMP, OVERFLOW_LIMIT, PRIOR_COMPLETION_SHA256, Launch, check_storage, storage_estimate
from .experiment_results import finish_trial
from .experiment_storage import ExperimentCheckpoints, FrozenState, publish_json, writer
from .files import read_json, sha256_file
from .model_inspection import parameter_counts
from .search_results import initial_row, publish_summary, search_rows
from .search_training import TRAINABLE_PARAMETERS, SearchModelFactory, SearchTrainer
from .training_checkpoints import CheckpointError, IncompatibleCheckpoint


BEST_INITIAL_TRIAL = "vit-b16-lr1e-4"
# SHA-256 of each initial trial's completion.json, taken from the Phase 4 Colab evidence.
INITIAL_RESULTS = {
    "resnet50-lr1e-4": "462d299fa5abae1c5bf9083bf202fa192693ed1c36b01278a8b2404cab71e99a",
    "resnet50-lr3e-4": "87c0d0574fdff5a5108b1390db3bf45d18dd9a329bf950d4452c231e52aa95cf",
    "vit-b16-lr1e-4": "a3428d5491db62fd70e6416bea130ddc739d3f64f47f6e1c31a577e22f7248a8",
    "vit-b16-lr3e-4": "cdcbbc782b7bc13280dfee6b4b2625a4fc8c1a19fa437f6aa0ab7ab198c13158",
    "efficientnet-b0-lr1e-4": "8a411ce16fe4c7320ed3bfe7ea1e0095a78ea23a1c78b1f068c291e6f2d1f03f",
    "efficientnet-b0-lr3e-4": "ecfd9e0fac3b6e44ec25b543cb53f12949ce650722c8c76797497d79fb50eae4",
}
# These errors belong to one trial's settings, so "run all remaining" may continue with the next trial.
TRIAL_ERRORS = (torch.cuda.OutOfMemoryError, FloatingPointError)


def search_status(root):
    """Return completed, failed, incomplete or missing for one trial directory."""
    state = _status(root)
    return {**state, "status": "failed"} if state["status"] == "blocked" else state


def search_storage(work, reports):
    """Drive allowance for (trial, finished epochs, final-only) entries, using the initial trials' formula."""
    rows, local_bytes = [], 0
    for trial, epochs, final_only in work:
        # Each extra trainable parameter moves from "frozen" to 4 bytes of weight plus 8 bytes of AdamW state.
        extra = TRAINABLE_PARAMETERS[trial.unfrozen_blocks] - TRAINABLE_PARAMETERS[1]
        inspection = deepcopy(reports["vit_b_16"]["inspection"])
        inspection["checkpoint_estimate"]["estimated_epoch_tensor_bytes"] += 8 * extra
        inspection["parameters"]["frozen"] -= extra
        estimate = storage_estimate([(trial, epochs, final_only)], {"vit_b_16": {"inspection": inspection}})
        rows.extend(estimate["trials"])
        local_bytes = max(local_bytes, estimate["runtime_local_bytes"])
    return {"policy": "append-only compact checkpoints", "trials": rows,
            "additional_drive_bytes": sum(row["additional_drive_bytes"] for row in rows),
            "runtime_local_bytes": local_bytes}


def check_launch(launch, trials):
    """Only the profile of the six initial trials is allowed, so results stay comparable."""
    launch.validate(trials)
    if launch.profile != "fp16-b16":
        raise ValueError("The random search uses FP16 with physical batch 16 only")


def require_train_and_val(datasets):
    """Stop before training if anything other than TRAIN followed by VAL is supplied."""
    if tuple(dataset.split for dataset in datasets) != ("train", "val"):
        raise PermissionError("The random search uses TRAIN and VAL only and rejects TEST")


class HyperparameterSearch(ClassificationExperiments):
    """The 20 pre-registered trials, stored beside (never inside) the six initial trials."""

    def __init__(self, source, project, cache, staging, source_sha256):
        super().__init__(source, project, cache, staging, source_sha256)
        self.initial_root, self.initial_trials = self.root, self.trials
        self.root = self.project / "experiments/classification_search"
        if self.root.resolve() != self.root:
            raise ValueError("Use the direct project experiment directory")
        self.config, self.trials = load_plan(self.source)
        self.selection = load_selection(self.source)
        self._initial_rows = None
        self._initial_result = None
        self._verified = {}

    # ---- Checks and status -------------------------------------------------------------------

    def verify_initial_trials(self):
        """Re-hash the six sealed trials on Drive and confirm that ViT-B/16 was the best on VAL."""
        rows = []
        for index, trial in enumerate(self.initial_trials, start=1):
            state = _status(self.initial_root / trial.id)
            if state["status"] != "completed" or state["result"]["completion_sha256"] != INITIAL_RESULTS[trial.id]:
                raise ValueError(f"The sealed initial trial {trial.id} is missing or differs from the recorded evidence")
            result = state["result"]
            folder = self.initial_root / trial.id
            sizes = [path.stat().st_size for path in folder.glob("epoch-*/checkpoint.pt")]
            rows.append({"trial_index": index, "trial_id": trial.id, "val_accuracy": result["val_accuracy"],
                         "val_macro_f1": result["val_macro_f1"], "epochs": result["epochs_completed"],
                         "trainable_parameters": result["parameter_counts"]["trainable"],
                         "checkpoint_files": len(sizes), "checkpoint_bytes": sum(sizes),
                         "result_bytes": sum(path.stat().st_size for path in Path(result["directory"]).iterdir()),
                         "status": "sealed and verified"})
        if min(rows, key=ranking_key)["trial_id"] != BEST_INITIAL_TRIAL:
            raise ValueError("ViT-B/16 is not the best initial classifier on VAL")
        self._initial_rows = rows
        return rows

    def initial_result(self):
        """The sealed result of trial 0, read from Drive. The hash check stops the search if it differs."""
        if self._initial_result is None:
            trial_id = self.selection["initial_trial"]["trial_id"]
            state = _status(self.initial_root / trial_id)
            if state["status"] != "completed":
                raise ValueError(f"The sealed result of trial 0 ({trial_id}) is missing from {self.initial_root}")
            self._initial_result = state["result"]
        initial_row(self._initial_result, self.selection)
        return self._initial_result

    def _rows(self, statuses):
        """Trial 0 and the 20 searched trials."""
        return search_rows(self.trials, statuses, PLAN_SHA256, initial_row(self.initial_result(), self.selection))

    def _publish(self, statuses, *, figures=False):
        return publish_summary(self.root, self.trials, statuses, self.config, self.selection, self.initial_result(),
                               PLAN_SHA256, figures=figures)

    def statuses(self):
        """Status of each planned trial. A completed trial is fully re-hashed once per session."""
        states = {}
        for trial in self.trials:
            known = self._verified.get(trial.id)
            marker = Path(known["result"]["directory"]) / "completion.json" if known else None
            if known and marker.is_file() and sha256_file(marker) == known["result"]["completion_sha256"]:
                states[trial.id] = known
                continue
            states[trial.id] = search_status(self.root / trial.id)
            if states[trial.id]["status"] == "completed":
                self._verified[trial.id] = states[trial.id]
        return states

    def progress(self, statuses=None):
        """A small status table for the notebook."""
        rows = self._rows(self.statuses() if statuses is None else statuses)
        for row in rows:
            root = self.initial_root if row["trial_index"] == 0 else self.root
            row["saved_epochs"] = len(list((root / row["trial_id"]).glob("epoch-*/completion.json")))
        names = ("trial_index", "trial_id", "candidate", "status", "saved_epochs", "learning_rate", "weight_decay",
                 "effective_batch_size", "dropout", "unfrozen_blocks", "label_smoothing", "val_accuracy",
                 "val_macro_f1", "best_epoch", "rank", "error_text")
        return [{name: row[name] for name in names} for row in rows]

    # ---- Storage -----------------------------------------------------------------------------

    def plan(self, launch, statuses=None):
        """Worst-case Drive allowance for the trials this launch would run."""
        chosen = _choose(self.trials, self.statuses() if statuses is None else statuses, launch)
        return search_storage([(trial, *(_resume_point(self.root / trial.id) if launch.resume else (0, False)))
                               for trial in chosen], self.reports)

    def drive_space_estimate(self, statuses=None):
        """Estimate the space still needed, from the real checkpoint sizes of the six initial trials."""
        initial = self._initial_rows or self.verify_initial_trials()
        statuses = self.statuses() if statuses is None else statuses
        # Average bytes stored per trainable parameter and average number of epochs before early stopping.
        bytes_per_parameter = (sum(row["checkpoint_bytes"] for row in initial)
                               / sum(row["trainable_parameters"] * row["checkpoint_files"] for row in initial))
        epochs = sum(row["checkpoint_files"] for row in initial) / len(initial)
        result_bytes = next(row["result_bytes"] for row in initial if row["trial_id"] == BEST_INITIAL_TRIAL)
        maximum_epochs = self.config["fixed_protocol"]["max_epochs"]

        def needed(trials, epoch_count):
            return round(sum(TRAINABLE_PARAMETERS[trial.unfrozen_blocks] * bytes_per_parameter * epoch_count
                             + result_bytes for trial in trials))

        remaining = [trial for trial in self.trials if statuses[trial.id]["status"] != "completed"]
        return {"bytes_per_trainable_parameter": bytes_per_parameter, "average_epochs_of_initial_trials": epochs,
                "all_trials_expected_bytes": needed(self.trials, epochs),
                "all_trials_maximum_bytes": needed(self.trials, maximum_epochs),
                "remaining_trials": len(remaining), "remaining_expected_bytes": needed(remaining, epochs),
                "remaining_maximum_bytes": needed(remaining, maximum_epochs),
                "reported_free_bytes": disk_usage(self.project).free}

    # ---- Training ----------------------------------------------------------------------------

    def _register_plan(self):
        """Copy the plan and the selection rule to Drive before the first trial. Later sessions must match them."""
        for name, source in (("registered_plan.json", SEARCH_PLAN), ("registered_selection.json", SEARCH_SELECTION)):
            path, registered = self.root / name, read_json(self.source / source)
            if path.exists() or path.is_symlink():
                if path.is_symlink() or read_json(path) != registered:
                    raise ValueError(f"{name}, registered on Drive, differs from this source bundle")
            else:
                publish_json(path, registered)

    def _make_trainer(self, trial, datasets, provenance, runtime):
        """Build a fresh pretrained model and the trainer for one trial."""
        verified = self.weight(trial.architecture)
        factory = SearchModelFactory(trial, weight_source(trial.architecture).enum, verified,
                                     self.reports[trial.architecture]["inspection"])
        return SearchTrainer(
            training_config(trial), factory, *datasets, label_smoothing=trial.label_smoothing,
            architecture_id=f"vit_b_16-{trial.id}-{PLAN_SHA256[:12]}", dataset_provenance=provenance,
            source_sha256=self.source_sha256, preprocessing_sha256=self.preprocessing_sha256,
            device=runtime["device"], fp16_verified=runtime["fp16"]["status"] == "PASS")

    def _run_trial(self, trial, launch, datasets, provenance, runtime, storage):
        """Start or resume one trial, then seal its final VAL results."""
        directory = self.root / trial.id
        directory.mkdir(exist_ok=launch.resume)  # A new trial must not find an existing directory.
        trainer = self._make_trainer(trial, datasets, provenance, runtime)
        frozen = FrozenState(trainer.model)
        trainer.context["experiment_protocol"] = {
            "trial": asdict(trial), "plan_sha256": PLAN_SHA256,
            "architecture_evidence_sha256": PRIOR_COMPLETION_SHA256, "model": trainer.model.provenance,
            "profile": launch.profile, "amp": AMP if trainer.scaler is not None else None,
            "overflow_limit": OVERFLOW_LIMIT, "checkpoint_format": frozen.identity,
            "gpu_total_memory_bytes": self._gpu_memory(runtime, trainer.device), "pillow_version": PIL.__version__,
        }
        store = ExperimentCheckpoints(directory, self.staging, trainer, frozen,
                                      progress=lambda head, elapsed: _progress(trial, head, elapsed),
                                      epoch_budget=storage["epoch_budget_bytes"])
        run_path = directory / "run.json"
        if run_path.exists() or run_path.is_symlink():
            if run_path.is_symlink() or read_json(run_path)["identity"] != store.identity:
                raise IncompatibleCheckpoint("Run identity differs. Restore the exact original runtime and source.")
        else:
            if store.latest() is not None:
                raise CheckpointError("A committed generation exists without its run provenance")
            publish_json(run_path, {"identity": store.identity, "runtime": runtime, "storage_preflight": storage,
                                    "execution_scope": {"train": True, "val": True, "test": False}})
        attempt = directory / f"attempt-{uuid4().hex}.json"
        publish_json(attempt, {"started_utc": datetime.now(timezone.utc).isoformat(), "resume": launch.resume,
                               "runtime": runtime, "storage_preflight": storage})
        print(f"{trial.id} | {'resume' if launch.resume else 'start'} | {trial.settings()}", flush=True)
        latest = trainer.fit(store, resume=launch.resume)
        if latest is None:
            raise RuntimeError("Expected a verified checkpoint before final evaluation")
        return finish_trial(trial, trainer, store, latest, datasets[1], self.preprocessing,
                            parameter_counts(trainer.model), storage["final_budget_bytes"], attempt=attempt)

    @staticmethod
    def _gpu_memory(runtime, device):
        return runtime["cuda"]["devices"][device.index]["memory"]["total_bytes"] if device.type == "cuda" else None

    def _record_problem(self, trial, error):
        """Save the error text. An interruption stays resumable and is not counted as a failed trial."""
        kind = "interruption" if isinstance(error, KeyboardInterrupt) else "failure"
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        detail = {"error_type": type(error).__name__, "reason": str(error), "trial_id": trial.id}
        if hasattr(error, "counters"):
            detail.update(epoch=error.epoch, optimizer_updates=error.counters)
        try:
            publish_json(self.root / trial.id / f"{kind}-{timestamp}-{uuid4().hex}.json", detail)
        except OSError as problem:
            error.add_note(f"The {kind} record could not be saved: {problem}")
            raise error
        print(f"{trial.id} | {kind} recorded | {type(error).__name__}: {error}", flush=True)

    def execute(self, launch=Launch(selected=("search-01",)), *, prepared=None, runtime=None):
        """Train the selected trials. Nothing happens unless training is explicitly authorized."""
        check_launch(launch, self.trials)
        if launch.authorize_actual_training is not True:
            return {"status": "authorization_required", "completed": [], "failed": []}
        if self._initial_rows is None:
            self.verify_initial_trials()
        self.initial_result()
        statuses = self.statuses()
        chosen = _choose(self.trials, statuses, launch)
        if not chosen:
            return {"status": "no_eligible_trials", "completed": [], "failed": []}
        check_storage(self.plan(launch, statuses), launch.drive_free_bytes, self.staging)
        runtime = runtime_report() if runtime is None else runtime
        if runtime["fp16"]["status"] != "PASS":
            raise RuntimeError(f"Current-runtime FP16 check failed: {runtime['fp16']}")
        datasets, provenance = self.prepare_data() if prepared is None else prepared
        require_train_and_val(datasets)
        import matplotlib.pyplot  # noqa: F401  Check figure support before training.

        completed, failed = [], []
        with writer(self.root):
            self._register_plan()
            statuses = self.statuses()
            if _choose(self.trials, statuses, launch) != chosen:
                raise RuntimeError("Trial status changed after the storage check. Inspect the updated plan.")
            budget = check_storage(self.plan(launch, statuses), launch.drive_free_bytes, self.staging)
            for trial, allocation in zip(chosen, budget["trials"]):
                gc.collect()
                torch.cuda.empty_cache()
                try:
                    result = self._run_trial(trial, launch, datasets, provenance, runtime, {
                        **allocation, "drive_free_bytes_confirmed_by_user": launch.drive_free_bytes,
                        "runtime_free_bytes": budget["runtime_free_bytes"]})
                except (Exception, KeyboardInterrupt) as error:
                    if (self.root / trial.id).is_dir():
                        self._record_problem(trial, error)
                    if not isinstance(error, TRIAL_ERRORS):
                        raise  # Storage, identity and interruption problems stop the session.
                    failed.append(trial.id)
                    statuses[trial.id] = search_status(self.root / trial.id)
                else:
                    completed.append(trial.id)
                    statuses[trial.id] = self._verified[trial.id] = {"status": "completed", "result": result}
                    print(f"{trial.id} | completed | VAL accuracy {result['val_accuracy']:.6f} | "
                          f"SHA-256 {result['completion_sha256']}", flush=True)
                summary = self._publish(statuses)
        return {"status": "finished", "completed": completed, "failed": failed, "summary_directory": str(summary)}

    # ---- Reporting ---------------------------------------------------------------------------

    def summary(self):
        """Trial 0 and all 20 searched trials, in order, from saved results only."""
        return self._rows(self.statuses())

    def publish(self):
        """Save tables and figures from sealed results. No model is trained or evaluated."""
        with writer(self.root):
            return self._publish(self.statuses(), figures=True)

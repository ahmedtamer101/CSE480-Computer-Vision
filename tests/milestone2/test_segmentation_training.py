"""Tiny synthetic training runs on the CPU: resume, no overwrite, failures, run identity, results and figures."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from milestone2.experiment_protocol import Launch
from milestone2.files import read_json
from milestone2.segmentation_config import PLAN_SHA256, SegmentationTrial, load_plan
from milestone2.segmentation_figures import plot_confusion, plot_examples, plot_per_class_iou, plot_training_curves
from milestone2.segmentation_results import RESULT_FILES, chosen_setting, example_positions, table_2_2, trial_rows, verify_summary
from milestone2.segmentation_runner import SemanticSegmentationExperiments, require_train_and_val, storage_plan
from milestone2.segmentation_training import SegmentationCheckpoints, SegmentationTrainer, evaluate, train_epoch
from milestone2.training_checkpoints import CheckpointError, IncompatibleCheckpoint
from milestone2.training_config import fingerprint

from segmentation_synthetic import SOURCE, small_config, synthetic_datasets, tiny_factory


TRIAL = SegmentationTrial(1, "seg-lr1e-4", 0.001)
PROVENANCE = {"kind": "synthetic", "dataset_sha256": fingerprint("synthetic segmentation data")}
FAKE_RUNTIME = {"device": "cpu", "fp16": {"status": "PASS"}, "note": "synthetic CPU test runtime"}


def setUpModule():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    unittest.addModuleCleanup(torch.set_num_threads, threads)


def make_trainer(datasets, config, trial=TRIAL):
    return SegmentationTrainer(config, trial, tiny_factory, *datasets, plan_sha256=PLAN_SHA256,
                               dataset_provenance=PROVENANCE, source_sha256=fingerprint("source"))


def losses(generation):
    return [(row["train"]["loss"], row["validation"]["mean_iou"]) for row in generation.history["epochs"]]


class TrainingLoopTests(unittest.TestCase):
    def test_one_epoch_reports_every_quantity_and_learns(self):
        with TemporaryDirectory() as temporary:
            config = small_config()
            datasets = synthetic_datasets(temporary, config)
            trainer = make_trainer(datasets, config)
            before = evaluate(trainer.model, trainer.val_loader, trainer.device, trainer.precision)
            train = train_epoch(trainer.model, trainer.train_loader, trainer.optimizer, None, trainer.device, "fp32")
            after = evaluate(trainer.model, trainer.val_loader, trainer.device, trainer.precision, keep_predictions=True)
            self.assertEqual(train["samples"], 6)
            self.assertEqual((train["attempted_steps"], train["successful_steps"], train["amp_skipped_steps"]), (2, 2, 0))
            self.assertEqual(train["pixels"], 6 * 32 * 32)
            self.assertLess(after["loss"], before["loss"])
            self.assertEqual(after["pixels"], 3 * 32 * 32)
            self.assertEqual(sum(map(sum, after["confusion_matrix"])), 3 * 32 * 32)
            self.assertEqual(tuple(after["predicted_masks"].shape), (3, 32, 32))
            self.assertEqual([row["image_id"] for row in after["per_image"]], ["val_pet_0", "val_pet_1", "val_pet_2"])
            self.assertGreater(after["inference_seconds"], 0)
            with self.assertRaises(PermissionError):  # The loops refuse the wrong split.
                evaluate(trainer.model, trainer.train_loader, trainer.device, "fp32")
            with self.assertRaises(PermissionError):
                train_epoch(trainer.model, trainer.val_loader, trainer.optimizer, None, trainer.device, "fp32")

    def test_resume_gives_the_same_history_as_an_uninterrupted_run(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = small_config(max_epochs=3, patience=5)
            datasets = synthetic_datasets(root / "data", config)
            staging = (root / "staging").resolve()
            trainer = make_trainer(datasets, config)
            straight = trainer.fit(SegmentationCheckpoints((root / "straight").resolve() / TRIAL.id, staging,
                                                           trainer.identity(TRIAL.id)))
            trial_dir = (root / "resumed").resolve() / TRIAL.id
            first = make_trainer(datasets, config)
            store = SegmentationCheckpoints(trial_dir, staging, first.identity(TRIAL.id))
            self.assertEqual(first.fit(store, through_epoch=1).epoch, 1)
            with self.assertRaisesRegex(CheckpointError, "Use resume"):
                make_trainer(datasets, config).fit(store)  # Saved epochs are never trained over.
            resumed = make_trainer(datasets, config).fit(store, resume=True)
            self.assertEqual(resumed.epoch, 3)
            self.assertEqual(losses(resumed), losses(straight))
            self.assertEqual(resumed.history["selection"]["stop_reason"], "max_epochs")
            folders = sorted(path.name for path in trial_dir.iterdir())
            self.assertEqual(len(folders), 3)
            again = make_trainer(datasets, config).fit(store, resume=True)  # A finished trial trains no further epoch.
            self.assertEqual(again.name, resumed.name)
            self.assertEqual(sorted(path.name for path in trial_dir.iterdir()), folders)
            best = store.best(resumed)
            self.assertEqual(best.epoch, resumed.history["selection"]["best"]["epoch"])
            state = store.load(best)
            self.assertEqual(set(state), {"model", "optimizer", "scheduler", "scaler", "rng", "log", "completed_epoch"})

    def test_a_changed_checkpoint_or_identity_is_detected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = small_config(max_epochs=2)
            datasets = synthetic_datasets(root / "data", config)
            trainer = make_trainer(datasets, config)
            trial_dir, staging = (root / "runs").resolve() / TRIAL.id, (root / "staging").resolve()
            latest = trainer.fit(SegmentationCheckpoints(trial_dir, staging, trainer.identity(TRIAL.id)), through_epoch=1)
            other = make_trainer(datasets, config, SegmentationTrial(2, "seg-lr1e-4", 0.0003))
            with self.assertRaises(IncompatibleCheckpoint):
                SegmentationCheckpoints(trial_dir, staging, other.identity(TRIAL.id)).latest()
            checkpoint = trial_dir / latest.name / "checkpoint.pt"
            checkpoint.write_bytes(checkpoint.read_bytes()[:-1] + b"x")
            with self.assertRaisesRegex(CheckpointError, "No intact epoch"):
                SegmentationCheckpoints(trial_dir, staging, trainer.identity(TRIAL.id)).latest()


class RunnerTests(unittest.TestCase):
    """The real runner, with a tiny model, synthetic data and a fake CPU runtime instead of Colab."""

    def setUp(self):
        self.temporary = TemporaryDirectory()
        root = Path(self.temporary.name).resolve()
        (root / "project").mkdir()
        self.config = small_config(max_epochs=2, patience=5)
        self.datasets = synthetic_datasets(root / "data", self.config)
        self.runner = SemanticSegmentationExperiments(SOURCE, root / "project", root / "cache", root / "staging",
                                                      fingerprint("bundle"))
        self.runner.config = self.config
        patches = (patch("milestone2.segmentation_runner.UNetFactory", lambda enum, weight: tiny_factory),
                   patch.object(SemanticSegmentationExperiments, "pinned_weight", lambda self: None))
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        self.addCleanup(self.temporary.cleanup)

    def launch(self, **options):
        return Launch(**{"selected": ("seg-lr1e-4",), "drive_free_bytes": 10**13, **options})

    def run_trials(self, launch):
        return self.runner.execute(launch, prepared=(self.datasets, PROVENANCE), runtime=FAKE_RUNTIME)

    def snapshot(self):
        return {str(path.relative_to(self.runner.root)): path.read_bytes() for path in self.runner.root.rglob("*")
                if path.is_file() and "summaries" not in path.parts}

    def test_nothing_runs_without_authorization(self):
        self.assertEqual(self.run_trials(self.launch())["status"], "authorization_required")
        self.assertFalse(self.runner.root.exists())
        with self.assertRaises(ValueError):
            self.run_trials(self.launch(profile="fp32-b16", fallback_reason="test", authorize_actual_training=True))

    def test_complete_a_trial_seal_it_and_never_rerun_or_overwrite_it(self):
        outcome = self.run_trials(self.launch(authorize_actual_training=True))
        self.assertEqual((outcome["completed"], outcome["failed"]), (["seg-lr1e-4"], []))
        state = self.runner.statuses()["seg-lr1e-4"]
        self.assertEqual(state["status"], "completed")
        result = state["result"]
        self.assertEqual(set(path.name for path in Path(result["directory"]).iterdir()), RESULT_FILES | {"completion.json"})
        self.assertEqual((result["actual_test_tensors_loaded"], result["actual_test_metrics_computed"]), (0, 0))
        self.assertTrue(result["replay_confusion_matrix_matches"])
        self.assertEqual(result["parameter_counts"]["total"], 24_436_275)
        self.assertEqual(read_json(self.runner.root / "seg-lr1e-4/run.json")["execution_scope"],
                         {"train": True, "val": True, "test": False})
        with np.load(Path(result["directory"]) / "val_examples.npz") as examples:
            self.assertEqual(examples["images"].shape, (3, 32, 32, 3))
            self.assertEqual(list(examples["reasons"]), ["fixed position", "large border share", "large border share"])
        before = self.snapshot()
        again = self.run_trials(self.launch(authorize_actual_training=True))
        self.assertEqual(again["status"], "no_eligible_trials")
        self.assertEqual(self.runner.plan(self.launch(start_new=False, resume=True))["trials"], [])  # Skipped too.
        self.assertEqual(self.snapshot(), before)
        rows = trial_rows(self.runner.trials, self.runner.statuses(), PLAN_SHA256)
        self.assertEqual([row["status"] for row in rows], ["completed", "missing", "missing"])
        self.assertEqual(rows[0]["chosen"], "yes")
        chosen = chosen_setting(rows, self.config, PLAN_SHA256)
        self.assertEqual((chosen["choice"], chosen["trial_id"], chosen["test_mean_iou"]), ("provisional", "seg-lr1e-4", None))
        self.assertTrue(all(value is None for key, value in table_2_2(rows)[0].items() if key.startswith("TEST")))
        summary = self.runner.publish()
        self.assertEqual(set(verify_summary(summary)["files"]), {
            "segmentation_trials.csv", "table_2_2.csv", "chosen_setting.json", "chosen_per_class_iou.csv",
            "chosen_confusion_matrix.json", "training_curves.png", "chosen_per_class_iou.png",
            "chosen_confusion_matrix.png", "chosen_val_examples.png"})
        self.assertEqual(self.snapshot(), before)  # Publishing reads results only.

    def test_failures_are_recorded_and_count_as_trials(self):
        with patch.object(SegmentationTrainer, "fit", side_effect=FloatingPointError("synthetic instability")):
            outcome = self.run_trials(self.launch(authorize_actual_training=True, selected=("seg-lr1e-4", "seg-lr3e-4")))
        self.assertEqual((outcome["completed"], outcome["failed"]), ([], ["seg-lr1e-4", "seg-lr3e-4"]))
        rows = trial_rows(self.runner.trials, self.runner.statuses(), PLAN_SHA256)
        self.assertEqual([row["status"] for row in rows], ["failed", "failed", "missing"])
        self.assertEqual(rows[0]["error_text"], "synthetic instability")
        with self.assertRaisesRegex(ValueError, "failed"):  # A failed trial can only be resumed, not restarted.
            self.run_trials(self.launch(authorize_actual_training=True))
        outcome = self.run_trials(self.launch(authorize_actual_training=True, start_new=False, resume=True))
        self.assertEqual(outcome["completed"], ["seg-lr1e-4"])
        with patch.object(SegmentationTrainer, "fit", side_effect=OSError("Drive is full")):
            with self.assertRaisesRegex(OSError, "Drive is full"):  # Errors outside the trial stop the session.
                self.run_trials(self.launch(authorize_actual_training=True, selected=("seg-lr1e-3",)))
        self.assertFalse((self.runner.root / ".writer").exists())

    def test_writer_lease_and_run_identity_are_enforced(self):
        (self.runner.root / ".writer").mkdir(parents=True)
        with self.assertRaisesRegex(RuntimeError, "Writer lease exists"):
            self.run_trials(self.launch(authorize_actual_training=True))
        (self.runner.root / ".writer").rmdir()
        trial = self.runner.root / "seg-lr1e-4"
        trial.mkdir()
        (trial / "run.json").write_text('{"identity": {"different": true}}', encoding="utf-8")
        with self.assertRaisesRegex(IncompatibleCheckpoint, "Run identity differs"):
            self.run_trials(self.launch(authorize_actual_training=True, start_new=False, resume=True))
        state = self.runner.statuses()["seg-lr1e-4"]  # The mismatch is recorded and the trial shows as failed.
        self.assertEqual((state["status"], state["latest_recorded_failure"]["error_type"]),
                         ("failed", "IncompatibleCheckpoint"))

    def test_only_train_and_val_datasets_are_accepted(self):
        train, val = self.datasets
        with self.assertRaises(PermissionError):
            require_train_and_val((val, train))
        with self.assertRaises(PermissionError):
            require_train_and_val((train,))
        with self.assertRaises(PermissionError):
            SegmentationTrainer(self.config, TRIAL, tiny_factory, val, val, plan_sha256=PLAN_SHA256,
                                dataset_provenance=PROVENANCE, source_sha256=fingerprint("source"))

    def test_storage_plan_counts_every_remaining_epoch(self):
        _, trials = load_plan(SOURCE)
        statuses = {trial.id: {"status": "missing"} for trial in trials}
        plan = storage_plan(trials[:1], statuses, self.runner.root, 293_311_700, 97_821_500, 25)
        row = plan["trials"][0]
        self.assertEqual(row["remaining_epochs"], 25)
        self.assertEqual(row["additional_drive_bytes"], 26 * row["epoch_budget_bytes"] + 2 * row["final_budget_bytes"])
        with self.assertRaisesRegex(RuntimeError, "DRIVE_FREE_BYTES"):
            self.runner.execute(self.launch(authorize_actual_training=True, drive_free_bytes=1_000),
                                prepared=(self.datasets, PROVENANCE), runtime=FAKE_RUNTIME)


class FigureTests(unittest.TestCase):
    def test_every_figure_draws_from_synthetic_records(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        def row(number, iou):
            part = {"loss": 1 / number, "mean_iou": iou, "pixel_accuracy": 0.8 + iou / 10,
                    "per_class_iou": [iou, iou + 0.1, None if number == 1 else iou - 0.2]}
            return {"epoch": number, "train": dict(part), "validation": part}

        histories = {f"trial {i}": [row(n, 0.5 + n / 20 + i / 100) for n in range(1, 5)] for i in (1, 2, 3)}
        masks = np.random.default_rng(0).integers(0, 3, size=(2, 16, 16))
        images = np.random.default_rng(1).integers(0, 255, size=(2, 16, 16, 3), dtype=np.uint8)
        figures = [plot_training_curves(histories, {"trial 1": 2, "trial 2": 4, "trial 3": 1}),
                   plot_per_class_iou([0.9, 0.95, None], 0.925, "Synthetic per-class IoU"),
                   plot_examples(images, masks, (masks + 1) % 3, ["a", "b"], "Synthetic examples"),
                   plot_confusion([[90, 5, 5], [2, 96, 2], [20, 10, 70]], "Synthetic confusion matrix")]
        with TemporaryDirectory() as temporary:
            for index, figure in enumerate(figures):
                path = Path(temporary) / f"figure-{index}.png"
                figure.savefig(path)
                plt.close(figure)
                self.assertGreater(path.stat().st_size, 1000)

    def test_example_rows_are_chosen_from_the_ground_truth_only(self):
        per_image = [{"border_share": share} for share in (0.1, 0.5, 0.05, 0.3, 0.5)]
        config = {"examples": {"fixed_val_positions": [0, 3], "highest_border_share": 2}}
        self.assertEqual(example_positions(per_image, config),
                         [(0, "fixed position"), (3, "fixed position"), (1, "large border share"),
                          (4, "large border share")])


if __name__ == "__main__":
    unittest.main()

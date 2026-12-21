"""Tiny synthetic Mask R-CNN runs on the CPU: resume, no overwrite, failures, run identity, results and figures."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from milestone2.experiment_protocol import Launch
from milestone2.files import read_json
from milestone2.instance_config import PLAN_SHA256, InstanceTrial, load_plan
from milestone2.instance_figures import (plot_ap_bars, plot_ap_per_threshold, plot_instance_examples,
                                         plot_pet_iou_comparison, plot_training_curves)
from milestone2.instance_results import (FIGURES, RESULT_FILES, chosen_setting, example_positions, load_examples,
                                         table_2_3, trial_rows, verify_summary)
from milestone2.instance_runner import InstanceSegmentationExperiments, require_train_and_val, storage_plan
from milestone2.instance_training import InstanceCheckpoints, InstanceTrainer, evaluate, train_epoch, validation_loss
from milestone2.training_checkpoints import CheckpointError, IncompatibleCheckpoint
from milestone2.training_config import fingerprint

from instance_synthetic import SOURCE, rectangle, small_config, synthetic_datasets, tiny_maskrcnn


TRIAL = InstanceTrial(1, "maskrcnn-lr2p5e-3", 0.01)
PROVENANCE = {"kind": "synthetic", "dataset_sha256": fingerprint("synthetic instance data")}
FAKE_RUNTIME = {"device": "cpu", "fp16": {"status": "PASS"}, "note": "synthetic CPU test runtime"}


def setUpModule():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    unittest.addModuleCleanup(torch.set_num_threads, threads)


def make_trainer(datasets, config, trial=TRIAL):
    return InstanceTrainer(config, trial, tiny_maskrcnn, *datasets, plan_sha256=PLAN_SHA256,
                           dataset_provenance=PROVENANCE, source_sha256=fingerprint("source"))


def curve(generation):
    return [(row["train"]["loss"], row["validation"]["val_loss"], row["validation"]["mask_ap"])
            for row in generation.history["epochs"]]


class TrainingLoopTests(unittest.TestCase):
    def test_one_epoch_reports_every_quantity_and_learns(self):
        with TemporaryDirectory() as temporary:
            config = small_config()
            datasets = synthetic_datasets(temporary, config)
            trainer = make_trainer(datasets, config)
            before = validation_loss(trainer.model, trainer.val_loader, trainer.device, "fp32")
            for number in (1, 2):
                train = train_epoch(trainer.model, trainer.train_loader, trainer.optimizer, None, trainer.device,
                                    "fp32", base_lr=TRIAL.learning_rate, epoch=number, schedule=config["schedule"])
            after = validation_loss(trainer.model, trainer.val_loader, trainer.device, "fp32")
            self.assertEqual(train["samples"], 6)
            self.assertEqual((train["attempted_steps"], train["successful_steps"], train["amp_skipped_steps"]), (3, 3, 0))
            self.assertLess(after["loss"], before["loss"])
            self.assertEqual(set(after), {"loss", "loss_classifier", "loss_box_reg", "loss_mask", "loss_objectness",
                                          "loss_rpn_box_reg"})
            result = evaluate(trainer.model, trainer.val_loader, trainer.device, "fp32", keep_predictions=True)
            for key in ("box_ap", "box_ap50", "mask_ap", "mask_ap50"):
                self.assertTrue(0.0 <= result[key] <= 1.0)
            self.assertEqual(result["samples"], 3)
            self.assertEqual([row["image_id"] for row in result["per_image"]], ["val_pet_0", "val_pet_1", "val_pet_2"])
            self.assertEqual(len(result["coco_detections"]), result["detections"])
            self.assertGreater(result["inference_seconds"], 0)
            with self.assertRaises(PermissionError):  # The loops refuse the wrong split.
                evaluate(trainer.model, trainer.train_loader, trainer.device, "fp32")
            with self.assertRaises(PermissionError):
                validation_loss(trainer.model, trainer.train_loader, trainer.device, "fp32")
            with self.assertRaises(PermissionError):
                train_epoch(trainer.model, trainer.val_loader, trainer.optimizer, None, trainer.device, "fp32",
                            base_lr=0.01, epoch=1, schedule=config["schedule"])

    def test_the_val_loss_changes_neither_the_weights_nor_the_random_state(self):
        with TemporaryDirectory() as temporary:
            config = small_config()
            trainer = make_trainer(synthetic_datasets(temporary, config), config)
            weights = {key: value.clone() for key, value in trainer.model.state_dict().items()}
            random_state = torch.get_rng_state()
            first = validation_loss(trainer.model, trainer.val_loader, trainer.device, "fp32")
            self.assertTrue(torch.equal(torch.get_rng_state(), random_state))
            self.assertTrue(all(torch.equal(weights[key], value) for key, value in trainer.model.state_dict().items()))
            self.assertEqual(validation_loss(trainer.model, trainer.val_loader, trainer.device, "fp32"), first)

    def test_resume_gives_the_same_history_as_an_uninterrupted_run(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = small_config(max_epochs=3, patience=5)
            datasets = synthetic_datasets(root / "data", config)
            staging = (root / "staging").resolve()
            trainer = make_trainer(datasets, config)
            straight = trainer.fit(InstanceCheckpoints((root / "straight").resolve() / TRIAL.id, staging,
                                                       trainer.identity(TRIAL.id)))
            trial_dir = (root / "resumed").resolve() / TRIAL.id
            first = make_trainer(datasets, config)
            store = InstanceCheckpoints(trial_dir, staging, first.identity(TRIAL.id))
            self.assertEqual(first.fit(store, through_epoch=1).epoch, 1)
            with self.assertRaisesRegex(CheckpointError, "Use resume"):
                make_trainer(datasets, config).fit(store)  # Saved epochs are never trained over.
            resumed = make_trainer(datasets, config).fit(store, resume=True)
            self.assertEqual(resumed.epoch, 3)
            self.assertEqual(curve(resumed), curve(straight))
            self.assertEqual(resumed.history["selection"]["stop_reason"], "max_epochs")
            folders = sorted(path.name for path in trial_dir.iterdir())
            self.assertEqual(len(folders), 3)
            again = make_trainer(datasets, config).fit(store, resume=True)  # A finished trial trains no further epoch.
            self.assertEqual(again.name, resumed.name)
            self.assertEqual(sorted(path.name for path in trial_dir.iterdir()), folders)
            best = store.best(resumed)
            self.assertEqual(best.epoch, resumed.history["selection"]["best"]["epoch"])
            self.assertEqual(set(store.load(best)), {"model", "optimizer", "scaler", "rng", "log", "completed_epoch"})

    def test_a_changed_checkpoint_or_identity_is_detected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = small_config(max_epochs=2)
            datasets = synthetic_datasets(root / "data", config)
            trainer = make_trainer(datasets, config)
            trial_dir, staging = (root / "runs").resolve() / TRIAL.id, (root / "staging").resolve()
            latest = trainer.fit(InstanceCheckpoints(trial_dir, staging, trainer.identity(TRIAL.id)), through_epoch=1)
            other = make_trainer(datasets, config, InstanceTrial(2, TRIAL.id, 0.005))
            with self.assertRaises(IncompatibleCheckpoint):
                InstanceCheckpoints(trial_dir, staging, other.identity(TRIAL.id)).latest()
            checkpoint = trial_dir / latest.name / "checkpoint.pt"
            checkpoint.write_bytes(checkpoint.read_bytes()[:-1] + b"x")
            with self.assertRaisesRegex(CheckpointError, "No intact epoch"):
                InstanceCheckpoints(trial_dir, staging, trainer.identity(TRIAL.id)).latest()


class RunnerTests(unittest.TestCase):
    """The real runner, with a tiny model, synthetic data and a fake CPU runtime instead of Colab."""

    def setUp(self):
        self.temporary = TemporaryDirectory()
        root = Path(self.temporary.name).resolve()
        (root / "project").mkdir()
        self.config = small_config(max_epochs=2, patience=5)
        self.datasets = synthetic_datasets(root / "data", self.config)
        self.runner = InstanceSegmentationExperiments(SOURCE, root / "project", root / "cache", root / "staging",
                                                      fingerprint("bundle"))
        self.runner.config = self.config
        patches = (patch("milestone2.instance_runner.factory_from_config", lambda config, enum, weight: tiny_maskrcnn),
                   patch.object(InstanceSegmentationExperiments, "pinned_weight", lambda self: None))
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        self.addCleanup(self.temporary.cleanup)

    def launch(self, **options):
        return Launch(**{"selected": ("maskrcnn-lr2p5e-3",), "drive_free_bytes": 10**13, **options})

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
        self.assertEqual((outcome["completed"], outcome["failed"]), (["maskrcnn-lr2p5e-3"], []))
        state = self.runner.statuses()["maskrcnn-lr2p5e-3"]
        self.assertEqual(state["status"], "completed")
        result = state["result"]
        self.assertEqual({path.name for path in Path(result["directory"]).iterdir()}, RESULT_FILES | {"completion.json"})
        self.assertEqual((result["actual_test_tensors_loaded"], result["actual_test_metrics_computed"]), (0, 0))
        self.assertEqual(result["replay_ap_max_abs_difference"], 0.0)
        self.assertEqual(result["parameter_counts"]["total"], 43_922_395)
        self.assertEqual(read_json(self.runner.root / "maskrcnn-lr2p5e-3/run.json")["execution_scope"],
                         {"train": True, "val": True, "test": False})
        examples, threshold = load_examples(Path(result["directory"]) / "val_examples.npz")
        self.assertEqual(([example["caption"].split(" (")[1] for example in examples], threshold),
                         (["fixed position)", "small pet)"], 0.5))
        self.assertEqual(examples[0]["image"].shape, (40, 48, 3))
        before = self.snapshot()
        again = self.run_trials(self.launch(authorize_actual_training=True))
        self.assertEqual(again["status"], "no_eligible_trials")
        self.assertEqual(self.runner.plan(self.launch(start_new=False, resume=True))["trials"], [])  # Skipped too.
        self.assertEqual(self.snapshot(), before)
        rows = trial_rows(self.runner.trials, self.runner.statuses(), PLAN_SHA256)
        self.assertEqual([row["status"] for row in rows], ["completed", "missing", "missing"])
        self.assertEqual(rows[0]["chosen"], "yes")
        chosen = chosen_setting(rows, self.config, PLAN_SHA256)
        self.assertEqual((chosen["choice"], chosen["trial_id"], chosen["test_mask_ap"]),
                         ("provisional", "maskrcnn-lr2p5e-3", None))
        self.assertTrue(all(value is None for key, value in table_2_3(rows)[0].items() if key.startswith("TEST")))
        summary = self.runner.publish()
        self.assertEqual(set(verify_summary(summary)["files"]), {
            "instance_trials.csv", "table_2_3.csv", "chosen_setting.json", "chosen_coco_metrics.json", *FIGURES})
        self.assertEqual(self.snapshot(), before)  # Publishing reads results only.

    def test_failures_are_recorded_and_count_as_trials(self):
        with patch.object(InstanceTrainer, "fit", side_effect=FloatingPointError("synthetic instability")):
            outcome = self.run_trials(self.launch(authorize_actual_training=True,
                                                  selected=("maskrcnn-lr2p5e-3", "maskrcnn-lr5e-3")))
        self.assertEqual((outcome["completed"], outcome["failed"]), ([], ["maskrcnn-lr2p5e-3", "maskrcnn-lr5e-3"]))
        rows = trial_rows(self.runner.trials, self.runner.statuses(), PLAN_SHA256)
        self.assertEqual([row["status"] for row in rows], ["failed", "failed", "missing"])
        self.assertEqual(rows[0]["error_text"], "synthetic instability")
        with self.assertRaisesRegex(ValueError, "failed"):  # A failed trial can only be resumed, not restarted.
            self.run_trials(self.launch(authorize_actual_training=True))
        outcome = self.run_trials(self.launch(authorize_actual_training=True, start_new=False, resume=True))
        self.assertEqual(outcome["completed"], ["maskrcnn-lr2p5e-3"])
        with patch.object(InstanceTrainer, "fit", side_effect=OSError("Drive is full")):
            with self.assertRaisesRegex(OSError, "Drive is full"):  # Errors outside the trial stop the session.
                self.run_trials(self.launch(authorize_actual_training=True, selected=("maskrcnn-lr1e-2",)))
        self.assertFalse((self.runner.root / ".writer").exists())

    def test_writer_lease_and_run_identity_are_enforced(self):
        (self.runner.root / ".writer").mkdir(parents=True)
        with self.assertRaisesRegex(RuntimeError, "Writer lease exists"):
            self.run_trials(self.launch(authorize_actual_training=True))
        (self.runner.root / ".writer").rmdir()
        trial = self.runner.root / "maskrcnn-lr2p5e-3"
        trial.mkdir()
        (trial / "run.json").write_text('{"identity": {"different": true}}', encoding="utf-8")
        with self.assertRaisesRegex(IncompatibleCheckpoint, "Run identity differs"):
            self.run_trials(self.launch(authorize_actual_training=True, start_new=False, resume=True))
        state = self.runner.statuses()["maskrcnn-lr2p5e-3"]  # The mismatch is recorded and the trial shows as failed.
        self.assertEqual((state["status"], state["latest_recorded_failure"]["error_type"]),
                         ("failed", "IncompatibleCheckpoint"))

    def test_only_train_and_val_datasets_are_accepted(self):
        train, val = self.datasets
        with self.assertRaises(PermissionError):
            require_train_and_val((val, train))
        with self.assertRaises(PermissionError):
            require_train_and_val((train,))
        with self.assertRaises(PermissionError):
            InstanceTrainer(self.config, TRIAL, tiny_maskrcnn, val, val, plan_sha256=PLAN_SHA256,
                            dataset_provenance=PROVENANCE, source_sha256=fingerprint("source"))

    def test_storage_plan_counts_every_remaining_epoch(self):
        _, trials = load_plan(SOURCE)
        statuses = {trial.id: {"status": "missing"} for trial in trials}
        plan = storage_plan(trials[:1], statuses, self.runner.root, 351_804_120, 176_114_540, 10)
        row = plan["trials"][0]
        self.assertEqual(row["remaining_epochs"], 10)
        self.assertEqual(row["additional_drive_bytes"], 11 * row["epoch_budget_bytes"] + 2 * row["final_budget_bytes"])
        with self.assertRaisesRegex(RuntimeError, "DRIVE_FREE_BYTES"):
            self.runner.execute(self.launch(authorize_actual_training=True, drive_free_bytes=1_000),
                                prepared=(self.datasets, PROVENANCE), runtime=FAKE_RUNTIME)
        space = self.runner.drive_space_estimate()
        epochs = self.config["training"]["max_epochs"]  # The small test configuration (10 in the registered one).
        self.assertEqual(space["all_trials_maximum_bytes"],
                         3 * (epochs * space["epoch_checkpoint_bytes"] + space["final_result_bytes"]))


class FigureTests(unittest.TestCase):
    def test_every_figure_draws_from_synthetic_records(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        def row(number, ap):
            losses = {"loss": 2 / number, "loss_mask": 0.5 / number}
            validation = {"val_loss": 2.2 / number, "val_loss_mask": 0.6 / number, "mask_ap": ap, "box_ap": ap + 0.05,
                          "mask_ap50": ap + 0.2, "box_ap50": ap + 0.25}
            return {"epoch": number, "train": losses, "validation": validation}

        histories = {f"trial {i}": [row(n, 0.4 + n / 20 + i / 100) for n in range(1, 5)] for i in (1, 2, 3)}
        bars = [{"label": f"trial {i}", "box_ap50": 0.9, "box_ap": 0.7 + i / 100, "mask_ap50": 0.88,
                 "mask_ap": 0.66} for i in (1, 2, 3)]
        thresholds = {f"{0.5 + 0.05 * i:.2f}": 1 - i / 10 for i in range(10)}
        image = np.random.default_rng(0).integers(0, 255, size=(30, 40, 3), dtype=np.uint8)
        truth = rectangle(30, 40, (5, 25), (8, 30))
        example = {"caption": "VAL synthetic", "image": image, "true_mask": truth, "true_box": [8, 5, 30, 25],
                   "masks": np.stack([rectangle(30, 40, (6, 24), (9, 29))]), "boxes": np.array([[9, 6, 29, 24]]),
                   "scores": np.array([0.93])}
        empty = {**example, "masks": np.zeros((0, 30, 40)), "boxes": np.zeros((0, 4)), "scores": np.zeros(0)}
        figures = [plot_training_curves(histories, {"trial 1": 2, "trial 2": 4, "trial 3": 1}),
                   plot_ap_bars(bars, "trial 2"), plot_ap_per_threshold(thresholds, thresholds, "Synthetic AP"),
                   plot_instance_examples([example, empty], "Synthetic examples"),
                   plot_pet_iou_comparison([image], [truth], [rectangle(30, 40, (5, 20), (8, 30))],
                                           [example["masks"][0]], ["synthetic"], "Synthetic comparison")]
        with TemporaryDirectory() as temporary:
            for index, figure in enumerate(figures):
                path = Path(temporary) / f"figure-{index}.png"
                figure.savefig(path)
                plt.close(figure)
                self.assertGreater(path.stat().st_size, 1000)

    def test_example_rows_are_chosen_from_the_ground_truth_only(self):
        per_image = [{"pet_share": share} for share in (0.3, 0.05, 0.5, 0.2, 0.05)]
        config = {"examples": {"fixed_val_positions": [0, 3], "smallest_pet_share": 2}}
        self.assertEqual(example_positions(per_image, config),
                         [(0, "fixed position"), (3, "fixed position"), (1, "small pet"), (4, "small pet")])


if __name__ == "__main__":
    unittest.main()

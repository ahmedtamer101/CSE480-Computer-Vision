"""Synthetic coverage for trial dispatch, compact checkpoints and result publication."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from milestone2 import classification_experiments
from milestone2.classification_experiments import ClassificationExperiments, _choose, _resume_point, _status, make_datasets
from milestone2.experiment_protocol import Launch, MANIFEST, check_storage, load_trials, storage_estimate, verified_prior
from milestone2.experiment_results import baseline, comparison, finish_trial, prediction_rows
from milestone2.experiment_storage import (ExperimentCheckpoints, FINAL_FILES, FrozenState, NumericalInstability,
                                           read_completed, seal_final, writer)
from milestone2.files import write_json
from milestone2.training_checkpoints import CheckpointError, IncompatibleCheckpoint
from milestone2.training_config import fingerprint
from milestone2.training_synthetic import ToyDataset, toy_config, toy_trainer


SOURCE = Path(__file__).resolve().parents[2]


class RuntimeReportTests(unittest.TestCase):
    def test_runtime_report_probes_fp16_with_gradient_scaling(self):
        cuda = {"status": "PASS", "selected_device": "cuda:0"}
        driver = {"status": "PASS"}
        fp32 = {"finite": True}
        fp16 = {"unscaled_gradient": True, "synthetic_update": True}
        with (patch.object(classification_experiments, "cuda_report", autospec=True, return_value=cuda) as detect,
              patch.object(classification_experiments, "driver_report", autospec=True, return_value=driver) as inspect_driver,
              patch.object(classification_experiments, "float32_cuda", autospec=True, return_value=fp32) as check_fp32,
              patch.object(classification_experiments, "mixed_precision", autospec=True, return_value=fp16) as check_fp16):
            report = classification_experiments.runtime_report()
        detect.assert_called_once_with(torch)
        inspect_driver.assert_called_once_with()
        check_fp32.assert_called_once_with(torch, "cuda:0")
        check_fp16.assert_called_once_with(torch, "cuda:0", torch.float16, scale_gradients=True)
        self.assertEqual(report, {"cuda": cuda, "device": "cuda:0", "driver": driver,
                                  "fp32": {"status": "PASS", **fp32}, "fp16": {"status": "PASS", **fp16}})


class ToyImages(ToyDataset):
    class_names = tuple(f"Class {index}" for index in range(37))

    def __getitem__(self, index):
        data, label = super().__getitem__(index)
        return data.repeat(12).reshape(3, 4, 4) / 2, label


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.workspace = TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.root = Path(self.workspace.name).resolve() / "persistent"
        self.root.mkdir()
        self.staging = self.root.parent / "staging"
        self.trials = load_trials(SOURCE)
        self.first = self.trials[0]

    def trainer(self, *, experiment=None, config=None):
        def model():
            return nn.Sequential(nn.Flatten(), nn.Linear(48, 8).requires_grad_(False), nn.ReLU(),
                                 nn.Dropout(0.2), nn.Linear(8, 37))

        trainer = toy_trainer(config or toy_config(), fingerprint("experiment-source"), model_factory=model)
        from milestone2.training_engine import make_engine_loader
        trainer.train_loader = make_engine_loader(ToyImages("train"), "train", trainer.config)
        trainer.val_loader = make_engine_loader(ToyImages("val"), "val", trainer.config)
        frozen = FrozenState(trainer.model)
        trainer.context["protocol"] = frozen.identity
        store = ExperimentCheckpoints(self.root / (experiment or self.first.id), self.staging, trainer, frozen,
                                      progress=lambda *_: None, epoch_budget=8_000_000)
        return trainer, store

    def test_manifest_validates_exact_order_and_six_distinct_identities(self):
        self.assertEqual(len({trial.id for trial in self.trials}), 6)
        self.assertEqual(len({(trial.architecture, trial.learning_rate) for trial in self.trials}), 6)
        path = self.root / MANIFEST
        path.parent.mkdir(parents=True)
        original = json.loads((SOURCE / MANIFEST).read_text(encoding="utf-8"))
        for rows in (list(reversed(original["trials"])), original["trials"][:-1], original["trials"][:1] * 6):
            path.write_text(json.dumps({"schema": 1, "trials": rows}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_trials(self.root)

    def test_selection_and_states(self):
        statuses = {trial.id: {"status": "missing"} for trial in self.trials}
        statuses[self.first.id] = {"status": "completed"}
        statuses[self.trials[1].id] = {"status": "incomplete"}
        statuses[self.trials[2].id] = {"status": "blocked"}
        self.assertEqual(_choose(self.trials, statuses, Launch()), [])
        self.assertEqual(_choose(self.trials, statuses, Launch(all_remaining=True)), list(self.trials[3:]))
        selection = (self.trials[1].id, self.trials[2].id)
        with self.assertRaises(ValueError):
            _choose(self.trials, statuses, Launch(selected=selection))
        self.assertEqual(_choose(self.trials, statuses, Launch(selected=selection, start_new=False, resume=True)),
                         list(self.trials[1:3]))
        self.assertEqual(_status(self.root / self.first.id)["status"], "missing")
        (self.root / self.first.id).mkdir()
        self.assertEqual(_status(self.root / self.first.id)["status"], "incomplete")

    def test_authorization_defaults_to_false_without_side_effects(self):
        experiment = ClassificationExperiments.__new__(ClassificationExperiments)
        experiment.trials = self.trials
        with patch.object(experiment, "statuses", side_effect=AssertionError("side effect")):
            self.assertEqual(experiment.execute()["status"], "authorization_required")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_invalid_controls_and_fallback(self):
        for launch in (Launch(selected=(self.first.id, self.first.id)), Launch(resume=True),
                       Launch(profile="fp32-b16"), Launch(all_remaining=True, profile="fp16-b8", fallback_reason="OOM")):
            with self.assertRaises(ValueError):
                launch.validate(self.trials)
        Launch(profile="fp32-b16", fallback_reason="Current-runtime AMP probe failed").validate(self.trials)

    def test_storage_preflight_and_compact_savings(self):
        reports = verified_prior(SOURCE)
        plan = storage_estimate([(trial, 0, False) for trial in self.trials], reports)
        self.assertEqual([row["compact_tensor_bytes_per_epoch"] for row in plan["trials"]][::2],
                         [180699620, 85414396, 14289996])
        self.assertGreater(plan["additional_drive_bytes"], 9_000_000_000)
        self.assertLess(plan["additional_drive_bytes"], 19_000_000_000)
        for claimed in (None, True, plan["additional_drive_bytes"] - 1):
            with self.assertRaisesRegex(RuntimeError, "Drive"):
                check_storage(plan, claimed, self.staging)
        with patch("milestone2.experiment_protocol.disk_usage", return_value=SimpleNamespace(free=1)):
            with self.assertRaisesRegex(RuntimeError, "staging"):
                check_storage(plan, plan["additional_drive_bytes"], self.staging)
        with patch("milestone2.experiment_protocol.disk_usage", return_value=SimpleNamespace(free=2**33)):
            self.assertEqual(check_storage(plan, plan["additional_drive_bytes"], self.staging)["trials"], plan["trials"])
        self.assertFalse(self.staging.exists())

    def test_new_trials_instantiate_fresh_weights(self):
        first, first_store = self.trainer()
        initial = {key: value.clone() for key, value in first.model.state_dict().items()}
        first.fit(first_store, through_epoch=1)
        second, _ = self.trainer(experiment=self.trials[1].id)
        for key, value in second.model.state_dict().items():
            torch.testing.assert_close(initial[key], value, rtol=0, atol=0)
        self.assertFalse(torch.equal(first.model[-1].weight, second.model[-1].weight))

    def test_exact_resume_matches_uninterrupted_optimization(self):
        trainer, store = self.trainer()
        first = trainer.fit(store, through_epoch=1)
        raw = torch.load(store.root / first.name / "checkpoint.pt", weights_only=True)
        self.assertNotIn("1.weight", raw["model"])
        self.assertIn("1.weight", store.load(first)["model"])
        resumed, resumed_store = self.trainer()
        with self.assertRaisesRegex(CheckpointError, "explicit resume"):
            resumed.fit(resumed_store)
        resumed, resumed_store = self.trainer()
        latest = resumed.fit(resumed_store, resume=True)
        control, control_store = self.trainer(experiment="control")
        control_head = control.fit(control_store)
        for actual, expected in zip(resumed.model.state_dict().values(), control.model.state_dict().values()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual, expected in zip(latest.history["epochs"], control_head.history["epochs"]):
            self.assertEqual(actual["train"]["sample_order_sha256"], expected["train"]["sample_order_sha256"])
            self.assertEqual(actual["validation"]["predictions"], expected["validation"]["predictions"])
            self.assertEqual(actual["learning_rate_next"], expected["learning_rate_next"])

    def test_resume_preflight_uses_verified_head_and_terminal_state(self):
        trainer, store = self.trainer(config=toy_config(max_epochs=2))
        write_json(store.root / "run.json", {"identity": store.identity})
        head = trainer.fit(store)
        self.assertEqual(_resume_point(store.root), (2, True))
        (store.root / head.name / "checkpoint.pt").write_bytes(b"synthetic partial copy")
        self.assertEqual(_resume_point(store.root), (1, False))

    def test_incompatible_resume_is_rejected(self):
        original, store = self.trainer()
        original.fit(store, through_epoch=1)
        different, different_store = self.trainer(config=toy_config(learning_rate=0.0003))
        with self.assertRaises(IncompatibleCheckpoint):
            different.fit(different_store, resume=True)

    def test_append_only_interrupted_write_and_best_preservation(self):
        original, store = self.trainer()
        first = original.fit(store, through_epoch=1)
        resumed, resumed_store = self.trainer()
        from milestone2.training_checkpoints import copy_new

        def interrupted(source, target):
            if target.name == "completion.json":
                raise OSError("synthetic interrupted commit")
            copy_new(source, target)

        with patch("milestone2.training_checkpoints.copy_new", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "interrupted"):
                resumed.fit(resumed_store, resume=True)
        self.assertEqual(store.latest().reference(), first.reference())
        self.assertEqual(len(list(store.root.glob("epoch-*"))), 2)
        resumed, resumed_store = self.trainer()
        latest = resumed.fit(resumed_store, resume=True)
        self.assertTrue((store.root / first.name / "checkpoint.pt").is_file())
        best = resumed.restore_best(resumed_store, latest)
        self.assertEqual(best.epoch, latest.history["selection"]["best"]["epoch"])
        self.assertTrue((store.root / best.name / "checkpoint.pt").is_file())
        (store.root / latest.name / "checkpoint.pt").write_bytes(b"synthetic corruption")
        recovery = resumed_store.latest()
        self.assertEqual(recovery.epoch, latest.epoch - 1)
        self.assertIsNotNone(resumed_store.best(recovery))

    def test_mutated_frozen_parameter_blocks_commit(self):
        trainer, store = self.trainer()
        with torch.no_grad():
            trainer.model[1].weight.zero_()
        with self.assertRaisesRegex(CheckpointError, "Frozen tensor changed"):
            trainer.fit(store, through_epoch=1)
        self.assertIsNone(store.latest())

    def test_all_skipped_or_persistent_overflow_blocks_commit(self):
        trainer, store = self.trainer()
        no_steps = {"attempted_steps": 3, "successful_steps": 0, "amp_skipped_steps": 3}
        skipped = {"attempted_steps": 3, "successful_steps": 2, "amp_skipped_steps": 1}
        for history in ([{"epoch": 1, "train": no_steps}], [{"epoch": i, "train": skipped} for i in (1, 2)]):
            with self.assertRaises(NumericalInstability) as failure:
                store.commit({}, history, None)
            self.assertEqual(failure.exception.counters, history[-1]["train"])
        self.assertIsNone(store.latest())

    def test_writer_lease_blocks_concurrent_writes(self):
        with writer(self.root):
            with self.assertRaisesRegex(RuntimeError, "Writer lease"):
                with writer(self.root):
                    self.fail("Second writer acquired the lease")
        self.assertFalse((self.root / ".writer").exists())

    def test_test_isolation_before_loading_images(self):
        with patch("milestone2.classification_experiments.OxfordPetClassificationDataset") as constructor:
            make_datasets(object(), {})
        self.assertEqual([call.args[1] for call in constructor.call_args_list], ["train", "val"])
        test = SimpleNamespace(split="test")
        with self.assertRaises(PermissionError):
            prediction_rows(test, [])

    def test_premature_sealing_does_not_publish_completion(self):
        directory = self.root / "result-incomplete"
        directory.mkdir()
        write_json(directory / "result.json", {})
        with self.assertRaises(ValueError):
            seal_final(directory, {})
        self.assertFalse((directory / "completion.json").exists())

    def test_completion_and_real_figures_on_bounded_synthetic_trajectory(self):
        trainer, store = self.trainer(config=toy_config(max_epochs=2))
        latest = trainer.fit(store)
        dataset = trainer.val_loader.dataset.dataset
        counts = {"parameter_bytes": 128, "buffer_bytes": 0, "total": 20, "trainable": 10}
        preprocessing = {"mean": [0, 0, 0], "std": [1, 1, 1]}
        finished = finish_trial(self.first, trainer, store, latest, dataset, preprocessing, counts, 8_000_000)
        folder = Path(finished["directory"])
        self.assertEqual({path.name for path in folder.iterdir()}, FINAL_FILES | {"completion.json"})
        for path in folder.glob("*.png"):
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(read_completed(store.root), finished)
        seal_before = (folder / "completion.json").read_bytes()
        with self.assertRaises(FileExistsError):
            seal_final(folder, {})
        self.assertEqual((folder / "completion.json").read_bytes(), seal_before)
        self.assertEqual(_status(store.root)["status"], "completed")
        self.assertEqual(finished["actual_test_tensors_loaded"], 0)
        self.assertEqual(finished["best_checkpoint_replay_prediction_changes"], 0)
        self.assertEqual(len(torch.load(folder / "best_model_state.pt", weights_only=True)), len(trainer.model.state_dict()))
        (folder / "val_predictions.csv").write_bytes(b"synthetic corruption")
        with self.assertRaisesRegex(ValueError, "inventory"):
            read_completed(store.root)

    def test_aggregation_ranks_only_completed_trials_by_val_and_stable_order(self):
        statuses = {trial.id: {"status": "missing"} for trial in self.trials}
        statuses[self.trials[-1].id] = {"status": "incomplete"}
        reference = baseline(SOURCE)
        self.assertIsNone(comparison(self.trials, statuses, reference)["best_trial"])
        for trial, (accuracy, f1) in zip(self.trials, ((0.82, 0.83), (0.82, 0.84), (0.82, 0.84), (0.80, 0.95))):
            statuses[trial.id] = {"status": "completed", "result": {
                "trial_id": trial.id, "architecture": trial.architecture, "learning_rate": trial.learning_rate,
                "val_accuracy": accuracy, "val_macro_f1": f1, "parameter_counts": {"total": 3, "trainable": 2},
                **dict.fromkeys(("best_epoch", "epochs_completed", "stop_reason", "training_seconds",
                                "validation_forward_seconds_per_image", "validation_pipeline_seconds_per_image",
                                "model_weights_bytes", "best_checkpoint_bytes", "peak_allocated_bytes",
                                "peak_reserved_bytes", "training_precision", "completion_sha256"), None),
            }}
        summary = comparison(self.trials, statuses, reference)
        self.assertEqual([row["trial_id"] for row in summary["rows"]],
                         [self.trials[i].id for i in (1, 2, 0, 3)] + ["milestone1-vit-knn"])
        self.assertEqual(summary["best_trial"], self.trials[1].id)
        self.assertEqual(summary["trial_status"][self.trials[-1].id], "incomplete")


if __name__ == "__main__":
    unittest.main()

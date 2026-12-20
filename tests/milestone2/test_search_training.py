"""Model, loss, accumulation, resume and TEST protection of the random search, on synthetic data only."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from milestone2.classification_provenance import VerifiedClassificationData
from milestone2.classification_search import SearchTrial
from milestone2.experiment_protocol import AMP, Launch, verified_prior
from milestone2.experiment_storage import ExperimentCheckpoints, FrozenState
from milestone2.files import read_json
from milestone2.model_inspection import parameter_counts
from milestone2.search_results import verify_summary
from milestone2.search_runner import INITIAL_RESULTS, HyperparameterSearch, require_train_and_val, search_storage
from milestone2.search_training import (TOTAL_PARAMETERS, TRAINABLE_PARAMETERS, SearchTrainer, SmoothedCrossEntropy,
                                        build_search_model, train_epoch_smoothed)
from milestone2.training_checkpoints import IncompatibleCheckpoint
from milestone2.training_config import TrainingConfig, fingerprint
from milestone2.training_engine import ClassificationTrainer, make_engine_loader
from milestone2.training_synthetic import ToyDataset, toy_config

from test_classification_search import synthetic_initial


SOURCE = Path(__file__).resolve().parents[2]
BASE_TRIAL = SearchTrial(1, 0.0001, 0.0001, 16, 0.2, 1, 0.0)  # The settings of the best initial trial.


def setUpModule():
    """Use one CPU thread during these tests, then restore the previous value."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    unittest.addModuleCleanup(torch.set_num_threads, threads)


class ToyImages(ToyDataset):
    """Tiny 3 x 4 x 4 images with 37 class names."""

    class_names = tuple(f"Class {index}" for index in range(37))

    def __getitem__(self, index):
        data, label = super().__getitem__(index)
        return data.repeat(12).reshape(3, 4, 4) / 2, label


def toy_model():
    model = nn.Sequential(nn.Flatten(), nn.Linear(48, 8).requires_grad_(False), nn.ReLU(), nn.Dropout(0.2),
                          nn.Linear(8, 37))
    model.head_path, model.provenance = "4", {"architecture": "toy"}
    return model


def toy_options():
    return {"architecture_id": "search-toy", "source_sha256": fingerprint("source"),
            "preprocessing_sha256": fingerprint("preprocessing"),
            "dataset_provenance": {"kind": "synthetic", "dataset_sha256": fingerprint("toy")}}


def toy_search_trainer(smoothing=0.1, datasets=None, **settings):
    datasets = datasets or (ToyImages("train"), ToyImages("val"))
    return SearchTrainer(toy_config(**settings), toy_model, *datasets, label_smoothing=smoothing, **toy_options())


class ModelTests(unittest.TestCase):
    def test_depths_change_only_the_trainable_parameter_count(self):
        self.assertEqual(TRAINABLE_PARAMETERS[1], 7_117_861)
        self.assertEqual(TOTAL_PARAMETERS, 85_827_109)
        inspection = verified_prior(SOURCE)["vit_b_16"]["inspection"]
        counts = []
        for depth in (1, 2, 4):
            model = build_search_model(replace(BASE_TRIAL, unfrozen_blocks=depth, dropout=0.5), inspection=inspection)
            count = parameter_counts(model)
            self.assertEqual(count["total"], 85_827_109)
            counts.append(count["trainable"])
            blocks = {name.split("encoder_layer_")[1].split(".")[0] for name, value in model.named_parameters()
                      if value.requires_grad and "encoder_layer_" in name}
            self.assertEqual(blocks, {str(index) for index in range(12 - depth, 12)})
            self.assertEqual(model.backbone.heads[0].p, 0.5)
        self.assertEqual(counts[0], 7_117_861)
        self.assertLess(counts[0], counts[1])
        self.assertLess(counts[1], counts[2])

    def test_base_settings_reproduce_the_initial_architecture(self):
        inspection = verified_prior(SOURCE)["vit_b_16"]["inspection"]
        model = build_search_model(BASE_TRIAL, inspection=inspection)
        for key in ("module_layout_sha256", "parameter_layout_sha256"):
            self.assertEqual(model.provenance[key], inspection["model"][key])
        self.assertEqual(list(model.trainable_roots), inspection["trainable_roots"])

    def test_frozen_parts_keep_eval_mode_and_values_after_an_update(self):
        torch.manual_seed(0)
        model = build_search_model(replace(BASE_TRIAL, unfrozen_blocks=2))
        model.eval()
        model.train()
        layers = model.backbone.encoder.layers
        self.assertTrue(layers[11].training and layers[10].training and model.backbone.heads.training)
        self.assertFalse(any(module.training for module in layers[9].modules()))
        self.assertFalse(model.backbone.conv_proj.training)
        frozen = FrozenState(model)
        before = {name: value.detach().clone() for name, value in model.named_parameters() if value.requires_grad}
        optimizer = torch.optim.AdamW([value for value in model.parameters() if value.requires_grad], lr=0.001)
        loss = SmoothedCrossEntropy(0.1)(model(torch.randn(2, 3, 224, 224)), torch.tensor([3, 30])) / 2
        loss.backward()
        optimizer.step()
        frozen.validate(model.state_dict(), frozen.parameter_keys)
        self.assertEqual(len(frozen.parameter_keys) + len(before), len(list(model.parameters())))
        changed = [name for name, value in model.named_parameters()
                   if name in before and not torch.equal(value, before[name])]
        self.assertTrue(any("encoder_layer_10" in name for name in changed))
        self.assertTrue(any("heads" in name for name in changed))


class LossTests(unittest.TestCase):
    def test_smoothed_loss_matches_pytorch_and_the_written_formula(self):
        logits = torch.randn(9, 37, generator=torch.Generator().manual_seed(1))
        labels = torch.arange(9)
        for smoothing in (0.0, 0.05, 0.1, 0.2):
            value = SmoothedCrossEntropy(smoothing)(logits, labels)
            reference = nn.CrossEntropyLoss(label_smoothing=smoothing)(logits, labels) * 9
            target = torch.full((9, 37), smoothing / 37)
            target[torch.arange(9), labels] += 1 - smoothing
            formula = -(target * logits.log_softmax(dim=1)).sum()
            torch.testing.assert_close(value, reference)
            torch.testing.assert_close(value, formula)
        torch.testing.assert_close(SmoothedCrossEntropy(0.0)(logits, labels),
                                   nn.CrossEntropyLoss(reduction="sum")(logits, labels), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            SmoothedCrossEntropy(1.0)

    def fit(self, trainer, root, name):
        store = trainer.checkpoint_store(root / name, root / f"staging-{name}", trusted_project_directory=True)
        return trainer.fit(store)

    def test_zero_smoothing_is_identical_to_the_existing_engine(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            # Each trainer resets the random seed, so it must be created directly before its own run.
            old = ClassificationTrainer(toy_config(), toy_model, ToyImages("train"), ToyImages("val"), **toy_options())
            histories = [self.fit(old, root, "old").history["epochs"]]
            new = toy_search_trainer(0.0)
            histories.append(self.fit(new, root, "new").history["epochs"])
            smoothed = toy_search_trainer(0.2)
            histories.append(self.fit(smoothed, root, "smoothed").history["epochs"])
        for expected, actual in zip(old.model.state_dict().values(), new.model.state_dict().values()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for expected, actual in zip(histories[0], histories[1]):
            self.assertEqual(actual["train"]["loss"], expected["train"]["loss"])
            self.assertEqual(actual["train"]["objective_loss"], expected["train"]["loss"])
            self.assertEqual(actual["validation"]["predictions"], expected["validation"]["predictions"])
        self.assertFalse(torch.equal(smoothed.model[4].weight, old.model[4].weight))
        first = histories[2][0]["train"]
        self.assertNotEqual(first["loss"], first["objective_loss"])

    def test_effective_batch_32_uses_two_physical_batches_per_update(self):
        config = TrainingConfig(effective_batch_size=32, precision="fp32")
        self.assertEqual(config.physical_batch_size, 16)
        dataset = ToyDataset("train", size=80, augment=False)
        torch.manual_seed(0)
        model = nn.Linear(4, 37)
        reference = nn.Linear(4, 37)
        reference.load_state_dict(model.state_dict())
        batch_sizes = []
        model.register_forward_hook(lambda module, inputs, output: batch_sizes.append(len(output)))
        report = train_epoch_smoothed(model, make_engine_loader(dataset, "train", config),
                                      torch.optim.SGD(model.parameters(), lr=0.5), config, torch.device("cpu"),
                                      "fp32", None, 0.1)
        self.assertEqual(batch_sizes, [16] * 5)
        self.assertEqual(report["attempted_steps"], 3)  # 32 + 32 + 16 samples.
        batches = [(images, labels) for images, labels, _ in make_engine_loader(dataset, "train", config)]
        optimizer = torch.optim.SGD(reference.parameters(), lr=0.5)
        for window in (batches[0:2], batches[2:4], batches[4:5]):
            images, labels = (torch.cat(parts) for parts in zip(*window))
            optimizer.zero_grad()
            nn.CrossEntropyLoss(label_smoothing=0.1)(reference(images), labels).backward()  # Mean over the window.
            optimizer.step()
        torch.testing.assert_close(model.weight, reference.weight)

    def test_amp_scaler_uses_the_settings_of_the_initial_trials(self):
        with (patch("milestone2.training_engine.resolve_precision", return_value="fp16"),
              patch("torch.amp.GradScaler") as scaler):
            trainer = toy_search_trainer()
        self.assertIs(trainer.scaler, scaler.return_value)
        self.assertEqual(scaler.call_args.args, ("cuda",))
        self.assertEqual(scaler.call_args.kwargs, AMP)
        self.assertEqual(AMP, {"init_scale": 1.0, "growth_factor": 2.0, "backoff_factor": 0.5,
                               "growth_interval": 2000})

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_fp16_epoch_on_cuda_records_the_scaler(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            trainer = SearchTrainer(toy_config(precision="fp16", max_epochs=1), toy_model, ToyImages("train"),
                                    ToyImages("val"), device="cuda", fp16_verified=True, label_smoothing=0.1,
                                    **toy_options())
            store = ExperimentCheckpoints(root / "search-cuda", root / "staging", trainer, FrozenState(trainer.model),
                                          progress=lambda *_: None, epoch_budget=8_000_000)
            row = trainer.fit(store).history["epochs"][0]
        self.assertEqual(row["amp_scale_after_epoch"], 1.0)
        self.assertEqual(row["train"]["amp_skipped_steps"], 0)


class ResumeTests(unittest.TestCase):
    def test_interrupted_training_resumes_to_the_same_result(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()

            def store(trainer, name):
                return trainer.checkpoint_store(root / name, root / "staging", trusted_project_directory=True)

            first = toy_search_trainer()
            first.fit(store(first, "resumed"), through_epoch=2)
            resumed = toy_search_trainer()
            resumed.fit(store(resumed, "resumed"), resume=True)
            control = toy_search_trainer()
            control.fit(store(control, "control"))
            for actual, expected in zip(resumed.model.state_dict().values(), control.model.state_dict().values()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            other = toy_search_trainer(smoothing=0.2)
            with self.assertRaises(IncompatibleCheckpoint):
                other.fit(store(other, "resumed"), resume=True)


class RunnerTests(unittest.TestCase):
    """The real runner with a toy model in place of ViT-B/16, in a temporary project folder."""

    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        root = Path(workspace.name).resolve()
        self.project = root / "project"
        self.project.mkdir()
        self.search = HyperparameterSearch(SOURCE, self.project, root / "cache", root / "staging",
                                           fingerprint("bundle"))
        self.search._initial_rows = [{"trial_id": "synthetic"}]
        # Trial 0 gets a synthetic saved result, outside the project folder, with a matching selection.
        self.search._initial_result, self.search.selection = synthetic_initial(root / "evidence")
        self.search.preprocessing = {"mean": [0, 0, 0], "std": [1, 1, 1]}
        self.datasets = (ToyImages("train"), ToyImages("val"))
        self.runtime = {"device": "cpu", "fp16": {"status": "PASS"}}
        printer = patch("milestone2.search_runner._progress")  # The epoch printer needs GPU memory numbers.
        printer.start()
        self.addCleanup(printer.stop)

    def make_trainer(self, trial, datasets, provenance, runtime):
        return toy_search_trainer(trial.label_smoothing, datasets, max_epochs=2)

    def run_trials(self, *names, make_trainer=None, datasets=None, authorize=True, **controls):
        launch = Launch(selected=names, authorize_actual_training=authorize, drive_free_bytes=10**12, **controls)
        with patch.object(self.search, "_make_trainer", side_effect=make_trainer or self.make_trainer):
            return self.search.execute(launch, prepared=(datasets or self.datasets, {}), runtime=self.runtime)

    def files(self):
        return {path: path.read_bytes() for path in self.project.rglob("*") if path.is_file()}

    def test_nothing_happens_without_authorization(self):
        with patch.object(self.search, "statuses", side_effect=AssertionError("side effect")):
            self.assertEqual(self.search.execute()["status"], "authorization_required")
            self.assertEqual(self.run_trials("search-01", authorize=False)["status"], "authorization_required")
        with self.assertRaises(ValueError):
            self.run_trials("search-01", authorize="yes")
        with self.assertRaisesRegex(ValueError, "physical batch 16"):
            self.run_trials("search-01", profile="fp16-b8", fallback_reason="memory")
        self.assertEqual(list(self.project.iterdir()), [])

    def test_failed_trial_is_recorded_and_completed_trials_are_protected(self):
        def make_trainer(trial, *arguments):
            if trial.id == "search-02":
                raise torch.cuda.OutOfMemoryError("synthetic out of memory")
            return self.make_trainer(trial, *arguments)

        outcome = self.run_trials("search-01", "search-02", "search-03", make_trainer=make_trainer)
        self.assertEqual((outcome["completed"], outcome["failed"]), (["search-01", "search-03"], ["search-02"]))
        rows = self.search.summary()
        self.assertEqual(len(rows), 21)
        self.assertEqual([row["status"] for row in rows[1:5]], ["completed", "failed", "completed", "missing"])
        self.assertIn("synthetic out of memory", rows[2]["error_text"])
        for name in ("val_accuracy", "best_epoch", "epochs_run", "stop_reason", "training_seconds",
                     "amp_skipped_steps", "best_checkpoint_sha256", "best_weights_sha256", "completion_sha256"):
            self.assertIsNotNone(rows[1][name], name)

        # A completed trial is never rerun, even when it is selected again.
        before = self.files()
        self.assertEqual(self.run_trials("search-01")["status"], "no_eligible_trials")
        with self.assertRaises(FileExistsError):
            self.search._run_trial(self.search.trials[0], Launch(), self.datasets, {}, self.runtime, {})
        with self.assertRaisesRegex(ValueError, "search-02 is failed"):
            self.run_trials("search-02")
        self.assertEqual(self.files(), before)

        # Publishing uses saved files only and adds one sealed folder.
        folder = self.search.publish()
        self.assertTrue(before.items() <= self.files().items())
        self.assertIn("search_trials.csv", verify_summary(folder)["files"])
        self.assertEqual(len(list(folder.glob("*.png"))), 6)
        chosen = read_json(folder / "chosen_setting.json")
        self.assertEqual((chosen["choice"], chosen["trial_index"]), ("provisional", 0))
        (folder / "table_2_4.csv").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "summary changed"):
            verify_summary(folder)

        # A failed trial can be resumed explicitly.
        self.assertEqual(self.run_trials("search-02", start_new=False, resume=True)["completed"], ["search-02"])
        self.assertEqual(self.search.summary()[2]["status"], "completed")

    def test_run_all_remaining_starts_only_untouched_trials(self):
        self.search.trials = self.search.trials[:3]
        self.run_trials("search-02")
        outcome = self.run_trials(all_remaining=True)
        self.assertEqual(outcome["completed"], ["search-01", "search-03"])

    def test_interruption_resumes_at_the_next_epoch(self):
        def interrupted(*arguments):
            trainer = self.make_trainer(*arguments)
            original = trainer.fit

            def fit(store, *, resume=False):
                original(store, resume=resume, through_epoch=1)
                raise KeyboardInterrupt

            trainer.fit = fit
            return trainer

        with self.assertRaises(KeyboardInterrupt):
            self.run_trials("search-01", make_trainer=interrupted)
        row = self.search.progress()[1]
        self.assertEqual((row["status"], row["saved_epochs"]), ("incomplete", 1))
        self.assertFalse((self.search.root / ".writer").exists())
        first = next((self.search.root / "search-01").glob("epoch-000001-*/checkpoint.pt"))
        saved = first.read_bytes()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.run_trials("search-01")
        outcome = self.run_trials("search-01", start_new=False, resume=True)
        self.assertEqual(outcome["completed"], ["search-01"])
        self.assertEqual(first.read_bytes(), saved)
        self.assertEqual(self.search.summary()[1]["epochs_run"], 2)

    def test_session_errors_stop_the_run(self):
        def broken(*arguments):
            raise OSError("synthetic Drive error")

        with self.assertRaisesRegex(OSError, "Drive"):
            self.run_trials("search-01", "search-02", make_trainer=broken)
        self.assertEqual([row["status"] for row in self.search.progress()[1:3]], ["failed", "missing"])

    def test_changed_drive_plan_or_selection_is_rejected(self):
        self.search.root.mkdir(parents=True)
        for name in ("registered_plan.json", "registered_selection.json"):
            (self.search.root / name).write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, f"{name}, registered on Drive"):
                self.run_trials("search-01")
            (self.search.root / name).unlink()

    def test_trial_0_hash_mismatch_blocks_training(self):
        self.search.selection["initial_trial"]["completion_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "completion hash of trial 0"):
            self.run_trials("search-01")
        with self.assertRaisesRegex(ValueError, "completion hash of trial 0"):
            self.search.publish()
        self.assertEqual(list(self.search.root.glob("search-*")), [])

    def test_trial_0_is_read_from_the_initial_results_and_never_trained(self):
        fresh = HyperparameterSearch(SOURCE, self.project, self.project.parent / "cache",
                                     self.project.parent / "staging", fingerprint("bundle"))
        initial = fresh.selection["initial_trial"]
        self.assertEqual(initial["completion_sha256"], INITIAL_RESULTS[initial["trial_id"]])
        with self.assertRaisesRegex(ValueError, "trial 0 .* is missing"):
            fresh.initial_result()
        with patch("milestone2.search_runner._status", return_value={
                "status": "completed", "result": self.search._initial_result}) as status:
            with self.assertRaisesRegex(ValueError, "completion hash of trial 0"):
                fresh.initial_result()
        status.assert_called_once_with(self.project / "experiments/classification/vit-b16-lr1e-4")
        with self.assertRaisesRegex(ValueError, "predefined trial IDs"):
            self.run_trials("vit-b16-lr1e-4")

    def test_missing_initial_trials_block_training(self):
        self.search._initial_rows = None
        with self.assertRaisesRegex(ValueError, "resnet50-lr1e-4 is missing"):
            self.run_trials("search-01")
        self.assertFalse(self.search.root.exists())

    def test_storage_allowance_grows_with_depth(self):
        reports = self.search.reports
        rows = [search_storage([(replace(BASE_TRIAL, unfrozen_blocks=depth), 0, False)], reports)["trials"][0]
                for depth in (1, 2, 4)]
        compact = [row["compact_tensor_bytes_per_epoch"] for row in rows]
        self.assertEqual(compact[0], 85_414_396)  # Same as the initial ViT-B/16 trials.
        self.assertEqual(compact[2] - compact[0], 12 * (TRAINABLE_PARAMETERS[4] - TRAINABLE_PARAMETERS[1]))

    def test_drive_estimate_uses_the_initial_checkpoint_sizes(self):
        self.search._initial_rows = [
            {"trial_id": "vit-b16-lr1e-4", "checkpoint_bytes": 12 * 1000 * 10, "trainable_parameters": 1000,
             "checkpoint_files": 10, "result_bytes": 5}]
        estimate = self.search.drive_space_estimate()
        trainable = sum(TRAINABLE_PARAMETERS[trial.unfrozen_blocks] for trial in self.search.trials)
        self.assertEqual(estimate["all_trials_expected_bytes"], trainable * 12 * 10 + 20 * 5)
        self.assertEqual(estimate["all_trials_maximum_bytes"], trainable * 12 * 15 + 20 * 5)
        self.assertEqual(estimate["remaining_trials"], 20)

    def test_test_split_is_rejected_before_any_file_is_written(self):
        for datasets in ((ToyImages("train"), ToyImages("test")), (ToyImages("test"), ToyImages("val"))):
            with self.assertRaisesRegex(PermissionError, "TEST"):
                self.run_trials("search-01", datasets=datasets)
        self.assertEqual(list(self.project.iterdir()), [])

    def test_data_preparation_never_requests_test_records(self):
        requested = []

        class RecordingData(VerifiedClassificationData):
            def records(self, split):
                requested.append(split)
                return super().records(split)

        report = {"completion_sha256": "a", "cache_inventory_sha256": "b", "splits": {}, "historical_test_exposure": ""}
        data = RecordingData(self.project, (), (), (), ())
        search = HyperparameterSearch(SOURCE, self.project, self.project.parent / "cache",
                                      self.project.parent / "staging", fingerprint("bundle"))
        with patch("milestone2.classification_experiments.open_classification_data", return_value=(data, report)):
            datasets, _ = search.prepare_data()
        self.assertEqual([dataset.split for dataset in datasets], ["train", "val"])
        self.assertEqual(requested, ["train", "val"])


class TestSplitProtection(unittest.TestCase):
    def test_every_entry_point_rejects_a_test_dataset(self):
        train, val, test = (SimpleNamespace(split=name) for name in ("train", "val", "test"))
        require_train_and_val((train, val))
        for datasets in ((train, test), (test, val), (train, val, test)):
            with self.assertRaisesRegex(PermissionError, "TEST"):
                require_train_and_val(datasets)
        for datasets in ((ToyImages("train"), ToyImages("test")), (ToyImages("test"), ToyImages("val"))):
            with self.assertRaisesRegex(PermissionError, "TEST"):
                toy_search_trainer(datasets=datasets)

    def test_search_source_contains_no_test_access(self):
        names = ("classification_search", "search_training", "search_runner", "search_results", "search_figures")
        for name in names:
            text = (SOURCE / f"src/milestone2/{name}.py").read_text(encoding="utf-8")
            for word in ("TestAccess", "FINAL_EVALUATION", "test_access", "test_indices", "X_test", "y_test",
                         "records(", "test_row_manifest"):
                self.assertNotIn(word, text, name)


if __name__ == "__main__":
    unittest.main()

"""Phase 2 training, validation and recoverable-checkpoint tests on synthetic tensors."""

from dataclasses import replace
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


try:
    import torch
    from torch import nn
except ImportError:
    torch = None

if torch is not None:
    from milestone2.training_checkpoints import CheckpointError
    from milestone2.training_engine import evaluate, make_engine_loader, seed_training, train_epoch
    from milestone2.training_synthetic import (ToyDataset, exact_equal, toy_config, toy_trainer, verify_recovery,
                                               verify_stopping)


@unittest.skipIf(torch is None, "PyTorch is unavailable")
class TrainingTorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.stage = self.root / "stage"
        self.config = toy_config()
        self.device = torch.device("cpu")
        self.source = "a" * 64

    def store(self, trainer, name="test-run"):
        return trainer.checkpoint_store(self.root / name, self.stage, trusted_project_directory=True)

    def optimizer(self, model):
        return torch.optim.AdamW(model.parameters(), lr=self.config.learning_rate,
                                 weight_decay=self.config.weight_decay, foreach=False, fused=False)

    def test_logit_contract_rejects_wrong_shape(self):
        loader = make_engine_loader(ToyDataset("val"), "val", self.config)
        with self.assertRaisesRegex(ValueError, "logits"):
            evaluate(nn.Linear(4, 36), loader, self.device)

    def test_scalar_int64_label_and_identity_contract(self):
        class InvalidLabels(ToyDataset):
            def __getitem__(self, index):
                array, label = super().__getitem__(index)
                return array, label.float()

        loader = make_engine_loader(InvalidLabels("train"), "train", self.config)
        with self.assertRaisesRegex(ValueError, "scalar CPU int64"):
            next(iter(loader))

    def test_test_split_rejected_before_dataset_access(self):
        class InaccessibleTest:
            split = "test"

            def __len__(self):
                raise AssertionError("TEST dataset was accessed")

            def __getitem__(self, index):
                raise AssertionError("TEST tensor was accessed")

        for split in ("train", "val", "test"):
            with self.assertRaises(PermissionError):
                make_engine_loader(InaccessibleTest(), split, self.config)
        train_loader = make_engine_loader(ToyDataset("train"), "train", self.config)
        with self.assertRaises(PermissionError):
            evaluate(nn.Linear(4, 37), train_loader, self.device)

    def test_cross_entropy_sample_weighting_and_validation_no_updates(self):
        class LogitDataset(ToyDataset):
            def __getitem__(self, index):
                logits = torch.zeros(37)
                logits[(index + (index == 4)) % 3] = index
                return logits, torch.tensor(index % 3)

        dataset = LogitDataset("val", size=5)
        loader = make_engine_loader(dataset, "val", self.config)
        model = nn.Linear(37, 37, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.eye(37))
        before = model.weight.detach().clone()
        modes = []
        hook = model.register_forward_hook(lambda module, args, output: modes.append(
            (module.training, torch.is_grad_enabled())))
        result = evaluate(model, loader, self.device)
        hook.remove()
        expected = sum((-logits.log_softmax(dim=0)[label]).item() for logits, label in dataset_rows(dataset)) / 5
        self.assertAlmostEqual(result["loss"], expected, places=6)
        self.assertEqual(result["accuracy"], 4 / 5)
        self.assertEqual(result["confusion_matrix"][1][2], 1)
        self.assertEqual([row["image_id"] for row in result["predictions"]], [dataset.metadata(i).image_id for i in range(5)])
        self.assertEqual(modes, [(False, False), (False, False)])
        self.assertTrue(torch.equal(before, model.weight))
        self.assertIsNone(model.weight.grad)

    def test_updates_and_sample_weighted_train_loss_across_uneven_windows(self):
        config = replace(self.config, physical_batch_size=3)
        trainer = toy_trainer(config, self.source)
        before = [value.detach().clone() for value in trainer.model.parameters()]
        per_sample_losses = []
        modes = []
        ids = []
        original_forward = trainer.model.forward

        # For this check, carry labels in the deterministic second input feature.
        loader = make_engine_loader(ToyDataset("train", size=11, augment=False), "train", config)

        def capture(inputs):
            outputs = original_forward(inputs)
            labels = (inputs[:, 1] * 4).long()
            per_sample_losses.extend((-outputs.detach().log_softmax(dim=1)[torch.arange(len(inputs)), labels]).tolist())
            ids.append(len(inputs))
            modes.append(trainer.model.training and torch.is_grad_enabled())
            return outputs

        with patch.object(trainer.model, "forward", side_effect=capture):
            result = train_epoch(trainer.model, loader, trainer.optimizer, config, self.device)
        self.assertEqual(ids, [3, 2, 1, 3, 1, 1])
        self.assertTrue(all(modes))
        self.assertEqual((result["attempted_steps"], result["successful_steps"]), (3, 3))
        self.assertAlmostEqual(result["loss"], sum(per_sample_losses) / 11, places=6)
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, trainer.model.parameters())))

    def test_accumulation_matches_full_windows_for_a_linear_model(self):
        def run(batch_size):
            config = replace(self.config, physical_batch_size=batch_size)
            seed_training(config.seed)
            model = nn.Linear(4, 37)
            loader = make_engine_loader(ToyDataset("train", size=12, augment=False), "train", config)
            result = train_epoch(model, loader, self.optimizer(model), config, self.device)
            return model.state_dict(), result

        small, small_metrics = run(3)
        full, full_metrics = run(5)
        self.assertEqual(small_metrics["sample_order_sha256"], full_metrics["sample_order_sha256"])
        self.assertEqual(small_metrics["successful_steps"], 3)
        for name in small:
            torch.testing.assert_close(small[name], full[name], atol=1e-7, rtol=1e-6)

    def test_nonfinite_logits_and_loss_fail_explicitly(self):
        model = nn.Linear(4, 37, bias=True)
        loader = make_engine_loader(ToyDataset("val"), "val", self.config)
        with torch.no_grad():
            model.bias.fill_(float("inf"))
        with self.assertRaisesRegex(FloatingPointError, "logits"):
            evaluate(model, loader, self.device)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.fill_(-torch.finfo(torch.float32).max)
            model.bias[36] = torch.finfo(torch.float32).max
        with self.assertRaisesRegex(FloatingPointError, "cross-entropy"):
            evaluate(model, loader, self.device)

    def test_nonfinite_fp32_gradients_abort_before_optimizer_step(self):
        model = nn.Linear(4, 37)
        optimizer = self.optimizer(model)
        before = model.weight.detach().clone()
        handle = model.weight.register_hook(lambda gradient: torch.full_like(gradient, float("inf")))
        loader = make_engine_loader(ToyDataset("train"), "train", self.config)
        try:
            with self.assertRaisesRegex(FloatingPointError, "gradients"):
                train_epoch(model, loader, optimizer, self.config, self.device)
        finally:
            handle.remove()
        self.assertTrue(torch.equal(before, model.weight))
        self.assertFalse(optimizer.state)

    def test_scheduler_steps_after_training_and_stops_at_max_epochs(self):
        config = replace(self.config, max_epochs=2, minimum_learning_rate=1e-5)
        trainer = toy_trainer(config, self.source)
        store = self.store(trainer)
        latest = trainer.fit(store)
        rows = latest.history["epochs"]
        self.assertEqual(rows[0]["learning_rate_used"], config.learning_rate)
        self.assertAlmostEqual(rows[0]["learning_rate_next"], 5.5e-5, places=15)
        self.assertEqual(rows[1]["learning_rate_used"], rows[0]["learning_rate_next"])
        self.assertEqual(rows[1]["learning_rate_next"], config.minimum_learning_rate)
        self.assertEqual(store.load(latest)["scheduler"]["last_epoch"], 2)
        self.assertEqual(latest.history["selection"]["stop_reason"], "max_epochs")

    def test_best_restoration_and_patience(self):
        report = verify_stopping(self.config, self.source, self.root / "early-stop", self.stage)
        self.assertEqual((report["latest_epoch"], report["restored_best_epoch"]), (2, 1))
        self.assertNotEqual(report["latest"], report["best"])

    def test_resume_exact_state_history_and_incomplete_fallback(self):
        report = verify_recovery(self.config, self.source, self.root / "baseline", self.root / "resumed", self.stage)
        self.assertTrue(all(report["comparisons"].values()))
        self.assertEqual(report["interruption_boundary"], 2)

    def test_interrupted_persistent_copy_keeps_last_good_epoch(self):
        initial = toy_trainer(self.config, self.source)
        store = self.store(initial)
        first = initial.fit(store, through_epoch=1)
        resumed = toy_trainer(self.config, self.source)
        with patch("milestone2.training_checkpoints.copy_new", side_effect=fault_after_reload()):
            with self.assertRaisesRegex(OSError, "simulated"):
                resumed.fit(self.store(resumed), resume=True)
        self.assertEqual(store.latest().reference(), first.reference())
        self.assertEqual(len(list(store.root.glob("epoch-000002-*"))), 1)
        self.assertTrue(exact_equal(store.load(first)["model"], initial.model.state_dict()))

    def test_restricted_reloader_rejects_non_tensor_object(self):
        from milestone2.training_checkpoints import CheckpointStore
        from dataclasses import asdict

        store = CheckpointStore(self.root / "unsafe", self.stage,
                                {"experiment_id": "unsafe", "configuration": asdict(self.config)},
                                trusted_project_directory=True)
        metrics = {"correct": 1, "samples": 3, "accuracy": 1 / 3, "macro_f1": 0.1}
        generation = store.commit({"unsupported": date(2026, 12, 11)}, [{"epoch": 1, "validation": metrics}], None)
        with self.assertRaisesRegex(CheckpointError, "Restricted"):
            store.load(generation)


def dataset_rows(dataset):
    return [dataset[index] for index in range(len(dataset))]


def fault_after_reload():
    from milestone2.files import copy_new

    def fail(source, destination):
        if "phase2-stage-" in source.parent.name:
            raise OSError("simulated disconnected persistent storage")
        copy_new(source, destination)
    return fail

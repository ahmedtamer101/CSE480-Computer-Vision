"""Phase 2 protocol, fixed metrics and checkpoint integrity tests without PyTorch."""

from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from milestone2.files import sha256_file, write_json
from milestone2.training_checkpoints import CheckpointError, CheckpointStore, IncompatibleCheckpoint
from milestone2.training_config import TrainingConfig, fingerprint, resolve_precision, selection_state
from milestone2.training_metrics import classification_scores
from milestone2.training_provenance import verify_training_preprocessing


SOURCE = Path(__file__).resolve().parents[2]


def epoch(number, correct, f1):
    return {"epoch": number, "validation": {"samples": 4, "correct": correct,
                                          "accuracy": correct / 4, "macro_f1": f1}}


class TrainingProtocolTests(unittest.TestCase):
    def test_released_config_and_preprocessing(self):
        self.assertEqual(TrainingConfig.load(SOURCE), TrainingConfig())
        self.assertEqual(verify_training_preprocessing(SOURCE),
                         "0d5653e6198947ade979adba9c1a46c08fe52c13bf8637a3535a066ef0dce2f1")

    def test_invalid_configuration(self):
        for values in ({"num_classes": 3}, {"physical_batch_size": 17}, {"effective_batch_size": 0},
                       {"learning_rate": float("nan")}, {"weight_decay": -1}, {"max_epochs": True},
                       {"minimum_learning_rate": 0.0001}, {"seed": -1}, {"early_stopping_patience": 0},
                       {"preprocessing_version": "2"}, {"precision": "bf16"}, {"allow_fp32_fallback": 1}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                replace(TrainingConfig(), **values)

    def test_configuration_digest_is_order_independent_and_detects_changes(self):
        values = asdict(TrainingConfig())
        self.assertEqual(fingerprint(values), fingerprint(dict(reversed(list(values.items())))))
        self.assertNotEqual(fingerprint(values), fingerprint(asdict(replace(TrainingConfig(), max_epochs=3))))

    def test_precision_requires_current_cuda_probe_or_explicit_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "verified"):
            resolve_precision("fp16", "cuda", fp16_verified=False, allow_fp32_fallback=False)
        with self.assertRaisesRegex(RuntimeError, "verified"):
            resolve_precision("fp16", "cpu", fp16_verified=True, allow_fp32_fallback=False)
        self.assertEqual(resolve_precision("fp16", "cpu", fp16_verified=False, allow_fp32_fallback=True), "fp32")
        self.assertEqual(resolve_precision("fp16", "cuda", fp16_verified=True, allow_fp32_fallback=False), "fp16")

    def test_known_accuracy_fixed_macro_f1_and_confusion_matrix(self):
        matrix = [[0] * 37 for _ in range(37)]
        matrix[0][0], matrix[0][1], matrix[1][1], matrix[1][2] = 2, 1, 1, 1
        scores = classification_scores(matrix)
        self.assertEqual(scores["accuracy"], 3 / 5)
        self.assertAlmostEqual(scores["macro_f1"], (4 / 5 + 1 / 2) / 37, places=15)
        self.assertEqual(scores["confusion_matrix"], matrix)

    def test_empty_bad_shape_and_negative_confusion_matrices_fail(self):
        for matrix in ([[0]], [[0] * 37 for _ in range(37)], [[-1] * 37 for _ in range(37)]):
            with self.assertRaises(ValueError):
                classification_scores(matrix)

    def test_accuracy_first_f1_tie_break_and_earliest_exact_tie(self):
        history = [epoch(1, 2, 0.4), epoch(2, 1, 0.9), epoch(3, 2, 0.5), epoch(4, 2, 0.5)]
        state = selection_state(history, patience=2, max_epochs=8)
        self.assertEqual(state["best"]["epoch"], 3)
        self.assertEqual(state["epochs_without_improvement"], 1)
        self.assertIsNone(state["stop_reason"])

    def test_patience_and_maximum_epoch_enforced(self):
        history = [epoch(1, 2, 0.4), epoch(2, 2, 0.4)]
        self.assertEqual(selection_state(history, 1, 2)["stop_reason"], "patience")
        self.assertEqual(selection_state(history, 2, 2)["stop_reason"], "max_epochs")
        with self.assertRaises(ValueError):
            selection_state(history + [epoch(3, 4, 0.9)], 1, 4)
        with self.assertRaises(ValueError):
            selection_state([epoch(2, 4, 0.9)], 2, 4)


class StorageProtocolTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name).resolve()
        self.identity = {"experiment_id": "toy-tests", "configuration": asdict(TrainingConfig()),
                         "dataset": {"kind": "synthetic", "name": "test fixture"}}
        self.store = self.make_store(self.identity)

    def make_store(self, identity, trusted=True):
        return CheckpointStore(self.workspace / "toy-tests", self.workspace / "stage", identity,
                               trusted_project_directory=trusted)

    def write_generation(self, history, *, suffix="123456789abc", parent=None, best=None):
        number = len(history)
        directory = self.store.root / f"epoch-{number:06d}-{suffix}"
        directory.mkdir()
        identity = self.store.identity
        config = identity["configuration"]
        selection = selection_state(history, config["early_stopping_patience"], config["max_epochs"])
        # Opaque placeholder. These tests only inspect the seal and never call torch.load.
        (directory / "checkpoint.pt").write_bytes(b"synthetic opaque test bytes")
        write_json(directory / "history.json", {"schema": 1, "identity": identity, "epochs": history, "selection": selection})
        write_json(directory / "completion.json", {
            "schema": 1, "status": "COMPLETE", "generation": directory.name, "epoch": number,
            "identity_sha256": fingerprint(identity), "parent": parent, "best": best,
            "files": {name: {"size": (directory / name).stat().st_size, "sha256": sha256_file(directory / name)}
                      for name in ("checkpoint.pt", "history.json")},
        })
        return directory

    def test_untrusted_store_rejected(self):
        with self.assertRaises(PermissionError):
            self.make_store(self.identity, trusted=False)

    def test_verifies_seal_and_out_of_band_completion_fingerprint(self):
        directory = self.write_generation([epoch(1, 1, 0.1)])
        expected = sha256((directory / "completion.json").read_bytes()).hexdigest()
        self.assertEqual(self.store.latest().completion_sha256, expected)
        with self.assertRaises(CheckpointError):
            self.store._read_generation(directory.name, "0" * 64)

    def test_corrupt_checkpoint_without_good_generation_is_rejected(self):
        directory = self.write_generation([epoch(1, 1, 0.1)])
        (directory / "checkpoint.pt").write_bytes(b"Xynthetic opaque test bytes")
        with self.assertRaisesRegex(CheckpointError, "No intact"):
            self.store.latest()

    def test_incomplete_first_generation_is_ignored(self):
        (self.store.root / "epoch-000001-000000000000").mkdir()
        self.assertIsNone(self.store.latest())

    def test_fallback_preserves_corrupt_and_incomplete_generations(self):
        rows = [epoch(1, 1, 0.1), epoch(2, 2, 0.2)]
        first = self.write_generation(rows[:1])
        second = self.write_generation(rows, parent=self.store.latest().reference())
        incomplete = self.store.root / "epoch-000003-000000000000"
        incomplete.mkdir()
        self.assertEqual(self.store.latest().name, second.name)
        (second / "history.json").write_bytes(b"corrupt history")
        self.assertEqual(self.store.latest().name, first.name)
        self.assertTrue(incomplete.is_dir() and second.is_dir())

    def test_rejects_configuration_and_provenance_mismatch(self):
        self.write_generation([epoch(1, 1, 0.1)])
        for changes in ({"configuration": asdict(replace(TrainingConfig(), seed=41))},
                        {"dataset": {"kind": "synthetic", "name": "different fixture"}}):
            with self.subTest(changes=changes), self.assertRaises(IncompatibleCheckpoint):
                self.make_store({**self.identity, **changes}).latest()

    def test_separate_best_reference_and_exact_earlier_tie(self):
        rows = [epoch(1, 2, 0.1), epoch(2, 2, 0.1)]
        first = self.write_generation(rows[:1])
        pointer = self.store.latest().reference()
        second = self.write_generation(rows, parent=pointer, best=pointer)
        latest = self.store.latest()
        self.assertEqual(latest.name, second.name)
        self.assertEqual(self.store.best(latest).name, first.name)

    def test_ambiguous_same_epoch_fails_closed(self):
        self.write_generation([epoch(1, 1, 0.1)])
        self.write_generation([epoch(1, 1, 0.1)], suffix="aaaaaaaaaaaa")
        with self.assertRaisesRegex(CheckpointError, "Conflicting"):
            self.store.latest()

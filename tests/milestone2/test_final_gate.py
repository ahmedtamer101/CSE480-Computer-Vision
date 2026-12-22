"""The TEST gate: registration, authorization, hash checks, one evaluation only, tickets. No real TEST file is read."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from milestone2.final_test_gate import (FinalTestGate, TestGateError, TestTicket, test_classification_dataset,
                                        test_instance_dataset, test_segmentation_records, test_semantic_dataset)
from milestone2.final_test_passes import save_semantic, semantic_pass
from milestone2.final_test_registry import (REGISTRATION_PATH, REGISTRATION_SHA256, build_registration,
                                            load_registration)
from milestone2.files import read_json, write_json
from milestone2.segmentation_data import SegmentationSample
from milestone2.training_config import fingerprint

from final_synthetic import SOURCE, TRIPWIRE, TinySegmenter, forbidden, install_tripwire, make_gate_workspace
from segmentation_synthetic import raw_trimap, small_config, write_pair


def setUpModule():
    install_tripwire(unittest.addModuleCleanup)


class RegistrationTests(unittest.TestCase):
    def test_registration_file_is_derived_from_the_saved_val_results(self):
        registration = load_registration(SOURCE)
        self.assertEqual(registration, build_registration(SOURCE))
        self.assertEqual(fingerprint(registration), REGISTRATION_SHA256)

    def test_registered_models_are_the_chosen_ones(self):
        models = {model["id"]: model for model in load_registration(SOURCE)["models"]}
        self.assertEqual(set(models), {"resnet50-lr1e-4", "vit-b16-lr1e-4", "efficientnet-b0-lr3e-4", "search-13",
                                       "seg-lr1e-4", "maskrcnn-lr2p5e-3"})
        self.assertTrue(models["search-13"]["best_weights_sha256"].startswith("61c7205aed209e6e"))
        self.assertTrue(models["seg-lr1e-4"]["best_weights_sha256"].startswith("0653af785d8d086f"))
        self.assertTrue(models["maskrcnn-lr2p5e-3"]["best_weights_sha256"].startswith("5a0969ac38662ef1"))

    def test_a_changed_registration_is_rejected(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / REGISTRATION_PATH
            path.parent.mkdir(parents=True)
            changed = read_json(SOURCE / REGISTRATION_PATH)
            changed["models"][0]["best_weights_sha256"] = "0" * 64
            write_json(path, changed)
            with self.assertRaises(ValueError):
                load_registration(temporary)

    def test_the_tripwire_blocks_real_test_files(self):
        self.assertTrue(forbidden(SOURCE / "splits/test_indices.npy"))
        self.assertFalse(forbidden(SOURCE / "splits/train_indices.npy"))
        with self.assertRaises(AssertionError):
            (SOURCE / "features/milestone1_comprehensive_v3/test_row_manifest.csv").read_text()


class GateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.source, self.project, self.registration_sha256, self.weights = make_gate_workspace(root)
        self.staging = root / "staging"
        self.data = root / "data"
        records = []
        for index in range(4):
            image_id = f"test_pet_{index}"
            raw = raw_trimap(20, 24, shift=index % 3) if index != 3 else np.full((20, 24), 2, dtype=np.uint8)
            image_hash, mask_hash = write_pair(self.data, image_id, raw, seed=index)
            records.append(SegmentationSample("test", index, image_id, "JPEG", image_hash, mask_hash))
        self.records, self.eligible = tuple(records), (True, True, True, False)  # The last mask is all background.
        self.verified = SimpleNamespace(dataset_root=self.data.resolve())
        self.config = small_config(size=32)

    def gate(self, authorize=True):
        return FinalTestGate(self.source, self.project, authorize=authorize, registration_sha256=self.registration_sha256)

    def evaluate(self, gate, *, fail=False):
        with gate.evaluation("seg-lr1e-4", self.staging) as (ticket, stage, checks):
            model = TinySegmenter()
            model.load_state_dict(gate.load_weights(ticket, checks), strict=True)
            dataset = test_semantic_dataset(ticket, self.verified, self.records, self.config)
            if fail:
                raise KeyboardInterrupt("simulated disconnect")
            prediction = semantic_pass(model, dataset, torch.device("cpu"), "fp32", batch_size=2)
            checks["record"].update(metrics=save_semantic(stage, dataset, prediction, self.eligible, self.config, 2))
        return ticket

    def test_prerequisites_pass_without_authorization_and_read_no_test(self):
        rows = {row["model"]: row for row in self.gate(authorize=False).prerequisites()}
        self.assertEqual(rows["seg-lr1e-4"]["status"], "PASS")
        self.assertEqual(rows["maskrcnn-lr2p5e-3"]["status"], "FAIL")  # Its Drive folder does not exist here.

    def test_refuses_without_authorization(self):
        gate = self.gate(authorize=False)
        with self.assertRaisesRegex(TestGateError, "not authorized"):
            self.evaluate(gate)
        self.assertFalse((self.project / "final_test_evaluation").exists())

    def test_refuses_a_wrong_weight_hash(self):
        payload = bytearray(self.weights.read_bytes())
        payload[-1] ^= 1  # Same size, different content.
        self.weights.write_bytes(bytes(payload))
        rows = {row["model"]: row for row in self.gate().prerequisites()}
        self.assertEqual(rows["seg-lr1e-4"]["status"], "FAIL")
        with self.assertRaisesRegex(TestGateError, "changed"):
            self.evaluate(self.gate())
        self.assertIsNone(self.gate().read_record("seg-lr1e-4"))

    def test_refuses_a_wrong_completion_hash_or_drive_plan(self):
        completion = self.weights.parent / "completion.json"
        completion.write_text(completion.read_text() + " ")
        with self.assertRaisesRegex(TestGateError, "completion"):
            self.gate().verify_checkpoint("seg-lr1e-4")
        plan = self.project / "experiments/semantic_segmentation/registered_plan.json"
        changed = read_json(plan)
        changed["trials"][0]["learning_rate"] = 0.5
        plan.unlink()
        write_json(plan, changed)
        with self.assertRaisesRegex(TestGateError, "registered_plan.json"):
            self.gate().verify_experiment("semantic_segmentation")

    def test_one_evaluation_is_sealed_and_a_second_is_refused(self):
        gate = self.gate()
        ticket = self.evaluate(gate)
        found = gate.read_record("seg-lr1e-4")
        self.assertEqual(found["test_passes"], 1)
        self.assertEqual(found["metrics"]["test_eligible"]["images"], 3)
        self.assertEqual(found["metrics"]["test_all_including_excluded"]["images"], 4)
        self.assertEqual(len(found["attempts"]), 1)
        self.assertEqual({row["name"]: row["status"] for row in gate.status()}["seg-lr1e-4"], "evaluated")
        with self.assertRaisesRegex(TestGateError, "already has a sealed TEST record"):
            self.evaluate(self.gate())
        with self.assertRaises(TestGateError):  # The ticket was closed when the evaluation ended.
            test_semantic_dataset(ticket, self.verified, self.records, self.config)

    def test_an_interrupted_attempt_publishes_nothing_and_stays_logged(self):
        gate = self.gate()
        with self.assertRaises(KeyboardInterrupt):
            self.evaluate(gate, fail=True)
        self.assertIsNone(gate.read_record("seg-lr1e-4"))
        self.assertEqual({row["name"]: row["status"] for row in gate.status()}["seg-lr1e-4"], "interrupted")
        self.assertFalse((self.project / "final_test_evaluation/.writer").exists())  # The lease was released.
        self.evaluate(gate)
        self.assertEqual(len(gate.read_record("seg-lr1e-4")["attempts"]), 2)

    def test_a_changed_record_is_detected(self):
        gate = self.gate()
        self.evaluate(gate)
        path = self.project / "final_test_evaluation/seg-lr1e-4/per_image.csv"
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(TestGateError, "changed"):
            gate.read_record("seg-lr1e-4")

    def test_test_datasets_need_a_ticket_from_the_gate(self):
        forged = TestTicket("seg-lr1e-4", "attempt", object())
        with self.assertRaises(TestGateError):
            test_semantic_dataset(forged, self.verified, self.records, self.config)
        with self.assertRaises(TestGateError):
            test_instance_dataset(forged, self.verified, self.records, self.config)
        with self.assertRaises(TestGateError):
            test_classification_dataset(forged, self.verified, {})
        with self.assertRaises(TestGateError):
            test_segmentation_records(forged, self.source, self.project, self.verified)
        with self.assertRaises(AttributeError):
            test_semantic_dataset(None, self.verified, self.records, self.config)


if __name__ == "__main__":
    unittest.main()

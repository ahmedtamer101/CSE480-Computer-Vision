from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from milestone2.files import read_json, write_json
from milestone2.gpu_environment import REQUIRED_IMPORTS
from milestone2.gpu_evidence import GPUVerificationRun, REPORTS, derive_readiness, verify_gpu_evidence


def synthetic_evidence():
    passed = {"status": "PASS"}
    device = "cuda:0"
    digest = "a" * 64
    reports = {name: passed.copy() for name in REPORTS}
    reports["environment"] = {"dependencies": {key: passed.copy() for key in REQUIRED_IMPORTS},
                              "cuda": {**passed, "available": True, "count": 1, "selected_device": device,
                                       "devices": [{"index": 0, "name": "Mock GPU", "compute_capability": [8, 0],
                                                    "memory": {**passed, "total_bytes": 120, "free_bytes": 100,
                                                               "allocated_bytes": 3, "reserved_bytes": 7}}]}}
    reports["cuda_operations"] = {"fp32": {**passed, "device": device, "finite": True, "autograd": True,
                                         "cpu_to_cuda": True, "cuda_to_cpu": True, "synchronized": True}}
    reports["amp"] = {"fp16": {**passed, "device": device, "finite_output": True, "finite_gradient": True,
                               "synthetic_update": True}, "bf16": {"status": "UNSUPPORTED"}}
    reports["regression_tests"] = {**passed, "discovered": 116, "expected": 116, "passed": 116,
                                   "failures": 0, "errors": 0, "skipped": 0}
    reports["data_transfer"] = {**passed, "device": device, "val_deterministic": True,
                                "default_test_access_rejected": True, "actual_test_tensors_loaded": 0,
                                "train_sampler": {"stable_across_fresh_loaders": True, "shuffled": True}, "splits": {}}
    for split in ("train", "val"):
        settings = {"batch_size": 16, "seed": 42, "num_workers": 0, "pin_memory": True,
                    "persistent_workers": False, "shuffle": False, "drop_last": False}
        batches = []
        for index in range(2):
            rows = [{"split": split, "matrix_row": row, "image_id": f"{split}_{row}", "class_id": 3}
                    for row in range(index * 16, index * 16 + 16)]
            batches.append({"batch_index": index, "rows": rows, "labels_before": [3] * 16, "labels_roundtrip": [3] * 16,
                            "device": device, "pinned": True, "finite": True, "labels_in_bounds": True,
                            "cpu_images_sha256": digest, "roundtrip_images_sha256": digest,
                            "cpu_tensor_contract": {"image_shape": [16, 3, 224, 224], "label_shape": [16],
                                                    "image_dtype": "torch.float32", "label_dtype": "torch.int64"}})
        reports["data_transfer"]["splits"][split] = {"settings": settings, "batches": batches, "non_blocking": True,
                                                   "cuda_synchronized": True}
    return reports


class ReadinessTests(unittest.TestCase):
    def test_optional_segmentation_failures_do_not_block_classification(self):
        reports = synthetic_evidence()
        result = derive_readiness(reports)
        self.assertEqual(result["classification_fp32"]["status"], "PASS")
        self.assertEqual(result["classification_fp16_amp"]["status"], "PASS")
        self.assertEqual(result["future_semantic_dependencies"]["status"], "BLOCKED")
        self.assertEqual(result["future_instance_dependencies_and_operators"]["status"], "BLOCKED")
        self.assertEqual(result["optional_bf16"]["status"], "UNSUPPORTED")

    def test_segmentation_environment_pass_cannot_override_approval(self):
        reports = synthetic_evidence()
        passed = {"status": "PASS"}
        reports["optional_dependencies"] = {"segmentation-models-pytorch": passed, "pycocotools": passed}
        reports["operators"] = {device: {"nms": passed, "roi_align": passed} for device in ("cpu", "cuda")}
        result = derive_readiness(reports)
        self.assertEqual(result["future_semantic_dependencies"]["status"], "PASS")
        self.assertEqual(result["future_instance_dependencies_and_operators"]["status"], "PASS")
        self.assertEqual(result["segmentation_policy_approval"], "PENDING")
        self.assertFalse(result["training_or_evaluation_authorized_for_segmentation"])

    def test_fp16_failure_does_not_block_fp32(self):
        reports = synthetic_evidence()
        reports["amp"]["fp16"] = {"status": "FAIL"}
        result = derive_readiness(reports)
        self.assertEqual(result["classification_fp32"]["status"], "PASS")
        self.assertEqual(result["classification_fp16_amp"]["status"], "BLOCKED")

    def test_cpu_only_never_passes_even_with_mocked_success_elsewhere(self):
        reports = synthetic_evidence()
        reports["environment"]["cuda"].update(status="BLOCKED", available=False)
        result = derive_readiness(reports)
        self.assertEqual(result["gpu_runtime"]["status"], "BLOCKED")
        self.assertEqual(result["classification_fp32"]["status"], "BLOCKED")

    def test_missing_gpu_memory_blocks_readiness(self):
        reports = synthetic_evidence()
        reports["environment"]["cuda"]["devices"][0]["memory"]["free_bytes"] = None
        self.assertIn("gpu_identity_and_memory", derive_readiness(reports)["gpu_runtime"]["blockers"])

    def test_imports_alone_and_incomplete_regressions_do_not_pass(self):
        reports = synthetic_evidence()
        reports["cuda_operations"]["fp32"] = {"status": "PASS"}
        reports["regression_tests"]["skipped"] = 1
        result = derive_readiness(reports)
        self.assertIn("fp32_compute_and_autograd", result["classification_fp32"]["blockers"])
        self.assertIn("regression_tests", result["classification_fp32"]["blockers"])

    def test_transfer_requires_both_splits_hash_equality_and_test_rejection(self):
        for change in ("missing_val", "changed_pixels", "changed_label", "test_opened"):
            with self.subTest(change=change):
                reports = synthetic_evidence()
                transfer = reports["data_transfer"]
                if change == "missing_val":
                    del transfer["splits"]["val"]
                elif change == "changed_pixels":
                    transfer["splits"]["val"]["batches"][0]["roundtrip_images_sha256"] = "b" * 64
                elif change == "changed_label":
                    transfer["splits"]["train"]["batches"][0]["labels_roundtrip"][0] = 4
                else:
                    transfer["default_test_access_rejected"] = False
                self.assertEqual(derive_readiness(reports)["classification_data_transfer"]["status"], "BLOCKED")

    def test_missing_report_is_incomplete(self):
        reports = synthetic_evidence()
        del reports["data_transfer"]
        self.assertEqual(derive_readiness(reports)["status"], "INCOMPLETE")
        self.assertEqual(derive_readiness(reports)["classification_fp32"]["status"], "BLOCKED")


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.run = GPUVerificationRun(self.root)

    def populate(self, storage=True):
        reports = synthetic_evidence()
        reports["storage"] = self.run.check_storage() if storage else {"status": "FAIL"}
        for name, report in reports.items():
            self.run.write(name, report)
        (self.run.directory / "regression_tests.txt").write_text("Synthetic test fixture\n", encoding="utf-8")

    def test_persistence_readback_and_marker_fingerprint(self):
        self.populate()
        returned = self.run.finish()
        self.assertEqual(returned, verify_gpu_evidence(self.run.directory, returned["completion_sha256"]))
        self.assertEqual(returned["verified_evidence_files"], 16)
        with self.assertRaisesRegex(ValueError, "completion SHA-256 mismatch"):
            verify_gpu_evidence(self.run.directory, "0" * 64)

    def test_changed_report_and_storage_probe_are_rejected(self):
        self.populate()
        self.run.finish()
        for name in ("amp.json", "storage_probe.bin"):
            with self.subTest(name=name):
                target = self.run.directory / name
                original = target.read_bytes()
                target.write_bytes(original + b"corruption")
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    verify_gpu_evidence(self.run.directory)
                target.write_bytes(original)

    def test_unsealed_or_failed_run_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            verify_gpu_evidence(self.run.directory)
        self.populate()
        self.run.write("failure", {"status": "INCOMPLETE"})
        with self.assertRaisesRegex(ValueError, "unexpected"):
            self.run.finish()

    def test_incomplete_reports_cannot_be_sealed(self):
        self.populate()
        (self.run.directory / "data_transfer.json").unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.run.finish()
        self.assertFalse((self.run.directory / "completion.json").exists())

    def test_storage_failure_can_be_sealed_with_blocked_readiness(self):
        self.populate(storage=False)
        result = self.run.finish()
        self.assertEqual(result["readiness"]["persistent_storage"]["status"], "BLOCKED")
        self.assertEqual(result["readiness"]["classification_fp32"]["status"], "BLOCKED")

    def test_metadata_reseal_cannot_change_derived_readiness(self):
        self.populate(storage=False)
        self.run.finish()
        from milestone2.files import sha256_file

        marker = self.run.directory / "completion.json"
        readiness = self.run.directory / "readiness.json"
        summary = deepcopy(read_json(readiness))
        summary["classification_fp32"]["status"] = "PASS"
        readiness.unlink()
        write_json(readiness, summary)
        seal = read_json(marker)
        seal["files_sha256"]["readiness.json"] = sha256_file(readiness)
        marker.unlink()
        write_json(marker, seal)
        with self.assertRaisesRegex(ValueError, "readiness differs"):
            verify_gpu_evidence(self.run.directory)

    def test_new_run_preserves_previous_storage_probe(self):
        self.populate()
        new = GPUVerificationRun(self.root)
        self.assertNotEqual(new.directory, self.run.directory)
        self.assertFalse((new.directory / "storage_probe.bin").exists())
        self.assertTrue((self.run.directory / "storage_probe.bin").is_file())

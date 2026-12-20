"""Verify the Phase 2 evidence inventory, scope and readiness seal."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from milestone2.training_evidence import REQUIRED_REPORTS, TrainingVerificationRun, verify_run


class TrainingEvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_cpu_only_run_is_sealed_partial_with_no_test_usage(self):
        run = TrainingVerificationRun(self.root, verify_cuda=False, verify_amp=False)
        for name in REQUIRED_REPORTS:
            run.write(name, {"status": "PASS"})
        result = run.finish()
        self.assertEqual(result["readiness"]["status"], "PARTIAL")
        self.assertEqual(result["readiness"]["scope"]["actual_test_tensors_loaded"], 0)
        self.assertEqual(verify_run(run.directory, result["completion_sha256"]), result)
        with self.assertRaises(ValueError):
            run.write("late_report", {})

    def test_nested_persistent_checkpoint_changes_break_seal(self):
        run = TrainingVerificationRun(self.root, verify_cuda=True, verify_amp=True)
        nested = run.directory / "synthetic_checkpoints" / "trial"
        nested.mkdir(parents=True)
        checkpoint = nested / "checkpoint.pt"
        checkpoint.write_bytes(b"original")
        status = run.finish()
        self.assertIn("cuda_fp32", status["readiness"]["blockers"])
        self.assertEqual(status["readiness"]["status"], "BLOCKED")
        checkpoint.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            verify_run(run.directory)

    def test_profile_and_independent_digest_validation(self):
        with self.assertRaises(ValueError):
            TrainingVerificationRun(self.root, verify_cuda=False, verify_amp=True)
        run = TrainingVerificationRun(self.root, verify_cuda=True, verify_amp=True)
        for name in (*REQUIRED_REPORTS, "cuda_fp32", "cuda_amp"):
            run.write(name, {"status": "PASS"})
        sealed = run.finish()
        self.assertEqual(sealed["readiness"]["status"], "PASS")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            verify_run(run.directory, "a" * 64)

    def test_stage_failure_keeps_specific_error(self):
        run = TrainingVerificationRun(self.root, verify_cuda=False, verify_amp=False)
        report = run.stage("example", lambda: 1 / 0)
        self.assertEqual(report["error_type"], "ZeroDivisionError")
        self.assertTrue((run.directory / "example.json").is_file())

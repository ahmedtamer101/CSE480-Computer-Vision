from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from milestone2 import gpu_environment as env
from milestone2.gpu_pipeline import reject_default_test_access


def fake_torch(available=True):
    cuda = Mock()
    cuda.is_available.return_value = available
    cuda.device_count.return_value = int(available)
    cuda.get_device_name.return_value = "Mock GPU"
    cuda.get_device_capability.return_value = (8, 6)
    cuda.mem_get_info.return_value = (100, 120)
    cuda.memory_allocated.return_value = 3
    cuda.memory_reserved.return_value = 7
    cudnn = Mock(enabled=True)
    cudnn.is_available.return_value = True
    cudnn.version.return_value = 90500
    return SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="12.8" if available else None),
                           backends=SimpleNamespace(cudnn=cudnn), float16="fp16", bfloat16="bf16")


class EnvironmentTests(unittest.TestCase):
    def test_report_schema_and_missing_drive(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(env, "inventory", return_value=({}, {})), \
                patch.object(env.shutil, "which", return_value=None):
            disk = Path(temp)
            _, report = env.inspect_environment(disk, {"missing": disk / "absent"})
        self.assertEqual(report["schema"], 1)
        self.assertEqual(set(report), {"schema", "python_version", "operating_system", "architecture", "cpu_count",
                                      "host_ram", "disk", "drive_paths", "dependencies", "cuda", "nvidia_driver"})
        self.assertEqual(report["disk"]["status"], "PASS")
        self.assertFalse(report["drive_paths"]["missing"]["directory_available"])

    def test_cpu_only_and_missing_torch_block_cuda(self):
        for torch in (None, fake_torch(False)):
            with self.subTest(torch_loaded=torch is not None):
                report = env.cuda_report(torch)
                self.assertEqual(report["status"], "BLOCKED")
                self.assertIsNone(report["selected_device"])
                self.assertTrue(all(check["status"] == "BLOCKED" for check in env.run_cuda_checks(torch, report).values()))

    def test_gpu_availability_exception_is_reported(self):
        torch = fake_torch()
        torch.cuda.is_available.side_effect = RuntimeError("driver initialization failed")
        report = env.cuda_report(torch)
        self.assertEqual(report["status"], "FAIL")
        self.assertIn("driver initialization failed", report["reason"])
        self.assertIsNone(report["selected_device"])

    def test_mocked_gpu_identity_and_memory(self):
        torch = fake_torch()
        report = env.cuda_report(torch)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["torch_cuda_build"], "12.8")
        self.assertEqual(report["selected_device"], "cuda:0")
        gpu, = report["devices"]
        self.assertEqual((gpu["name"], gpu["compute_capability"]), ("Mock GPU", [8, 6]))
        self.assertEqual([gpu["memory"][field] for field in env.MEMORY_FIELDS], [120, 100, 3, 7])

    def test_memory_error_keeps_allocator_observations(self):
        torch = fake_torch()
        torch.cuda.mem_get_info.side_effect = RuntimeError("memory unavailable")
        memory = env.gpu_memory(torch.cuda, 0)
        self.assertEqual(memory["status"], "FAIL")
        self.assertIsNone(memory["total_bytes"])
        self.assertEqual(memory["allocated_bytes"], 3)

    def test_optional_import_absence(self):
        with patch.object(env.importlib, "import_module", side_effect=ModuleNotFoundError("optional dependency missing")):
            modules, report = env.inventory(env.OPTIONAL_IMPORTS)
        self.assertFalse(modules)
        self.assertEqual(set(report), set(env.OPTIONAL_IMPORTS))
        self.assertTrue(all(row["error_type"] == "ModuleNotFoundError" for row in report.values()))

    def test_missing_driver_command(self):
        with patch.object(env.shutil, "which", return_value=None), patch.object(env.subprocess, "run") as command:
            self.assertEqual(env.driver_report()["status"], "UNAVAILABLE")
        command.assert_not_called()

    def test_driver_cuda_banner_reported_separately(self):
        with patch.object(env.shutil, "which", return_value="nvidia-smi"), patch.object(
            env.subprocess, "run", side_effect=[SimpleNamespace(stdout="0, Mock GPU, 500.01, 512, [N/A]\n"),
                                               SimpleNamespace(stdout="CUDA Version: 13.0")],
        ):
            report = env.driver_report()
        self.assertEqual(report["driver_reported_cuda_version"], "13.0")
        self.assertIsNone(report["devices"][0]["free_mib"])
        self.assertNotIn("torch_cuda_build", report)

    def test_probe_failure_is_preserved(self):
        with patch.object(env, "float32_cuda", side_effect=RuntimeError("invalid synthetic kernel")), \
                patch.object(env, "cudnn_conv", return_value={}), patch.object(env, "mixed_precision", return_value={}), \
                patch.object(env, "bf16_native_support", return_value=False):
            torch = fake_torch()
            report = env.run_cuda_checks(torch, env.cuda_report(torch))
        self.assertEqual(report["fp32"], {"status": "FAIL", "error_type": "RuntimeError", "reason": "invalid synthetic kernel"})

    def test_amp_failure_is_independent_and_bf16_optional(self):
        with patch.object(env, "float32_cuda", return_value={}), patch.object(env, "cudnn_conv", return_value={}), \
                patch.object(env, "mixed_precision", side_effect=RuntimeError("GradScaler failed")), \
                patch.object(env, "bf16_native_support", return_value=False):
            torch = fake_torch()
            report = env.run_cuda_checks(torch, env.cuda_report(torch))
        self.assertEqual((report["fp32"]["status"], report["fp16"]["status"], report["bf16"]["status"]),
                         ("PASS", "FAIL", "UNSUPPORTED"))

    def test_scaler_interface_falls_back_to_legacy_when_modern_is_absent(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(amp=SimpleNamespace(GradScaler=Mock())))
        _, interface = env._grad_scaler(torch)
        self.assertEqual(interface, "torch.cuda.amp.GradScaler")
        torch.cuda.amp.GradScaler.assert_called_once_with(init_scale=16.)

    def test_operator_checks_isolate_failures(self):
        with patch.object(env, "_nms", side_effect=RuntimeError("NMS unavailable")), \
                patch.object(env, "_roi_align", return_value={"shape": [1, 1, 2, 2]}):
            report = env.run_operator_checks(object(), object(), None)
        self.assertEqual(report["cpu"]["nms"]["status"], "FAIL")
        self.assertEqual(report["cpu"]["roi_align"]["status"], "PASS")
        self.assertEqual(report["cuda"]["roi_align"]["status"], "BLOCKED")

    def test_default_test_access_probe_never_indexes_dataset(self):
        dataset = Mock(side_effect=PermissionError("TEST access gate"))
        verified, config = object(), object()
        self.assertTrue(reject_default_test_access(dataset, verified, config))
        dataset.assert_called_once_with(verified, "test", config)

    def test_default_test_access_probe_rejects_regression(self):
        with self.assertRaisesRegex(RuntimeError, "unexpected|opened without"):
            reject_default_test_access(Mock(), object(), object())


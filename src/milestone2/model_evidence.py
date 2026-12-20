"""Exclusive model verification reports, a successful-only seal and independent readback."""

from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from threading import RLock
from time import perf_counter
import unittest
from uuid import uuid4

from .files import read_json, regular_file, sha256_file, write_json


RUN_ID = re.compile(r"models-\d{8}T\d{6}Z-[0-9a-f]{12}")
ARCHITECTURES = ("resnet50", "vit_b_16", "efficientnet_b0")
REQUIRED = ("source", "environment", "prior", "dataset", "weights", *ARCHITECTURES, "regression")
REGRESSION_CASES = 183


def regression_report(source, log):
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(Path(source) / "tests/milestone2"), pattern="test_*.py")
    start = perf_counter()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    elapsed = perf_counter() - start
    with Path(log).open("x", encoding="utf-8", newline="\n") as output:
        output.write(stream.getvalue())
    failed, errors, skipped = len(result.failures), len(result.errors), len(result.skipped)
    expected_failures, unexpected = len(result.expectedFailures), len(result.unexpectedSuccesses)
    passed = result.testsRun - failed - errors - skipped - expected_failures - unexpected
    return {"status": "PASS" if passed == result.testsRun == REGRESSION_CASES else "FAIL",
            "discovered": result.testsRun, "expected": REGRESSION_CASES, "passed": passed, "failures": failed,
            "errors": errors, "skipped": skipped, "expected_failures": expected_failures,
            "unexpected_successes": unexpected, "seconds": elapsed,
            "skip_reasons": [{"test": str(test), "reason": reason} for test, reason in result.skipped]}


def _inventory(directory):
    entries = {}
    for path in sorted(directory.iterdir()):
        if path.resolve() != path or not regular_file(path):
            raise ValueError(f"Unexpected evidence entry: {path}")
        if path.name != "completion.json":
            entries[path.name] = {"size": path.stat().st_size, "sha256": sha256_file(path)}
    return entries


def _validate_reports(directory):
    records = {name: read_json(directory / f"{name}.json") for name in REQUIRED}
    if any(report["status"] != "PASS" for report in records.values()):
        raise ValueError("All required reports must pass")
    tests = records["regression"]
    if (tests["discovered"] != REGRESSION_CASES or tests["passed"] != REGRESSION_CASES
            or any(tests[key] for key in ("failures", "errors", "skipped", "expected_failures", "unexpected_successes"))):
        raise ValueError("A complete passing regression report is required")
    for name in ARCHITECTURES:
        report = records[name]
        inspection = report["inspection"]
        model = inspection["model"]
        loaded = model["weight_file"]
        if (report["architecture"] != name or not model["pretrained_loaded"] or not loaded
                or loaded != records["weights"]["verified_cache"][name]
                or inspection["output_shape"] != [1, 37]
                or report["real_training_performed"] or not report["smoke_models_discarded"]
                or any(report[key] != 0 for key in ("actual_test_tensors_loaded", "actual_test_metrics_computed"))):
            raise ValueError(f"Pretrained model provenance or execution scope differs for {name}")
        if (not report["fp16_feasibility"] or report["fp16_feasibility"][-1]["effective_batch_size"] != 16
                or report["fp16_feasibility"][-1]["peak_allocated_bytes"] is None
                or not records["dataset"]["default_test_access_rejected"]):
            raise ValueError(f"Missing FP16 feasibility or TEST isolation evidence for {name}")
        for step in (report["fp32"], report["small_fp16"], report["fp16_feasibility"][-1]):
            if (step["status"] != "PASS" or step["optimizer_updates"] != 1
                    or not all(step[key] for key in ("frozen_parameters_unchanged", "frozen_batchnorm_unchanged",
                                                     "validation_model_state_unchanged"))):
                raise ValueError(f"Missing successful bounded optimizer verification for {name}")
    return {"status": "PASS", "pretrained_architectures": list(ARCHITECTURES), "regression_passed": tests["passed"],
            "actual_test_tensors_loaded": 0, "actual_test_metrics_computed": 0,
            "real_training_performed": False, "segmentation_approval": "PENDING"}


class ModelVerificationRun:
    def __init__(self, project):
        project = Path(project).absolute()
        parent = project / "model_verification"
        if not project.is_dir() or parent.resolve() != parent:
            raise ValueError("Choose the direct project-owned Milestone 2 Drive directory")
        parent.mkdir(exist_ok=True)
        time = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.directory = parent / f"models-{time}-{uuid4().hex[:12]}"
        self.directory.mkdir()
        self._lock = RLock()
        self._active_stage = None
        write_json(self.directory / "started.json", {"schema": 1, "run_id": self.directory.name,
                                                    "started_utc": datetime.now(timezone.utc).isoformat()})

    def assert_open(self):
        if (self.directory / "completion.json").exists() or (self.directory / "completion.json").is_symlink():
            raise ValueError("This run is sealed. Restart the runtime to create a new verification run.")
        if (self.directory / "failure.json").exists():
            raise ValueError("This run contains failure evidence. Restart the runtime to create a new run.")

    @contextmanager
    def stage(self, name):
        with self._lock:
            self.assert_open()
            path = self.directory / f"{name}.json"
            if self._active_stage is not None or name not in REQUIRED or path.exists() or path.is_symlink():
                raise ValueError(f"Unavailable verification stage: {name}")
            self._active_stage = name
            report = {}
            try:
                yield report
                if not report:
                    raise ValueError("Stage did not produce a report")
                write_json(path, report)
                if report.get("status") != "PASS":
                    raise RuntimeError(f"See the saved {name} report")
            except BaseException as error:
                write_json(self.directory / "failure.json",
                           {"stage": name, "error_type": type(error).__name__, "reason": str(error)})
                raise
            finally:
                self._active_stage = None

    def finish(self):
        with self._lock:
            self.assert_open()
            if self._active_stage is not None:
                raise ValueError("A verification stage is still active")
            inventory = _inventory(self.directory)
            if set(inventory) != _expected_files():
                raise ValueError("Complete every stage, including the regression suite, before sealing")
            readiness = _validate_reports(self.directory)
            marker = {"schema": 1, "run_id": self.directory.name, "readiness": readiness, "files": inventory,
                      "completed_utc": datetime.now(timezone.utc).isoformat()}
            write_json(self.directory / "completion.json", marker)
            return verify_model_evidence(self.directory)


def _expected_files():
    return {"started.json", "regression.txt", *(f"{name}.json" for name in REQUIRED)}


def verify_model_evidence(directory, expected_sha256=None):
    directory = Path(directory).absolute()
    marker = directory / "completion.json"
    if directory.resolve() != directory or not RUN_ID.fullmatch(directory.name) or not regular_file(marker):
        raise ValueError("Choose a direct sealed model verification directory")
    raw = marker.read_bytes()
    digest = sha256(raw).hexdigest()
    record = json.loads(raw)
    inventory = _inventory(directory)
    if ((expected_sha256 is not None and digest != expected_sha256) or record["schema"] != 1
            or record["run_id"] != directory.name or record["files"] != inventory
            or set(inventory) != _expected_files() or record["readiness"] != _validate_reports(directory)):
        raise ValueError("Model evidence completion, inventory or readiness differs")
    return {"directory": str(directory), "completion_sha256": digest, "verified_files": len(inventory),
            **record["readiness"]}

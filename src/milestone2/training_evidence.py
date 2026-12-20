"""Write and independently verify an append-only Phase 2 notebook evidence run."""

from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import unittest
from uuid import uuid4

from .files import read_json, regular_file, sha256_file, write_json


RUN_ID = re.compile(r"phase2-\d{8}T\d{6}Z-[0-9a-f]{12}")
PHASE1_CASES = 123
PHASE2_CASES = 33
REQUIRED_REPORTS = ("source", "prior", "phase1d_readback", "environment", "cpu_demo", "metrics", "stopping",
                    "recovery", "persistence", "regression")


def _status(directory, name):
    path = directory / f"{name}.json"
    return read_json(path).get("status", "UNKNOWN") if regular_file(path) else "MISSING"


def derive_readiness(directory):
    protocol = read_json(directory / "started.json")
    statuses = {name: _status(directory, name) for name in (*REQUIRED_REPORTS, "cuda_fp32", "cuda_amp")}
    required = list(REQUIRED_REPORTS)
    if protocol["verify_cuda"]:
        required.append("cuda_fp32")
    if protocol["verify_amp"]:
        required.append("cuda_amp")
    blockers = [name for name in required if statuses[name] != "PASS"]
    status = "BLOCKED" if blockers else "PASS" if protocol["verify_cuda"] and protocol["verify_amp"] else "PARTIAL"
    return {"phase": "2", "status": status, "blockers": blockers, "reports": statuses,
            "profile": {"cuda_requested": protocol["verify_cuda"], "fp16_requested": protocol["verify_amp"]},
            "scope": {"optimization_data": "synthetic", "planned_architectures_initialized": 0,
                      "actual_test_tensors_loaded": 0, "actual_test_metrics_computed": 0,
                      "segmentation_policy_approval": "PENDING"}}


def _inventory(directory):
    records = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"Unsafe evidence path: {path}")
        if path == directory / "completion.json" or path.is_dir():
            continue
        if not regular_file(path):
            raise ValueError(f"Unexpected evidence entry: {path}")
        records[path.relative_to(directory).as_posix()] = {"size": path.stat().st_size, "sha256": sha256_file(path)}
    return records


class TrainingVerificationRun:
    def __init__(self, milestone_root, *, verify_cuda, verify_amp):
        milestone_root = Path(milestone_root).absolute()
        parent = milestone_root / "training_engine_verification"
        if (type(verify_cuda) is not bool or type(verify_amp) is not bool or (verify_amp and not verify_cuda)
                or not milestone_root.is_dir() or parent.resolve() != parent):
            raise ValueError("Use a direct Milestone 2 directory and a valid CUDA/FP16 profile")
        parent.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.directory = parent / f"phase2-{stamp}-{uuid4().hex[:12]}"
        self.directory.mkdir()
        self.write("started", {"schema": 1, "run_id": self.directory.name, "status": "STARTED",
                               "verify_cuda": verify_cuda, "verify_amp": verify_amp})

    def write(self, name, report):
        if not name.isidentifier() or (self.directory / "completion.json").exists():
            raise ValueError("Use an identifier in an unsealed evidence run")
        write_json(self.directory / f"{name}.json", report)
        return report

    def stage(self, name, action):
        try:
            report = action()
        except Exception as error:
            report = {"status": "FAIL", "error_type": type(error).__name__, "reason": str(error)}
        return self.write(name, report)

    def finish(self):
        readiness = self.write("readiness", derive_readiness(self.directory))
        self.write("completion", {"schema": 1, "phase": "2", "run_id": self.directory.name,
                                  "status": "COMPLETE", "readiness": readiness["status"],
                                  "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                                  "files": _inventory(self.directory)})
        return verify_run(self.directory)


def verify_run(directory, expected_sha256=None):
    directory = Path(directory).absolute()
    marker = directory / "completion.json"
    if directory.resolve() != directory or not RUN_ID.fullmatch(directory.name) or not regular_file(marker):
        raise ValueError("Phase 2 run is incomplete or uses an unsafe path")
    raw = marker.read_bytes()
    completion_sha256 = sha256(raw).hexdigest()
    completion = json.loads(raw)
    if ((expected_sha256 is not None and completion_sha256 != expected_sha256) or completion["schema"] != 1
            or completion["phase"] != "2" or completion["status"] != "COMPLETE"
            or completion["run_id"] != directory.name or completion["files"] != _inventory(directory)):
        raise ValueError("Phase 2 evidence completion or fingerprint differs")
    readiness = derive_readiness(directory)
    if readiness != read_json(directory / "readiness.json") or completion["readiness"] != readiness["status"]:
        raise ValueError("Phase 2 readiness differs from verified reports")
    return {"directory": str(directory), "completion_sha256": completion_sha256,
            "verified_files": len(completion["files"]), "readiness": readiness}


def regression_tests(source, output):
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(Path(source) / "tests/milestone2"), pattern="test_*.py")
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    with Path(output).open("x", encoding="utf-8", newline="\n") as file:
        file.write(stream.getvalue())
    expected = PHASE1_CASES + PHASE2_CASES
    failures, errors, skipped = len(result.failures), len(result.errors), len(result.skipped)
    unx, exp = len(result.unexpectedSuccesses), len(result.expectedFailures)
    passed = result.testsRun - failures - errors - skipped - unx - exp
    return {"status": "PASS" if passed == result.testsRun == expected else "FAIL",
            "discovered": result.testsRun, "expected": expected, "passed": passed, "failures": failures,
            "errors": errors, "skipped": skipped, "expected_failures": exp, "unexpected_successes": unx,
            "skip_reasons": [{"test": str(test), "reason": reason} for test, reason in result.skipped]}

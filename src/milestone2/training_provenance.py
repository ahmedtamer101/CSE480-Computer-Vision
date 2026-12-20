"""Verify the pinned Phase 1D Colab evidence and its linkage to the earlier runs."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .classification_provenance import AUDIT_COMPLETION_SHA256
from .files import read_json, sha256_file
from .gpu_evidence import verify_gpu_evidence
from .training_config import PREPROCESSING_SHA256


PHASE1D_RUN_ID = "phase1d-20261211T182139Z-e55d49667780"
PHASE1D_COMPLETION_SHA256 = "7717b26ee528179a1e1bbdde42bf36347b65df7703e5f41a82e30bbe6a5da049"
PHASE1D_ZIP_SHA256 = "b110f948c4ac8eb2914eac5a6f4281d956d28bcbd63978d42f798172b8df357a"
PHASE1D_ZIP_SIZE = 19471
PHASE1D_SOURCE_SHA256 = "11942c4b8f21498029098d26464ff4c1d521d80d57bef6d4f5780cb79d7c7f4f"
PHASE1C_COMPLETION_SHA256 = "3357c62bb994c4a0cfcad59e4dd813191b139c99a72ef6f345f8f15323cfb5a6"


def verify_phase1d(directory):
    directory = Path(directory).absolute()
    if directory.name != PHASE1D_RUN_ID:
        raise ValueError("Expected the pinned Phase 1D run directory")
    report = verify_gpu_evidence(directory, PHASE1D_COMPLETION_SHA256)
    readiness = report["readiness"]
    tests = read_json(directory / "regression_tests.json")
    transfer = read_json(directory / "data_transfer.json")
    source = read_json(directory / "source.json")
    environment = read_json(directory / "environment.json")
    previous = read_json(directory / "previous_evidence.json")
    if (report["verified_evidence_files"] != 16 or source["bundle_sha256"] != PHASE1D_SOURCE_SHA256
            or tests["discovered"] != 123 or tests["passed"] != 123
            or any(tests[key] for key in ("errors", "failures", "skipped"))
            or previous["phase1b2"]["completion_sha256"] != AUDIT_COMPLETION_SHA256
            or previous["phase1c"]["completion_sha256"] != PHASE1C_COMPLETION_SHA256
            or previous["phase1c"]["preprocessing_sha256"] != PREPROCESSING_SHA256
            or transfer["actual_test_tensors_loaded"] != 0
            or any(readiness[key]["status"] != "PASS" for key in (
                "classification_fp32", "classification_fp16_amp", "classification_data_transfer", "persistent_storage"))
            or any(readiness["execution_scope"][key] is not False for key in (
                "model_initialized", "model_training", "model_inference"))):
        raise ValueError("Prior Phase 1D regression, capability, scope or source evidence differs")
    return {**report, "status": "PASS", "prior_source_sha256": source["bundle_sha256"], "tests": tests,
            "historic_environment": environment, "actual_test_tensors_loaded": 0,
            "prior_readback_record": read_json(directory / "storage.json")["fresh_runtime_readback"]}


def verify_phase1d_zip(path, staging):
    payload = Path(path).read_bytes()
    if len(payload) != PHASE1D_ZIP_SIZE or sha256(payload).hexdigest() != PHASE1D_ZIP_SHA256:
        raise ValueError("Pinned Phase 1D evidence ZIP size or SHA-256 mismatch")
    with TemporaryDirectory(prefix="phase1d-readback-", dir=staging) as workspace, ZipFile(BytesIO(payload)) as archive:
        prefix = PHASE1D_RUN_ID + "/"
        names = archive.namelist()
        if (len(names) != len(set(names)) or any(not name.startswith(prefix)
                                                or not name.removeprefix(prefix).replace(".", "").replace("_", "").isalnum()
                                                for name in names)):
            raise ValueError("Unexpected Phase 1D evidence ZIP paths")
        directory = Path(workspace) / PHASE1D_RUN_ID
        directory.mkdir()
        for name in names:
            with (directory / name.removeprefix(prefix)).open("xb") as stream:
                stream.write(archive.read(name))
        report = verify_phase1d(directory)
    report.pop("directory")
    return {**report, "zip_sha256": PHASE1D_ZIP_SHA256, "zip_size": PHASE1D_ZIP_SIZE}


def verify_training_preprocessing(source):
    from .classification_config import PREPROCESSING_PATH, load_preprocessing

    load_preprocessing(source)
    observed = sha256_file(Path(source) / PREPROCESSING_PATH)
    if observed != PREPROCESSING_SHA256:
        raise ValueError("Phase 1C preprocessing fingerprint differs")
    return observed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_zip", type=Path)
    parser.add_argument("--staging", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify_phase1d_zip(args.evidence_zip, args.staging), indent=2))

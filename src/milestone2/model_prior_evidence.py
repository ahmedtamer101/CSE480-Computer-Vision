"""Read back the authoritative training-engine evidence without loading tensors."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

from .training_evidence import verify_run
from .training_provenance import PHASE1D_COMPLETION_SHA256


RUN_ID = "phase2-20261211T202912Z-193fea926d5a"
COMPLETION_SHA256 = "3929b64aa416e22fdcf5b285f274d5e856ac4139f529543610486a76eac25c99"
ZIP_SHA256 = "de2de295e02652560a6639934c4869a146b8ce79deb3e7b72c0dadca63ef0a1e"
ZIP_SIZE = 116284
SOURCE_SHA256 = "9cb2f28ef9f2ab847bb81607ce773de52ff6941c33c17b10184bf2a0e6d51e26"


def _summarize(read, count, readiness):
    def report(name):
        return json.loads(read(f"{name}.json"))

    regression = report("regression")
    match = re.search(rb"(?m)^Ran 156 tests in ([0-9.]+)s\r?\n\r?\nOK\s*\Z", read("regression.txt"))
    environment = report("environment")
    gpu = environment["nvidia_driver"]["devices"][0]
    scope = readiness["scope"]
    recovery = report("recovery")
    if (count != 28 or readiness["status"] != "PASS" or len(readiness["reports"]) != 12
            or set(readiness["reports"].values()) != {"PASS"}
            or any(report(name)["status"] != "PASS" for name in readiness["reports"])
            or any(scope[field] != 0 for field in ("actual_test_tensors_loaded", "actual_test_metrics_computed",
                                                   "planned_architectures_initialized"))
            or scope["segmentation_policy_approval"] != "PENDING"
            or report("source")["source_bundle_sha256"] != SOURCE_SHA256
            or regression["discovered"] != 156 or regression["passed"] != 156 or not match
            or any(regression[key] for key in ("failures", "errors", "skipped", "expected_failures",
                                               "unexpected_successes"))
            or report("phase1d_readback")["independent_readback"] != "PASS"
            or report("phase1d_readback")["completion_sha256"] != PHASE1D_COMPLETION_SHA256
            or not report("phase1d_readback")["fresh_runtime_declared"]
            or recovery["comparison"] != "exact except timing" or not all(recovery["comparisons"].values())
            or not report("persistence")["integrity"]["files"]):
        raise ValueError("The authoritative training-engine evidence failed a readiness check")
    return {"status": "PASS", "run_id": RUN_ID, "completion_sha256": COMPLETION_SHA256,
            "source_sha256": SOURCE_SHA256, "verified_files": count, "passing_reports": len(readiness["reports"]),
            "regression": regression, "regression_seconds": float(match[1]), "scope": scope,
            "gpu": gpu, "python": environment["python_version"],
            "torch": environment["dependencies"]["torch"]["version"],
            "torchvision": environment["dependencies"]["torchvision"]["version"],
            "cuda_checks": environment["current_cuda_checks"], "phase1d_independent_readback": "PASS",
            "checkpoint_persistence": "PASS", "recovery_comparisons": recovery["comparisons"]}


def verify_training_drive(directory):
    directory = Path(directory)
    if directory.name != RUN_ID:
        raise ValueError("Choose the authoritative training-engine run directory")
    result = verify_run(directory, COMPLETION_SHA256)
    return _summarize(lambda name: (directory / name).read_bytes(), result["verified_files"], result["readiness"])


def verify_training_zip(path, source_bundle):
    payload = Path(path).read_bytes()
    if (len(payload) != ZIP_SIZE or sha256(payload).hexdigest() != ZIP_SHA256
            or sha256(Path(source_bundle).read_bytes()).hexdigest() != SOURCE_SHA256):
        raise ValueError("The evidence ZIP or released training source differs from its pinned fingerprint")
    with ZipFile(BytesIO(payload)) as archive:
        prefix = RUN_ID + "/"

        def read(name):
            return archive.read(prefix + name)

        raw = read("completion.json")
        marker = json.loads(raw)
        if (sha256(raw).hexdigest() != COMPLETION_SHA256 or marker["run_id"] != RUN_ID
                or marker["status"] != "COMPLETE" or marker["readiness"] != "PASS"):
            raise ValueError("The authoritative completion marker differs")
        expected = {prefix + name for name in (*marker["files"], "completion.json")}
        if len(archive.namelist()) != len(expected) or set(archive.namelist()) != expected:
            raise ValueError("Unexpected, missing or duplicate evidence ZIP members")
        for name, record in marker["files"].items():
            data = read(name)
            if len(data) != record["size"] or sha256(data).hexdigest() != record["sha256"]:
                raise ValueError(f"Evidence member differs: {name}")
        return {**_summarize(read, len(marker["files"]), json.loads(read("readiness.json"))),
                "zip_bytes": ZIP_SIZE, "zip_sha256": ZIP_SHA256}

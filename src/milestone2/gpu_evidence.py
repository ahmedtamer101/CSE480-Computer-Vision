"""Persist Phase 1D stage reports and independently recompute sealed readiness."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from uuid import uuid4

from .files import read_json, regular_file, sha256_file, write_json
from .gpu_environment import MEMORY_FIELDS, REQUIRED_IMPORTS, blocked, probe, require


REPORTS = (
    "environment", "source", "previous_evidence", "cuda_operations", "amp", "operators", "optional_dependencies",
    "drive_archives", "cache", "data_transfer", "regression_tests", "storage",
)
REQUIRED_FILES = {f"{name}.json" for name in (*REPORTS, "started", "readiness")} | {"regression_tests.txt", "storage_probe.bin"}
RUN_ID = re.compile(r"phase1d-\d{8}T\d{6}Z-[0-9a-f]{12}")


def _pass(result):
    return result.get("status") == "PASS"


def _decision(gates):
    missing = [name for name, passed in gates.items() if not passed]
    return {"status": "PASS", "blockers": []} if not missing else {**blocked("Required checks did not pass"), "blockers": missing}


def transfer_passes(transfer):
    if (not _pass(transfer) or transfer.get("val_deterministic") is not True or
            transfer.get("default_test_access_rejected") is not True or transfer.get("actual_test_tensors_loaded") != 0 or
            transfer.get("train_sampler", {}).get("stable_across_fresh_loaders") is not True or
            transfer.get("train_sampler", {}).get("shuffled") is not True or
            set(transfer.get("splits", {})) != {"train", "val"}):
        return False
    for split, details in transfer["splits"].items():
        settings = details.get("settings", {})
        if (settings != {"batch_size": 16, "seed": 42, "num_workers": 0, "pin_memory": True,
                         "persistent_workers": False, "shuffle": False, "drop_last": False} or
                not details.get("non_blocking") or not details.get("cuda_synchronized") or
                len(details.get("batches", [])) != 2):
            return False
        for index, batch in enumerate(details["batches"]):
            rows = batch.get("rows", [])
            labels = batch.get("labels_before", [])
            digest = batch.get("cpu_images_sha256", "")
            if (batch.get("batch_index") != index or len(rows) != 16 or len(labels) != 16 or
                    batch.get("device") != transfer.get("device") or not batch.get("device", "").startswith("cuda:") or
                    not all(batch.get(flag) is True for flag in ("pinned", "finite", "labels_in_bounds")) or
                    not re.fullmatch(r"[0-9a-f]{64}", digest) or digest != batch.get("roundtrip_images_sha256") or
                    labels != batch.get("labels_roundtrip") or
                    batch.get("cpu_tensor_contract") != {"image_shape": [16, 3, 224, 224], "label_shape": [16],
                                                         "image_dtype": "torch.float32", "label_dtype": "torch.int64"} or
                    any(type(label) is not int or not 0 <= label < 37 for label in labels) or
                    any(row.get("split") != split or row.get("matrix_row") != index * 16 + offset or
                        not row.get("image_id") or row.get("class_id") != labels[offset]
                        for offset, row in enumerate(rows))):
                return False
        if len({row["image_id"] for batch in details["batches"] for row in batch["rows"]}) != 32:
            return False
    return True


def derive_readiness(reports):
    if set(reports) != set(REPORTS):
        return {"phase": "1D", "status": "INCOMPLETE", "classification_fp32": blocked("Missing stage reports"),
                "segmentation_policy_approval": "PENDING"}
    env = reports["environment"]
    cuda = env.get("cuda", {})
    devices = cuda.get("devices", [])
    selected = next((row for row in devices if f"cuda:{row['index']}" == cuda.get("selected_device")), {})
    memory = selected.get("memory", {})
    gpu = _decision({"cuda_available": _pass(cuda) and cuda.get("available") is True and bool(cuda.get("count")),
                     "gpu_identity_and_memory": bool(selected.get("name") and selected.get("compute_capability")) and
                     _pass(memory) and all(type(memory.get(field)) is int and memory[field] >= 0 for field in MEMORY_FIELDS)
                     and memory.get("total_bytes", 0) > 0})
    core = all(_pass(env.get("dependencies", {}).get(name, {})) for name in REQUIRED_IMPORTS)
    operations = reports["cuda_operations"].get("fp32", {})
    real_fp32 = (_pass(operations) and operations.get("device") == cuda.get("selected_device") and
                 all(operations.get(key) is True for key in ("cpu_to_cuda", "cuda_to_cpu", "finite", "autograd", "synchronized")))
    transfer = reports["data_transfer"]
    data = _decision({"gpu_runtime": _pass(gpu), "prior_evidence": _pass(reports["previous_evidence"]),
                      "cache_identity": _pass(reports["cache"]),
                      "train_val_transfer": transfer.get("device") == cuda.get("selected_device") and transfer_passes(transfer)})
    storage = _decision({"write_read_hash": _pass(reports["storage"]), "verified_archives": _pass(reports["drive_archives"])})
    regression = reports["regression_tests"]
    suite_passed = (_pass(regression) and type(regression.get("discovered")) is int and
                    regression["discovered"] >= 94 and regression.get("expected") == regression["discovered"] and
                    regression.get("passed") == regression["discovered"] and
                    all(regression.get(name) == 0 for name in ("failures", "errors", "skipped")))
    fp32 = _decision({"gpu_runtime": _pass(gpu), "required_imports": core, "source": _pass(reports["source"]),
                      "fp32_compute_and_autograd": real_fp32, "data_transfer": _pass(data),
                      "persistent_storage": _pass(storage), "regression_tests": suite_passed})
    amp = reports["amp"].get("fp16", {})
    fp16 = _decision({"classification_fp32": _pass(fp32), "fp16_amp": _pass(amp) and
                      amp.get("device") == cuda.get("selected_device") and
                      all(amp.get(key) is True for key in ("finite_output", "finite_gradient", "synthetic_update"))})
    optional = reports["optional_dependencies"]
    operators = reports["operators"]
    semantic = _decision({"required_imports": core, "segmentation_models_pytorch":
                          _pass(optional.get("segmentation-models-pytorch", {}))})
    instance = _decision({"required_imports": core, "pycocotools": _pass(optional.get("pycocotools", {})),
                          **{f"{kind}_{name}": _pass(operators.get(kind, {}).get(name, {}))
                             for kind in ("cpu", "cuda") for name in ("nms", "roi_align")}})
    return {"phase": "1D", "status": "COMPLETE", "gpu_runtime": gpu, "classification_fp32": fp32,
            "classification_fp16_amp": fp16, "optional_bf16": reports["amp"].get("bf16", blocked("No BF16 result")),
            "classification_data_transfer": data, "future_semantic_dependencies": semantic,
            "future_instance_dependencies_and_operators": instance, "persistent_storage": storage,
            "segmentation_policy_approval": "PENDING", "training_or_evaluation_authorized_for_segmentation": False,
            "execution_scope": {"model_initialized": False, "model_training": False, "model_inference": False,
                                "actual_test_tensors_loaded": 0}}


class GPUVerificationRun:
    def __init__(self, milestone_root):
        root = milestone_root / "environment_verification"
        require(milestone_root.is_dir() and root.resolve() == root, "Use a direct existing Milestone 2 Drive folder")
        root.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.directory = root / f"phase1d-{stamp}-{uuid4().hex[:12]}"
        self.directory.mkdir()
        self.write("started", {"schema": 1, "status": "STARTED", "run_id": self.directory.name})

    def write(self, name, result):
        require(name.isidentifier(), "Invalid evidence filename")
        write_json(self.directory / f"{name}.json", result)

    def check_storage(self):
        def write_and_reread():
            payload = f"CSE480 Phase 1D storage probe {self.directory.name}\n".encode()
            path = self.directory / "storage_probe.bin"
            with path.open("xb") as stream:
                stream.write(payload)
            digest = sha256(payload).hexdigest()
            require(path.read_bytes() == payload and sha256_file(path) == digest, "Drive evidence write/read/hash failed")
            return {"bytes": len(payload), "sha256": digest, "fresh_runtime_readback": "PENDING_INDEPENDENT_READBACK"}

        return probe(write_and_reread)

    def finish(self):
        present = {path.name for path in self.directory.iterdir()}
        # A readable failed run can be sealed even if the write probe itself failed.
        storage = read_json(self.directory / "storage.json")
        required = REQUIRED_FILES if _pass(storage) else REQUIRED_FILES - {"storage_probe.bin"}
        require(required - {"readiness.json"} <= present <= REQUIRED_FILES - {"readiness.json"},
                "Incomplete or unexpected Phase 1D evidence")
        readiness = derive_readiness(_reports(self.directory))
        self.write("readiness", readiness)
        self.write("completion", {"schema": 1, "phase": "1D", "audit_status": "COMPLETE", "run_id": self.directory.name,
                                  "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                                  "files_sha256": _fingerprints(self.directory)})
        return verify_gpu_evidence(self.directory)


def _reports(directory):
    return {name: read_json(directory / f"{name}.json") for name in REPORTS}


def _fingerprints(directory):
    result = {}
    for path in sorted(directory.iterdir()):
        require(regular_file(path), f"Unexpected evidence entry: {path}")
        if path.name != "completion.json":
            result[path.name] = sha256_file(path)
    return result


def verify_gpu_evidence(directory, expected_sha256=None):
    """Read a finished run from disk or Drive and verify every persisted fingerprint."""
    directory = Path(directory).absolute()
    marker = directory / "completion.json"
    require(directory.resolve() == directory and RUN_ID.fullmatch(directory.name) and regular_file(marker) and
            not (directory / "failure.json").exists(), "Incomplete, failed, or invalid Phase 1D run directory")
    raw = marker.read_bytes()
    digest = sha256(raw).hexdigest()
    require(expected_sha256 is None or expected_sha256 == digest, "Phase 1D completion SHA-256 mismatch")
    completion = json.loads(raw)
    require(completion["schema"] == 1 and completion["phase"] == "1D" and completion["audit_status"] == "COMPLETE" and
            completion["run_id"] == directory.name and completion["files_sha256"] == _fingerprints(directory),
            "Phase 1D evidence fingerprint or completion metadata mismatch")
    reports = _reports(directory)
    storage = reports["storage"]
    required = REQUIRED_FILES if _pass(storage) else REQUIRED_FILES - {"storage_probe.bin"}
    require(required <= completion["files_sha256"].keys() <= REQUIRED_FILES, "Phase 1D inventory is incomplete or unexpected")
    if _pass(storage):
        storage_path = directory / "storage_probe.bin"
        require(storage["sha256"] == completion["files_sha256"][storage_path.name] and
                storage["bytes"] == storage_path.stat().st_size, "Storage probe evidence differs")
    readiness = derive_readiness(reports)
    require(readiness == read_json(directory / "readiness.json"), "Saved Phase 1D readiness differs from verified stage reports")
    return {"readiness": readiness, "completion_sha256": digest, "verified_evidence_files": len(completion["files_sha256"]),
            "directory": str(directory)}
